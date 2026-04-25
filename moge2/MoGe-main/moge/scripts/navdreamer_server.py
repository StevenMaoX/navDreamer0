import base64
import io
import os
from contextlib import nullcontext
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from PIL import Image

from moge.model import import_model_class_by_version


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "")
    if not raw:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "y", "on")


def _resolve_device() -> torch.device:
    env = os.getenv("MOGE_DEVICE", "").strip()
    if env:
        return torch.device(env)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model(device: torch.device):
    model_version = os.getenv("MOGE_MODEL_VERSION", "v2").strip().lower()
    if model_version not in ("v1", "v2"):
        raise RuntimeError(f"Unsupported MOGE_MODEL_VERSION: {model_version}")

    default_model_name = "Ruicheng/moge-2-vitl-normal" if model_version == "v2" else "Ruicheng/moge-vitl"
    model_name = os.getenv("MOGE_MODEL_NAME", default_model_name).strip()

    model_cls = import_model_class_by_version(model_version)
    model = model_cls.from_pretrained(model_name).to(device).eval()

    use_fp16 = _env_flag("MOGE_USE_FP16", default=True) and device.type == "cuda"
    if use_fp16:
        model.half()

    return model, model_version, model_name, use_fp16


AUTH_TOKEN = os.getenv("MOGE_AUTH_TOKEN", "").strip()
DEVICE = _resolve_device()
MODEL, MODEL_VERSION, MODEL_NAME, USE_FP16 = _load_model(DEVICE)
DEFAULT_CONFIDENCE = float(os.getenv("MOGE_DEFAULT_CONFIDENCE", "0.7"))
RATIO_MIN_VALID = int(os.getenv("MOGE_PI3_RATIO_MIN_VALID", "256"))
RATIO_TRIM_PERCENT = float(os.getenv("MOGE_PI3_RATIO_TRIM_PERCENT", "5.0"))
RATIO_DEPTH_MIN_M = float(os.getenv("MOGE_RATIO_DEPTH_MIN_M", "0.5"))
RATIO_DEPTH_MAX_M = float(os.getenv("MOGE_RATIO_DEPTH_MAX_M", "30.0"))

app = FastAPI(title="MoGe2 NavDreamer Scale Service", version="1.0.0")


class ScaleReq(BaseModel):
    waypoints_norm: List[List[float]] = Field(default_factory=list)
    desired_distance_m: Optional[float] = None
    instruction: Optional[str] = ""
    image_b64: Optional[str] = ""
    scale_hint: Optional[float] = None
    pi3_depth_npz_b64: Optional[str] = ""


def _validate_auth(authorization: Optional[str]) -> None:
    if not AUTH_TOKEN:
        return
    if authorization != f"Bearer {AUTH_TOKEN}":
        raise HTTPException(status_code=401, detail="unauthorized")


def _decode_image_tensor(image_b64: str) -> torch.Tensor:
    payload = image_b64.split(",", 1)[1] if "base64," in image_b64 else image_b64
    raw = base64.b64decode(payload)
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    arr = np.asarray(image).astype(np.float32) / 255.0
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise HTTPException(status_code=400, detail="invalid image_b64 content")
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    return tensor


def _robust_center_depth(depth: np.ndarray, mask: np.ndarray) -> Optional[float]:
    if depth.ndim != 2 or mask.ndim != 2:
        return None
    h, w = depth.shape
    cy, cx = h // 2, w // 2
    radius = max(8, min(h, w) // 20)
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)

    roi_depth = depth[y0:y1, x0:x1]
    roi_mask = mask[y0:y1, x0:x1]
    valid = roi_depth[roi_mask]
    valid = valid[np.isfinite(valid)]
    if valid.size < 16:
        return None
    return float(np.percentile(valid, 50))


def _decode_pi3_depth_npz(pi3_depth_npz_b64: str) -> Optional[np.ndarray]:
    if not pi3_depth_npz_b64:
        return None
    try:
        payload = (
            pi3_depth_npz_b64.split(",", 1)[1]
            if "base64," in pi3_depth_npz_b64
            else pi3_depth_npz_b64
        )
        raw = base64.b64decode(payload)
        with np.load(io.BytesIO(raw)) as data:
            if "depth" in data:
                depth = data["depth"]
            elif "depths" in data:
                depth = data["depths"]
            else:
                return None
        arr = np.asarray(depth, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[-1]
        if arr.ndim != 2 or arr.size == 0:
            return None
        return arr
    except Exception:
        return None


def _resize_depth(depth: np.ndarray, shape_hw: Tuple[int, int]) -> np.ndarray:
    target_h, target_w = shape_hw
    if depth.shape == (target_h, target_w):
        return depth.astype(np.float32, copy=False)
    tensor = torch.from_numpy(depth.astype(np.float32, copy=False))[None, None]
    resized = F.interpolate(tensor, size=(target_h, target_w), mode="bilinear", align_corners=False)
    return resized[0, 0].cpu().numpy()


def _median_ratio_scale(
    moge_depth: np.ndarray,
    moge_mask: np.ndarray,
    pi3_depth: np.ndarray,
) -> Optional[dict]:
    if moge_depth.ndim != 2 or moge_mask.ndim != 2 or pi3_depth.ndim != 2:
        return None
    pi3 = _resize_depth(pi3_depth, moge_depth.shape)
    valid = (
        moge_mask.astype(bool)
        & np.isfinite(moge_depth)
        & np.isfinite(pi3)
        & (moge_depth > RATIO_DEPTH_MIN_M)
        & (moge_depth < RATIO_DEPTH_MAX_M)
        & (pi3 > 1e-6)
    )
    ratio = moge_depth[valid] / pi3[valid]
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    if ratio.size < RATIO_MIN_VALID:
        return None

    trim = float(np.clip(RATIO_TRIM_PERCENT, 0.0, 45.0))
    if trim > 0.0 and ratio.size >= 20:
        lo, hi = np.percentile(ratio, [trim, 100.0 - trim])
        ratio = ratio[(ratio >= lo) & (ratio <= hi)]
        if ratio.size < RATIO_MIN_VALID:
            return None

    scale = float(np.median(ratio))
    if not np.isfinite(scale) or scale <= 0:
        return None

    valid_ratio = float(ratio.size / max(1, moge_depth.size))
    confidence = float(np.clip(0.45 + 2.5 * valid_ratio, 0.0, 0.98))
    return {
        "scale": scale,
        "confidence": confidence,
        "valid_ratio": valid_ratio,
        "ratio_valid_count": int(ratio.size),
        "ratio_median": scale,
        "ratio_p10": float(np.percentile(ratio, 10)),
        "ratio_p90": float(np.percentile(ratio, 90)),
    }


def _extract_norm_distance(waypoints_norm: List[List[float]]) -> float:
    arr = np.asarray(waypoints_norm, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 3:
        return 1.0
    return float(max(np.linalg.norm(arr[-1, :3]), 1e-3))


@app.get("/healthz")
def healthz():
    return {
        "ok": True,
        "device": str(DEVICE),
        "model_version": MODEL_VERSION,
        "model_name": MODEL_NAME,
        "fp16": USE_FP16,
        "auth_enabled": bool(AUTH_TOKEN),
    }


@app.post("/scale")
def estimate_scale(req: ScaleReq, authorization: Optional[str] = Header(default=None)):
    _validate_auth(authorization)

    if not req.waypoints_norm:
        raise HTTPException(status_code=400, detail="waypoints_norm is empty")

    norm_distance = _extract_norm_distance(req.waypoints_norm)
    if norm_distance <= 0:
        raise HTTPException(status_code=400, detail="invalid waypoints_norm")

    center_depth = None
    valid_ratio = 0.0
    ratio_result = None
    if req.image_b64:
        try:
            image = _decode_image_tensor(req.image_b64)
            with torch.inference_mode():
                amp_ctx = (
                    torch.amp.autocast("cuda", dtype=torch.float16)
                    if DEVICE.type == "cuda" and USE_FP16
                    else nullcontext()
                )
                with amp_ctx:
                    out = MODEL.infer(image, use_fp16=USE_FP16)

            depth = out["depth"].detach().cpu().numpy()
            mask = out["mask"].detach().cpu().numpy()
            if depth.ndim == 3:
                depth = depth[0]
            if mask.ndim == 3:
                mask = mask[0]
            mask = mask.astype(bool)
            center_depth = _robust_center_depth(depth, mask)
            valid_ratio = float(mask.mean()) if mask.size > 0 else 0.0
            pi3_depth = _decode_pi3_depth_npz(req.pi3_depth_npz_b64 or "")
            if pi3_depth is not None:
                ratio_result = _median_ratio_scale(depth, mask, pi3_depth)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"image infer failed: {exc}") from exc

    if ratio_result is not None:
        return {
            "scale": ratio_result["scale"],
            "confidence": ratio_result["confidence"],
            "reason": "moge2_pi3_depth_median_ratio",
            "depth_center_m": center_depth,
            "valid_ratio": ratio_result["valid_ratio"],
            "moge_valid_ratio": valid_ratio,
            "ratio_valid_count": ratio_result["ratio_valid_count"],
            "ratio_median": ratio_result["ratio_median"],
            "ratio_p10": ratio_result["ratio_p10"],
            "ratio_p90": ratio_result["ratio_p90"],
        }

    reason = "moge2_depth_forward_clearance"
    confidence = DEFAULT_CONFIDENCE
    metric_distance = None

    if center_depth is not None and req.desired_distance_m is not None:
        metric_distance = min(float(req.desired_distance_m), 0.9 * center_depth)
        confidence = float(np.clip(0.4 + 0.6 * valid_ratio, 0.0, 1.0))
    elif center_depth is not None:
        metric_distance = 0.9 * center_depth
        confidence = float(np.clip(0.35 + 0.65 * valid_ratio, 0.0, 1.0))
    elif req.desired_distance_m is not None:
        metric_distance = float(req.desired_distance_m)
        confidence = 0.3
        reason = "distance_only_fallback"
    elif req.scale_hint is not None and req.scale_hint > 0:
        scale = float(req.scale_hint)
        return {
            "scale": scale,
            "confidence": 0.25,
            "reason": "pi3_scale_hint_fallback",
            "depth_center_m": None,
            "valid_ratio": valid_ratio,
        }
    else:
        raise HTTPException(status_code=400, detail="image_b64 or desired_distance_m or scale_hint required")

    scale = float(metric_distance / norm_distance)
    if not np.isfinite(scale) or scale <= 0:
        raise HTTPException(status_code=400, detail="invalid estimated scale")

    return {
        "scale": scale,
        "confidence": confidence,
        "reason": reason,
        "depth_center_m": center_depth,
        "valid_ratio": valid_ratio,
    }
