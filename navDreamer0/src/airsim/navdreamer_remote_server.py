import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.airsim.core.navigation.action_decoding import DecoderResult, PI3WaypointDecoder
from src.airsim.core.navigation.frame_sampler import VideoFrameSampler
from src.airsim.core.navigation.navdreamer_navigator import NavDreamerNavigator
from src.airsim.core.navigation.video_model_sampler import VideoModelSampler


class PlanReq(BaseModel):
    instruction: str = ""
    image_b64: str
    target_waypoints: int = 6


class LocalPi3Backend:
    def __init__(self, config: Dict[str, Any]):
        repo_path = _resolve_repo_path(config.get("repo_path", ""), "pi3/Pi3-main")
        server_file = repo_path / "pi3_remote_server.py"
        if not server_file.exists():
            raise FileNotFoundError(f"Pi3 server file not found: {server_file}")
        self.module = _load_module_from_file("_navdreamer_local_pi3_server", server_file, repo_path)
        self.api_key = str(config.get("api_key", "")).strip()
        self.save_cloud = config.get("save_cloud", None)

    def decode(self, body: Dict[str, Any]) -> Dict[str, Any]:
        req_cls = getattr(self.module, "DecodeReq")
        decode_fn = getattr(self.module, "decode")
        req_data = dict(body)
        if self.save_cloud is not None and "save_cloud" not in req_data:
            req_data["save_cloud"] = bool(self.save_cloud)
        authorization = f"Bearer {self.api_key}" if self.api_key else None
        data = decode_fn(req_cls(**req_data), authorization=authorization)
        if not isinstance(data, dict):
            raise RuntimeError("local Pi3 decode did not return a JSON object")
        return data


class LocalMoge2Backend:
    def __init__(self, config: Dict[str, Any]):
        repo_path = _resolve_repo_path(config.get("repo_path", ""), "moge2/MoGe-main")
        server_file = repo_path / "moge" / "scripts" / "navdreamer_server.py"
        if not server_file.exists():
            raise FileNotFoundError(f"MoGe2 server file not found: {server_file}")
        self.module = _load_module_from_file("_navdreamer_local_moge2_server", server_file, repo_path)
        self.api_key = str(config.get("api_key", "")).strip()

    def estimate_scale(self, body: Dict[str, Any]) -> Dict[str, Any]:
        req_cls = getattr(self.module, "ScaleReq")
        scale_fn = getattr(self.module, "estimate_scale")
        authorization = f"Bearer {self.api_key}" if self.api_key else None
        data = scale_fn(req_cls(**body), authorization=authorization)
        if not isinstance(data, dict):
            raise RuntimeError("local MoGe2 scale did not return a JSON object")
        return data


class ServerPlanningPipeline:
    def __init__(self, nav_cfg: Dict[str, Any]):
        self.nav_cfg = nav_cfg
        server_cfg = nav_cfg.get("server", {})
        if not isinstance(server_cfg, dict):
            server_cfg = {}
        self.server_cfg = server_cfg
        self.num_samples = int(nav_cfg.get("num_samples", 4))
        self.num_waypoints = int(nav_cfg.get("candidate_waypoints", 6))
        self.video_sample_frames = int(nav_cfg.get("video_sample_frames", 8))
        self.fallback_scale = float(server_cfg.get("fallback_scale", 1.0))
        self.scale_multiplier = float(server_cfg.get("scale_multiplier", 1.0))
        self.default_desired_distance_m = _optional_float(server_cfg.get("default_desired_distance_m"))

        self.video_sampler = VideoModelSampler(nav_cfg.get("video_sampling", {}))
        self.frame_sampler = VideoFrameSampler(nav_cfg.get("frame_sampling", {}))
        self.pi3_decoder = PI3WaypointDecoder(_with_waypoint_defaults(nav_cfg.get("pi3", {}), self.num_waypoints))
        # Helper is used only for prompt composition and video ranking. It does not need AirSim.
        self.helper = NavDreamerNavigator(
            planner=None,
            llm_interface=None,
            visual_detector=None,
            config=nav_cfg,
        )

        local_pi3_cfg = server_cfg.get("local_pi3", {})
        self.local_pi3 = None
        if isinstance(local_pi3_cfg, dict) and bool(local_pi3_cfg.get("enabled", False)):
            self.local_pi3 = LocalPi3Backend(local_pi3_cfg)

        local_moge_cfg = server_cfg.get("local_moge2", {})
        self.local_moge2 = None
        if isinstance(local_moge_cfg, dict) and bool(local_moge_cfg.get("enabled", False)):
            self.local_moge2 = LocalMoge2Backend(local_moge_cfg)

    def plan(self, image_b64: str, instruction: str, target_waypoints: int) -> Dict[str, Any]:
        target_waypoints = max(2, int(target_waypoints or self.num_waypoints))
        prompt = self.helper._compose_video_prompt(instruction, image_b64=image_b64)
        request_count = max(
            self.num_samples,
            int(np.ceil(self.num_samples * float(self.nav_cfg.get("video_oversample_factor", 1.0)))),
        )
        video_paths = self.video_sampler.generate_videos(image_b64, prompt, request_count)
        if not video_paths:
            raise HTTPException(status_code=502, detail="video generation returned no candidates")

        selected_paths = self.helper._select_video_paths(video_paths, instruction)
        if not selected_paths:
            raise HTTPException(status_code=502, detail="video filtering removed all candidates")

        candidates: List[Dict[str, Any]] = []
        for video_path in selected_paths:
            frames = self.frame_sampler.sample_frames(video_path, self.video_sample_frames)
            if not frames:
                continue
            decoded = self._decode_pi3(video_path, frames, instruction, target_waypoints)
            if decoded is None or len(decoded.waypoints_norm) < 2:
                continue
            scale_image_b64 = self._scale_image_b64(frames)
            scale, moge2 = self._estimate_scale(decoded, scale_image_b64, instruction)
            candidates.append(
                {
                    "waypoints_norm": decoded.waypoints_norm,
                    "yaw_deg": decoded.yaw_deg,
                    "max_velocity": decoded.max_velocity,
                    "max_acceleration": decoded.max_acceleration,
                    "reason": decoded.reason,
                    "scale_hint": decoded.scale_hint,
                    "scale": scale,
                    "moge2": moge2,
                    "source_video": video_path,
                    "sampled_frame_count": len(frames),
                    "pi3_depth_npz_b64": decoded.pi3_depth_npz_b64,
                }
            )

        if not candidates:
            raise HTTPException(status_code=502, detail="pi3/moge2 produced no valid trajectory")

        selected = candidates[0]
        return {
            "ok": True,
            "reason": "server_side_navdreamer_plan",
            "selected_candidate": selected,
            "candidates": candidates,
            "video_paths": selected_paths,
            "meta": {
                "generated_video_count": len(video_paths),
                "selected_video_count": len(selected_paths),
                "target_waypoints": target_waypoints,
            },
        }

    def _decode_pi3(
        self,
        video_path: str,
        frames: List[np.ndarray],
        instruction: str,
        target_waypoints: int,
    ) -> Optional[DecoderResult]:
        body = {
            "instruction": instruction,
            "video_path": video_path,
            "frames_b64": [VideoFrameSampler.frame_to_base64(f) for f in frames],
            "target_waypoints": target_waypoints,
            "return_fields": ["waypoints_norm", "yaw_deg", "camera_poses", "scale_hint", "pi3_depth_npz_b64"],
        }
        try:
            if self.local_pi3 is not None:
                data = self.local_pi3.decode(body)
                return self._parse_pi3_response(data)
            return self.pi3_decoder.decode(video_path=video_path, sampled_frames=frames, instruction=instruction)
        except Exception as exc:
            print(f"[NavDreamerServer] pi3 decode failed for {video_path}: {exc}")
            return None

    def _parse_pi3_response(self, data: Dict[str, Any]) -> Optional[DecoderResult]:
        poses = self.pi3_decoder._extract_camera_poses(data)
        if poses is not None and self.pi3_decoder.remote_accept_raw_pose:
            waypoints, yaw, scale_hint = self.pi3_decoder._camera_poses_to_waypoints(poses)
            if len(waypoints) >= 2:
                waypoints, yaw = self.pi3_decoder._align_waypoints_and_yaws(waypoints, yaw)
                return DecoderResult(
                    waypoints_norm=waypoints,
                    yaw_deg=yaw,
                    max_velocity=float(data.get("max_velocity", self.pi3_decoder.max_velocity)),
                    max_acceleration=float(data.get("max_acceleration", self.pi3_decoder.max_acceleration)),
                    reason=str(data.get("reason", "local_pi3_camera_poses")),
                    scale_hint=scale_hint,
                    pi3_depth_npz_b64=_optional_str(data.get("pi3_depth_npz_b64")),
                )

        waypoints = self.helper._normalize_waypoints(data.get("waypoints_norm", []))
        if len(waypoints) < 2:
            return None
        yaw = self.helper._normalize_yaws(data.get("yaw_deg", []), len(waypoints))
        waypoints, yaw = self.pi3_decoder._align_waypoints_and_yaws(waypoints, yaw)
        return DecoderResult(
            waypoints_norm=waypoints,
            yaw_deg=yaw,
            max_velocity=float(data.get("max_velocity", self.pi3_decoder.max_velocity)),
            max_acceleration=float(data.get("max_acceleration", self.pi3_decoder.max_acceleration)),
            reason=str(data.get("reason", "local_pi3_waypoints")),
            scale_hint=_optional_float(data.get("scale_hint")),
            pi3_depth_npz_b64=_optional_str(data.get("pi3_depth_npz_b64")),
        )

    def _estimate_scale(
        self,
        decoded: DecoderResult,
        image_b64: str,
        instruction: str,
    ) -> Tuple[float, Dict[str, Any]]:
        body: Dict[str, Any] = {
            "waypoints_norm": decoded.waypoints_norm,
            "instruction": instruction,
            "image_b64": image_b64,
        }
        if self.default_desired_distance_m is not None:
            body["desired_distance_m"] = self.default_desired_distance_m
        if decoded.scale_hint is not None and decoded.scale_hint > 0:
            body["scale_hint"] = float(decoded.scale_hint)
        if decoded.pi3_depth_npz_b64:
            body["pi3_depth_npz_b64"] = decoded.pi3_depth_npz_b64

        data: Dict[str, Any] = {}
        try:
            if self.local_moge2 is not None:
                data = self.local_moge2.estimate_scale(body)
            else:
                data = self._request_remote_moge2(body)
        except Exception as exc:
            print(f"[NavDreamerServer] moge2 scale failed: {exc}")

        scale = _optional_float(data.get("scale"))
        if scale is None:
            scale = decoded.scale_hint if decoded.scale_hint and decoded.scale_hint > 0 else self.fallback_scale
            data = {**data, "reason": data.get("reason", "scale_fallback")}
        scale = float(np.clip(scale * max(0.01, self.scale_multiplier), 1e-3, 1e6))
        return scale, data

    def _request_remote_moge2(self, body: Dict[str, Any]) -> Dict[str, Any]:
        cfg = self.nav_cfg.get("moge2", {})
        if not isinstance(cfg, dict) or not str(cfg.get("endpoint", "")).strip():
            return {}
        headers = {"Content-Type": "application/json"}
        api_key = str(cfg.get("api_key", "")).strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if bool(cfg.get("ngrok_skip_browser_warning", False)):
            headers["ngrok-skip-browser-warning"] = "1"
        response = requests.post(
            str(cfg.get("endpoint", "")).strip(),
            json=body,
            headers=headers,
            timeout=float(cfg.get("timeout_sec", 30.0)),
        )
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _scale_image_b64(frames: List[np.ndarray]) -> str:
        if not frames:
            return ""
        # MoGe2 benefits from a frame near the end of the generated motion.
        return VideoFrameSampler.frame_to_base64(frames[-1])


def _with_waypoint_defaults(raw_cfg: Any, num_waypoints: int) -> Dict[str, Any]:
    cfg = dict(raw_cfg) if isinstance(raw_cfg, dict) else {}
    cfg["default_waypoints"] = num_waypoints
    cfg["force_waypoint_count"] = num_waypoints
    cfg.setdefault("max_waypoints_from_pose", num_waypoints)
    return cfg


def _load_config(config_path: str) -> Dict[str, Any]:
    path = Path(config_path or os.getenv("NAVDREAMER_SERVER_CONFIG", "config.json"))
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise RuntimeError("config root must be a JSON object")
    nav_cfg = data.get("navdreamer", data)
    if not isinstance(nav_cfg, dict):
        raise RuntimeError("navdreamer config must be a JSON object")
    return nav_cfg


def _resolve_repo_path(value: Any, fallback_from_workspace: str) -> Path:
    text = str(value or "").strip()
    if text:
        path = Path(text)
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
            if not path.exists():
                alt = (PROJECT_ROOT / "src" / "airsim" / text).resolve()
                if alt.exists():
                    path = alt
        return path
    workspace_root = PROJECT_ROOT.parent
    return (workspace_root / fallback_from_workspace).resolve()


def _load_module_from_file(name: str, file_path: Path, repo_path: Path):
    repo_text = str(repo_path)
    if repo_text not in sys.path:
        sys.path.insert(0, repo_text)
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _optional_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        parsed = float(value)
        return parsed if np.isfinite(parsed) else None
    except Exception:
        return None


def _optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def create_app(config_path: str = "") -> FastAPI:
    nav_cfg = _load_config(config_path)
    pipeline = ServerPlanningPipeline(nav_cfg)
    app = FastAPI(title="NavDreamer Unified Remote Planning Server", version="1.0.0")
    auth_token = str(nav_cfg.get("server", {}).get("auth_token", "")).strip() if isinstance(nav_cfg.get("server"), dict) else ""

    def validate_auth(authorization: Optional[str]) -> None:
        if auth_token and authorization != f"Bearer {auth_token}":
            raise HTTPException(status_code=401, detail="unauthorized")

    @app.get("/healthz")
    def healthz():
        return {
            "ok": True,
            "video_sampler_enabled": pipeline.video_sampler.enabled,
            "local_pi3": pipeline.local_pi3 is not None,
            "local_moge2": pipeline.local_moge2 is not None,
        }

    @app.post("/plan")
    def plan(req: PlanReq, authorization: Optional[str] = Header(default=None)):
        validate_auth(authorization)
        if not req.image_b64:
            raise HTTPException(status_code=400, detail="image_b64 is required")
        return pipeline.plan(req.image_b64, req.instruction, req.target_waypoints)

    return app


app = create_app(os.getenv("NAVDREAMER_SERVER_CONFIG", "config.json")) if __name__ != "__main__" else None


def main():
    parser = argparse.ArgumentParser(description="Run the unified server-side NavDreamer planner")
    parser.add_argument("--config", default=os.getenv("NAVDREAMER_SERVER_CONFIG", "config.json"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8020)
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(create_app(args.config), host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
