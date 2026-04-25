# MoGe2 Remote Service Integration

This document shows how to:
- deploy MoGe2 as a remote HTTP service on your server,
- call it from this NavDreamer project,
- return a metric `scale` for waypoint alignment.

## 1) Client config in this project

Set `src/airsim/config.json`:

```json
{
  "navdreamer": {
    "moge2_use_video_frame": true,
    "moge2": {
      "enabled": true,
      "endpoint": "http://YOUR_SERVER_IP:8010/scale",
      "api_key": "YOUR_OPTIONAL_TOKEN",
      "timeout_sec": 30.0,
      "send_image_b64": true,
      "send_desired_distance": true,
      "send_instruction": true,
      "default_remote_confidence": 0.7,
      "min_remote_confidence": 0.0
    }
  }
}
```

## 2) Request/response contract

Client request:

```json
{
  "waypoints_norm": [[0,0,0], [0.5,0,0], [1,0,0]],
  "desired_distance_m": 4.2,
  "instruction": "fly to the yellow ball and hover in front of it",
  "image_b64": "iVBORw0KGgoAAA...",
  "scale_hint": 4.5
}
```

Server response (minimum):

```json
{
  "scale": 4.0,
  "confidence": 0.82,
  "reason": "moge2_depth_forward_clearance"
}
```

## 3) Recommended server wrapper in MoGe repo

The MoGe repo now includes a ready-to-run script:
`moge/scripts/navdreamer_server.py`

```python
import base64
import io
from typing import List, Optional

import numpy as np
import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from PIL import Image

from moge.model import MoGeModel

app = FastAPI()
AUTH_TOKEN = "YOUR_OPTIONAL_TOKEN"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "Ruicheng/moge-2-vitl-normal"
model = MoGeModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()


class ScaleReq(BaseModel):
    waypoints_norm: List[List[float]]
    desired_distance_m: Optional[float] = None
    instruction: Optional[str] = ""
    image_b64: Optional[str] = ""


def decode_rgb_tensor(image_b64: str) -> torch.Tensor:
    raw = base64.b64decode(image_b64)
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    arr = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)  # C,H,W


def robust_center_depth(depth: np.ndarray, mask: np.ndarray) -> Optional[float]:
    h, w = depth.shape
    cy, cx = h // 2, w // 2
    r = max(8, min(h, w) // 20)
    y0, y1 = max(0, cy - r), min(h, cy + r + 1)
    x0, x1 = max(0, cx - r), min(w, cx + r + 1)
    roi_depth = depth[y0:y1, x0:x1]
    roi_mask = mask[y0:y1, x0:x1]
    valid = roi_depth[roi_mask]
    if valid.size < 16:
        return None
    return float(np.percentile(valid, 50))


@app.post("/scale")
def estimate_scale(req: ScaleReq, authorization: Optional[str] = Header(default=None)):
    if AUTH_TOKEN and authorization != f"Bearer {AUTH_TOKEN}":
        raise HTTPException(status_code=401, detail="unauthorized")
    if not req.waypoints_norm:
        raise HTTPException(status_code=400, detail="waypoints_norm is empty")

    norm = np.asarray(req.waypoints_norm, dtype=np.float32)
    norm_dist = float(np.linalg.norm(norm[-1])) if norm.shape[0] > 0 else 1.0
    norm_dist = max(norm_dist, 1e-3)

    if not req.image_b64:
        if req.desired_distance_m is None:
            raise HTTPException(status_code=400, detail="image_b64 or desired_distance_m required")
        scale = float(req.desired_distance_m) / norm_dist
        return {"scale": scale, "confidence": 0.3, "reason": "distance_only_fallback"}

    with torch.no_grad():
        image = decode_rgb_tensor(req.image_b64).unsqueeze(0).to(DEVICE)  # 1,C,H,W
        out = model.infer(image)
        depth = out["depth"][0].detach().cpu().numpy()   # H,W
        mask = out["mask"][0].detach().cpu().numpy() > 0 # H,W

    center_depth = robust_center_depth(depth, mask)
    valid_ratio = float(mask.mean())

    if center_depth is not None and req.desired_distance_m is not None:
        metric_distance = min(float(req.desired_distance_m), 0.9 * center_depth)
    elif center_depth is not None:
        metric_distance = 0.9 * center_depth
    elif req.desired_distance_m is not None:
        metric_distance = float(req.desired_distance_m)
    else:
        raise HTTPException(status_code=400, detail="cannot derive metric distance")

    scale = float(metric_distance / norm_dist)
    confidence = float(np.clip(0.4 + 0.6 * valid_ratio, 0.0, 1.0))
    return {"scale": scale, "confidence": confidence, "reason": "moge2_depth_forward_clearance"}
```

Run server:

```bash
uvicorn moge.scripts.navdreamer_server:app --host 0.0.0.0 --port 8010
```

## 4) Optional improvements

- Add `target_pixel` in API and sample depth near target pixel instead of center depth.
- If using ONNX inference, keep official post-processing parity with `infer()`.
