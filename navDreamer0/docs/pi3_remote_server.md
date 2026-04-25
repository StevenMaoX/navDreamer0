# Pi3 Remote Service Integration

This project can call a remote Pi3 server through `navdreamer.pi3.endpoint`.

## 1) Client-side config

Set `src/airsim/config.json`:

```json
{
  "navdreamer": {
    "pi3": {
      "enabled": true,
      "endpoint": "http://YOUR_SERVER_IP:8000/decode",
      "api_key": "YOUR_OPTIONAL_TOKEN",
      "timeout_sec": 120.0,
      "default_waypoints": 6,
      "default_max_velocity": 2.2,
      "default_max_acceleration": 2.5,
      "remote_accept_raw_pose": true,
      "pose_stride": 1,
      "pose_min_translation": 0.02,
      "normalize_pose_waypoints": true,
      "max_waypoints_from_pose": 8,
      "force_waypoint_count": 6
    }
  }
}
```

## 2) Recommended server API contract

Client sends:

```json
{
  "instruction": "fly to target",
  "video_path": "optional path",
  "frames_b64": ["..."],
  "target_waypoints": 6,
  "return_fields": ["waypoints_norm", "yaw_deg", "camera_poses", "scale_hint"]
}
```

Server can return either:

1. Direct waypoints (preferred)

```json
{
  "waypoints_norm": [[0,0,0], [0.3,0.0,0.0], [1.0,0.1,0.0]],
  "yaw_deg": [0, 2, 4],
  "max_velocity": 2.2,
  "max_acceleration": 2.5,
  "reason": "pi3_remote_waypoints",
  "scale_hint": 4.5
}
```

2. Raw Pi3 camera poses (client auto-converts)

```json
{
  "camera_poses": [[[...4x4...]], [[...4x4...]]],
  "reason": "pi3_camera_poses_only"
}
```

## 3) FastAPI server example (deploy on Pi3 machine)

```python
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import base64
import io
import numpy as np
import torch
from PIL import Image

from pi3.models.pi3 import Pi3

app = FastAPI()
AUTH_TOKEN = "YOUR_OPTIONAL_TOKEN"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = Pi3.from_pretrained("yyfz233/Pi3").to(DEVICE).eval()


class DecodeReq(BaseModel):
    instruction: Optional[str] = ""
    video_path: Optional[str] = ""
    frames_b64: List[str]
    target_waypoints: int = 6
    return_fields: List[str] = ["waypoints_norm", "yaw_deg", "camera_poses"]


def decode_frames(frames_b64: List[str]) -> torch.Tensor:
    imgs = []
    for b64 in frames_b64:
        arr = base64.b64decode(b64)
        img = Image.open(io.BytesIO(arr)).convert("RGB")
        np_img = np.asarray(img).astype(np.float32) / 255.0
        tensor = torch.from_numpy(np_img).permute(2, 0, 1)  # C,H,W
        imgs.append(tensor)
    x = torch.stack(imgs, dim=0)  # T,C,H,W
    return x


def poses_to_waypoints(camera_poses: np.ndarray, target_n: int = 6):
    xyz = camera_poses[:, :3, 3]
    xyz = xyz - xyz[0]
    if len(xyz) > target_n:
        idx = np.linspace(0, len(xyz)-1, target_n, dtype=int)
        xyz = xyz[idx]
    denom = max(np.linalg.norm(xyz[-1]), 1e-6)
    xyz = xyz / denom
    yaws = []
    for i in range(len(xyz)-1):
        d = xyz[i+1, :2] - xyz[i, :2]
        yaws.append(float(np.degrees(np.arctan2(d[1], max(d[0], 1e-6)))))
    yaws.append(yaws[-1] if yaws else 0.0)
    return xyz.tolist(), yaws


@app.post("/decode")
def decode(req: DecodeReq, authorization: Optional[str] = Header(default=None)):
    if AUTH_TOKEN:
        if authorization != f"Bearer {AUTH_TOKEN}":
            raise HTTPException(status_code=401, detail="unauthorized")

    if not req.frames_b64:
        raise HTTPException(status_code=400, detail="frames_b64 is empty")

    with torch.no_grad():
        imgs = decode_frames(req.frames_b64).unsqueeze(0).to(DEVICE)  # 1,T,C,H,W
        res = model(imgs)
        # typical shape: [1, T, 4, 4]
        camera_poses = res["camera_poses"][0].detach().cpu().numpy()

    waypoints, yaws = poses_to_waypoints(camera_poses, req.target_waypoints)
    return {
        "waypoints_norm": waypoints,
        "yaw_deg": yaws,
        "camera_poses": camera_poses.tolist(),
        "max_velocity": 2.2,
        "max_acceleration": 2.5,
        "reason": "pi3_remote_waypoints",
    }
```

Run:

```bash
uvicorn your_server_file:app --host 0.0.0.0 --port 8000
```

## 4) Validation

After server is up and endpoint is set in `config.json`, run your normal pipeline.
If server returns `camera_poses` only, client will still work (auto conversion enabled).
