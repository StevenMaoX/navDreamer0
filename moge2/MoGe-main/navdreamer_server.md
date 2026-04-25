# MoGe2 NavDreamer Remote Scale Service

This repo includes:

- `moge/scripts/navdreamer_server.py`
- `requirements_server.txt`

## 1) Install

```bash
pip install -r requirements_server.txt
```

If dependencies are already installed from `requirements.txt`, you only need:

```bash
pip install fastapi uvicorn[standard] pydantic
```

## 2) Environment variables

```bash
# Optional auth
export MOGE_AUTH_TOKEN=YOUR_OPTIONAL_TOKEN

# Optional device (default: cuda if available, else cpu)
export MOGE_DEVICE=cuda

# Optional model selection
export MOGE_MODEL_VERSION=v2
export MOGE_MODEL_NAME=Ruicheng/moge-2-vitl-normal

# Optional fp16 (default true on cuda)
export MOGE_USE_FP16=true
```

## 3) Run server

```bash
uvicorn moge.scripts.navdreamer_server:app --host 0.0.0.0 --port 8010
```

## 4) API

- `GET /healthz`
- `POST /scale`

Request:

```json
{
  "waypoints_norm": [[0, 0, 0], [0.3, 0, 0], [1.0, 0.1, 0]],
  "desired_distance_m": 4.2,
  "instruction": "fly to target",
  "image_b64": "iVBORw0KGgoAAA...",
  "scale_hint": 4.5
}
```

Response:

```json
{
  "scale": 3.9,
  "confidence": 0.82,
  "reason": "moge2_depth_forward_clearance",
  "depth_center_m": 4.6,
  "valid_ratio": 0.78
}
```

