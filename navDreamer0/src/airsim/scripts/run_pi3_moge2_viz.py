import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import requests


def _load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def _sample_video_frames(video_path: Path, num_frames: int) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Video has no frames: {video_path}")

    idxs = np.linspace(0, max(0, total - 1), max(1, num_frames), dtype=int).tolist()
    frames: List[np.ndarray] = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
    cap.release()

    if len(frames) < 2:
        raise RuntimeError(f"Too few sampled frames ({len(frames)}) from {video_path}")
    return frames


def _frame_to_b64(frame_rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(
        ".png",
        cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_PNG_COMPRESSION, 3],
    )
    if not ok:
        raise RuntimeError("Failed to encode frame to PNG")
    return base64.b64encode(buf).decode("utf-8")


def _post_json(
    endpoint: str,
    payload: Dict[str, Any],
    timeout_sec: float,
    api_key: str = "",
    ngrok_skip_browser_warning: bool = False,
) -> requests.Response:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if ngrok_skip_browser_warning:
        headers["ngrok-skip-browser-warning"] = "1"
    return requests.post(endpoint, json=payload, headers=headers, timeout=timeout_sec)


def _safe_json(response: requests.Response) -> Dict[str, Any]:
    try:
        obj = response.json()
        if isinstance(obj, dict):
            return obj
        return {"raw_json": obj}
    except Exception:
        return {"raw_text": response.text}


def _estimate_desired_distance(waypoints_norm: Any) -> float:
    if not isinstance(waypoints_norm, list) or len(waypoints_norm) < 2:
        return 1.0
    try:
        last_wp = np.asarray(waypoints_norm[-1], dtype=float)
        d = float(np.linalg.norm(last_wp))
        if np.isfinite(d) and d > 1e-6:
            return d
        return 1.0
    except Exception:
        return 1.0


def _run_visualizers(repo_root: Path, input_json: Path, output_dir: Path, traj_png: Path):
    py = sys.executable
    viz1 = repo_root / "src" / "airsim" / "scripts" / "visualize_server_json.py"
    viz2 = repo_root / "src" / "airsim" / "scripts" / "visualize_server_json_traj_style.py"

    subprocess.run(
        [py, str(viz1), "--input", str(input_json), "--output-dir", str(output_dir)],
        check=True,
    )
    subprocess.run(
        [
            py,
            str(viz2),
            "--input",
            str(input_json),
            "--output",
            str(traj_png),
            "--resample",
            "120",
            "--arrow-step",
            "8",
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Send one local video to pi3 + moge2 services and generate trajectory visualizations."
    )
    parser.add_argument("--video", required=True, help="Path to local .mp4 video")
    parser.add_argument("--instruction", required=True, help="Navigation instruction used for pi3/moge2 requests")
    parser.add_argument(
        "--config",
        default="src/airsim/config.json",
        help="Path to NavDreamer config json (default: src/airsim/config.json)",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=0,
        help="Override sampled frame count (0 = use config navdreamer.frame_sampling.num_frames)",
    )
    parser.add_argument(
        "--output-dir",
        default="generated_videos/eval_outputs",
        help="Directory to save raw json and visualization images",
    )
    parser.add_argument(
        "--output-prefix",
        default="",
        help="Optional filename prefix (default: <video_stem>)",
    )
    parser.add_argument(
        "--save-point-cloud",
        action="store_true",
        help="Ask pi3 server to save point cloud (.ply) on server side",
    )
    parser.add_argument(
        "--point-cloud-filename",
        default="",
        help="Server-side output name/path for point cloud (default: cloudpoints/<video_stem>.ply)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (repo_root / config_path).resolve()

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (Path.cwd() / video_path).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cfg = _load_config(config_path)
    nav = cfg.get("navdreamer", {})
    frame_cfg = nav.get("frame_sampling", {})
    pi3_cfg = nav.get("pi3", {})
    moge_cfg = nav.get("moge2", {})

    pi3_endpoint = str(pi3_cfg.get("endpoint", "")).strip()
    moge_endpoint = str(moge_cfg.get("endpoint", "")).strip()
    if not pi3_endpoint:
        raise RuntimeError("Missing navdreamer.pi3.endpoint in config")
    if not moge_endpoint:
        raise RuntimeError("Missing navdreamer.moge2.endpoint in config")

    num_frames = int(args.num_frames) if int(args.num_frames) > 0 else int(frame_cfg.get("num_frames", 8))
    frames = _sample_video_frames(video_path, max(2, num_frames))
    frames_b64 = [_frame_to_b64(f) for f in frames]

    return_fields = ["waypoints_norm", "yaw_deg", "camera_poses", "scale_hint", "pi3_depth_npz_b64"]
    if args.save_point_cloud:
        return_fields.append("meta")

    pi3_body = {
        "instruction": args.instruction,
        "video_path": str(video_path),
        "frames_b64": frames_b64,
        "target_waypoints": int(pi3_cfg.get("default_waypoints", 6)),
        "return_fields": return_fields,
    }
    if args.save_point_cloud:
        point_cloud_filename = args.point_cloud_filename.strip()
        if not point_cloud_filename:
            point_cloud_filename = f"cloudpoints/{video_path.stem}.ply"
        pi3_body["save_point_cloud"] = True
        pi3_body["point_cloud_filename"] = point_cloud_filename
    pi3_resp = _post_json(
        endpoint=pi3_endpoint,
        payload=pi3_body,
        timeout_sec=float(pi3_cfg.get("timeout_sec", 60.0)),
        api_key=str(pi3_cfg.get("api_key", "")).strip(),
        ngrok_skip_browser_warning=bool(pi3_cfg.get("ngrok_skip_browser_warning", False)),
    )
    pi3_json = _safe_json(pi3_resp)
    if pi3_resp.status_code >= 400:
        raise RuntimeError(f"pi3 request failed {pi3_resp.status_code}: {pi3_resp.text[:500]}")

    waypoints_norm = pi3_json.get("waypoints_norm", [])
    desired_distance_m = _estimate_desired_distance(waypoints_norm)
    moge_body: Dict[str, Any] = {"waypoints_norm": waypoints_norm}
    if bool(moge_cfg.get("send_desired_distance", True)):
        moge_body["desired_distance_m"] = desired_distance_m
    if bool(moge_cfg.get("send_instruction", True)):
        moge_body["instruction"] = args.instruction
    if bool(moge_cfg.get("send_image_b64", True)):
        moge_body["image_b64"] = frames_b64[-1]
    if pi3_json.get("scale_hint") is not None:
        moge_body["scale_hint"] = pi3_json.get("scale_hint")
    if pi3_json.get("pi3_depth_npz_b64"):
        moge_body["pi3_depth_npz_b64"] = pi3_json.get("pi3_depth_npz_b64")

    moge_resp = _post_json(
        endpoint=moge_endpoint,
        payload=moge_body,
        timeout_sec=float(moge_cfg.get("timeout_sec", 30.0)),
        api_key=str(moge_cfg.get("api_key", "")).strip(),
        ngrok_skip_browser_warning=bool(moge_cfg.get("ngrok_skip_browser_warning", False)),
    )
    moge_json = _safe_json(moge_resp)
    if moge_resp.status_code >= 400:
        raise RuntimeError(f"moge2 request failed {moge_resp.status_code}: {moge_resp.text[:500]}")

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = (repo_root / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = args.output_prefix.strip() or video_path.stem
    raw_json_path = output_dir / f"{prefix}_pi3_moge2_raw.json"
    traj_style_png = output_dir / f"{prefix}_traj_style.png"

    result = {
        "video_path": str(video_path),
        "instruction": args.instruction,
        "sampled_frame_count": len(frames),
        "pi3": {
            "endpoint": pi3_endpoint,
            "status": int(pi3_resp.status_code),
            "json": pi3_json,
            "text": pi3_resp.text,
        },
        "moge2": {
            "endpoint": moge_endpoint,
            "status": int(moge_resp.status_code),
            "json": moge_json,
            "text": moge_resp.text,
        },
        "waypoints_used_for_moge2": waypoints_norm,
    }
    raw_json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    _run_visualizers(repo_root, raw_json_path, output_dir, traj_style_png)
    cloud_png = output_dir / f"{raw_json_path.stem}_3d_posecloud.png"

    print(f"video={video_path}")
    print(f"instruction={args.instruction}")
    print(f"sampled_frames={len(frames)}")
    print(f"pi3_status={pi3_resp.status_code}")
    print(f"moge2_status={moge_resp.status_code}")
    print(f"moge2_scale={moge_json.get('scale') if isinstance(moge_json, dict) else 'N/A'}")
    print(f"raw_json={raw_json_path}")
    print(f"traj_style_png={traj_style_png}")
    print(f"posecloud_png={cloud_png}")


if __name__ == "__main__":
    main()
