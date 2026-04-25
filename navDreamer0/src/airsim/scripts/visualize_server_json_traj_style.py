import argparse
import json
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def _to_np_poses(value: Any) -> Optional[np.ndarray]:
    try:
        arr = np.asarray(value, dtype=float)
    except Exception:
        return None
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        return None
    if arr.shape[0] < 2:
        return None
    return arr


def _resample_polyline(points: np.ndarray, target_n: int) -> np.ndarray:
    if points.shape[0] >= target_n:
        idx = np.linspace(0, points.shape[0] - 1, target_n, dtype=int)
        return points[idx]
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 1e-9:
        return np.repeat(points[:1], target_n, axis=0)
    t = np.linspace(0.0, total, target_n)
    out = np.zeros((target_n, 3), dtype=float)
    for d in range(3):
        out[:, d] = np.interp(t, cum, points[:, d])
    return out


def _draw_trajectory(
    xyz: np.ndarray,
    forward: np.ndarray,
    scale_s: float,
    output_path: Path,
    arrow_step: int = 6,
):
    frames = xyz.shape[0]
    c = np.arange(frames)

    fig = plt.figure(figsize=(10, 10), dpi=160)
    ax = fig.add_subplot(111, projection="3d")

    # Main trajectory line
    ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color="blue", linewidth=1.4, label="trajectory")

    # Frame-colored points
    sc = ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=c, cmap="viridis", s=18, alpha=0.95)

    # Start / end markers
    ax.scatter([xyz[0, 0]], [xyz[0, 1]], [xyz[0, 2]], color="green", s=90, marker="o", label="start")
    ax.scatter([xyz[-1, 0]], [xyz[-1, 1]], [xyz[-1, 2]], color="red", s=90, marker="^", label="end")

    # Direction arrows
    step = max(1, int(arrow_step))
    q = xyz[::step]
    d = forward[::step]
    ax.quiver(
        q[:, 0],
        q[:, 1],
        q[:, 2],
        d[:, 0],
        d[:, 1],
        d[:, 2],
        length=0.22,
        normalize=True,
        color="red",
        linewidth=1.0,
        alpha=0.85,
    )

    ax.set_title(f"Waypoints Trajectory ({frames} frames, S={scale_s:.3f})", pad=16)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend(loc="upper right")

    # Try to match the perspective of your example
    ax.view_init(elev=24, azim=102)
    ax.grid(True, alpha=0.35)

    cb = fig.colorbar(sc, ax=ax, pad=0.08, fraction=0.03)
    cb.set_label("frame")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate example-style 3D trajectory figure from server JSON.")
    parser.add_argument(
        "--input",
        type=str,
        default="generated_videos/eval_outputs/candidate_001_pi3_moge2_raw.json",
        help="Input JSON path",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="generated_videos/eval_outputs/candidate_001_traj_style.png",
        help="Output image path",
    )
    parser.add_argument(
        "--resample",
        type=int,
        default=116,
        help="Resample trajectory frames to this count (to mimic dense visualization)",
    )
    parser.add_argument(
        "--arrow-step",
        type=int,
        default=8,
        help="Draw one direction arrow every N points",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = (Path.cwd() / input_path).resolve()
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = (Path.cwd() / output_path).resolve()

    data = json.loads(input_path.read_text(encoding="utf-8"))
    pi3_json = data.get("pi3", {}).get("json", {})
    moge_json = data.get("moge2", {}).get("json", {})

    poses = _to_np_poses(pi3_json.get("camera_poses"))
    if poses is None:
        raise ValueError("camera_poses missing/invalid in input json")

    xyz = poses[:, :3, 3]
    forward = poses[:, :3, 2]
    target_n = max(2, int(args.resample))
    xyz = _resample_polyline(xyz, target_n)
    forward = _resample_polyline(forward, target_n)

    # normalize forward vectors for prettier arrows
    norm = np.linalg.norm(forward, axis=1, keepdims=True)
    norm = np.maximum(norm, 1e-9)
    forward = forward / norm

    scale_s = 1.0
    if isinstance(moge_json, dict) and moge_json.get("scale") is not None:
        try:
            scale_s = float(moge_json.get("scale"))
        except Exception:
            scale_s = 1.0

    _draw_trajectory(
        xyz=xyz,
        forward=forward,
        scale_s=scale_s,
        output_path=output_path,
        arrow_step=max(1, int(args.arrow_step)),
    )

    print(f"input_json={input_path}")
    print(f"output_png={output_path}")
    print(f"frames={xyz.shape[0]}")
    print(f"S={scale_s:.6f}")


if __name__ == "__main__":
    main()

