import argparse
import json
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("QtAgg")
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


def _to_np_waypoints(value: Any) -> Optional[np.ndarray]:
    if not isinstance(value, list):
        return None
    pts = []
    for p in value:
        if isinstance(p, list) and len(p) >= 3:
            try:
                pts.append([float(p[0]), float(p[1]), float(p[2])])
            except Exception:
                continue
    if len(pts) < 2:
        return None
    return np.asarray(pts, dtype=float)


def main():
    parser = argparse.ArgumentParser(description="Open an interactive matplotlib 3D trajectory window.")
    parser.add_argument(
        "--input",
        type=str,
        default="generated_videos/eval_outputs/candidate_002_pi3_moge2_raw.json",
        help="Path to raw server json",
    )
    parser.add_argument(
        "--show-waypoints",
        action="store_true",
        help="Overlay metric waypoints (scaled by moge2.scale)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = (Path.cwd() / input_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(str(input_path))

    data = json.loads(input_path.read_text(encoding="utf-8"))
    pi3_json = data.get("pi3", {}).get("json", {})
    moge_json = data.get("moge2", {}).get("json", {})

    poses = _to_np_poses(pi3_json.get("camera_poses"))
    if poses is None:
        raise ValueError("camera_poses missing or invalid")
    camera_xyz = poses[:, :3, 3]
    camera_forward = poses[:, :3, 2]

    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="3d")

    frame_idx = np.arange(camera_xyz.shape[0])
    sc = ax.scatter(camera_xyz[:, 0], camera_xyz[:, 1], camera_xyz[:, 2], c=frame_idx, cmap="viridis", s=26, label="camera centers")
    ax.plot(camera_xyz[:, 0], camera_xyz[:, 1], camera_xyz[:, 2], color="#1f77b4", linewidth=1.7, label="trajectory")

    step = max(1, camera_xyz.shape[0] // 12)
    q = camera_xyz[::step]
    d = camera_forward[::step]
    ax.quiver(
        q[:, 0], q[:, 1], q[:, 2],
        d[:, 0], d[:, 1], d[:, 2],
        length=0.08, normalize=True, color="red", linewidth=1.0, alpha=0.85
    )

    ax.scatter([camera_xyz[0, 0]], [camera_xyz[0, 1]], [camera_xyz[0, 2]], color="green", s=90, marker="o", label="start")
    ax.scatter([camera_xyz[-1, 0]], [camera_xyz[-1, 1]], [camera_xyz[-1, 2]], color="red", s=90, marker="^", label="end")

    if args.show_waypoints:
        wp = _to_np_waypoints(pi3_json.get("waypoints_norm"))
        if wp is not None:
            scale = 1.0
            try:
                if moge_json.get("scale") is not None:
                    scale = float(moge_json["scale"])
            except Exception:
                scale = 1.0
            wp_metric = wp * scale + camera_xyz[0]
            ax.plot(wp_metric[:, 0], wp_metric[:, 1], wp_metric[:, 2], color="#d62728", linewidth=1.2, label="pi3 waypoints(metric)")
            ax.scatter(wp_metric[:, 0], wp_metric[:, 1], wp_metric[:, 2], color="#d62728", s=35, marker="^")

    ax.set_title("Interactive Trajectory Viewer (drag to rotate, scroll to zoom)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend(loc="best")
    fig.colorbar(sc, ax=ax, pad=0.08, fraction=0.03, label="frame")

    print(f"Opening interactive window for: {input_path}")
    print("Tip: left-drag rotate, right-drag pan, scroll zoom, close window to exit.")
    plt.show()


if __name__ == "__main__":
    main()

