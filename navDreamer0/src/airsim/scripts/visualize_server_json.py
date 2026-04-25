import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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
    if not isinstance(value, list) or len(value) < 2:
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


def _extract_xyz_cloud(node: Any) -> Optional[np.ndarray]:
    """
    Try to find real point cloud fields from nested json.
    Supported patterns:
    - {"point_cloud": [[x,y,z], ...]}
    - {"points": [[x,y,z], ...]}
    - {"xyz": [[x,y,z], ...]}
    """
    if isinstance(node, dict):
        for key in ("point_cloud", "points", "xyz", "pointcloud"):
            if key in node:
                arr = _to_np_waypoints(node[key])
                if arr is not None:
                    return arr
        for v in node.values():
            found = _extract_xyz_cloud(v)
            if found is not None:
                return found
        return None
    if isinstance(node, list):
        for v in node:
            found = _extract_xyz_cloud(v)
            if found is not None:
                return found
        return None
    return None


def _make_output_path(input_path: Path, output_dir: Optional[Path]) -> Path:
    if output_dir is None:
        output_dir = input_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem
    return output_dir / f"{stem}_3d_posecloud.png"


def _plot_3d_and_projections(
    camera_xyz: np.ndarray,
    camera_forward: np.ndarray,
    waypoints_metric: Optional[np.ndarray],
    cloud_xyz: Optional[np.ndarray],
    is_real_cloud: bool,
    summary: Dict[str, Any],
    output_path: Path,
):
    fig = plt.figure(figsize=(16, 10), dpi=140)

    # Main 3D view
    ax3d = fig.add_subplot(2, 2, 1, projection="3d")
    idx = np.arange(camera_xyz.shape[0])
    ax3d.scatter(camera_xyz[:, 0], camera_xyz[:, 1], camera_xyz[:, 2], c=idx, cmap="viridis", s=28, label="camera centers")
    ax3d.plot(camera_xyz[:, 0], camera_xyz[:, 1], camera_xyz[:, 2], color="#1f77b4", linewidth=1.6)

    step = max(1, camera_xyz.shape[0] // 12)
    q = camera_xyz[::step]
    d = camera_forward[::step]
    ax3d.quiver(
        q[:, 0], q[:, 1], q[:, 2],
        d[:, 0], d[:, 1], d[:, 2],
        length=0.08,
        normalize=True,
        color="#ff7f0e",
        linewidth=1.2,
        label="camera forward",
    )

    if waypoints_metric is not None:
        ax3d.scatter(
            waypoints_metric[:, 0],
            waypoints_metric[:, 1],
            waypoints_metric[:, 2],
            color="#d62728",
            s=40,
            marker="^",
            label="pi3 waypoints (metric)",
        )
        ax3d.plot(
            waypoints_metric[:, 0],
            waypoints_metric[:, 1],
            waypoints_metric[:, 2],
            color="#d62728",
            linewidth=1.2,
            alpha=0.9,
        )

    if cloud_xyz is not None and cloud_xyz.shape[0] > 0:
        keep = min(4000, cloud_xyz.shape[0])
        if cloud_xyz.shape[0] > keep:
            sel = np.random.default_rng(42).choice(cloud_xyz.shape[0], size=keep, replace=False)
            cloud_draw = cloud_xyz[sel]
        else:
            cloud_draw = cloud_xyz
        ax3d.scatter(
            cloud_draw[:, 0],
            cloud_draw[:, 1],
            cloud_draw[:, 2],
            color="#7f7f7f",
            s=2,
            alpha=0.25,
            label="real point cloud" if is_real_cloud else "pose cloud (not real depth cloud)",
        )

    ax3d.set_title("3D Pose/Cloud View")
    ax3d.set_xlabel("X")
    ax3d.set_ylabel("Y")
    ax3d.set_zlabel("Z")
    ax3d.legend(loc="best", fontsize=8)

    # XY / XZ projections
    ax_xy = fig.add_subplot(2, 2, 2)
    ax_xz = fig.add_subplot(2, 2, 3)
    ax_txt = fig.add_subplot(2, 2, 4)

    ax_xy.plot(camera_xyz[:, 0], camera_xyz[:, 1], "-o", color="#1f77b4", markersize=3)
    ax_xy.set_title("Top View (X-Y)")
    ax_xy.set_xlabel("X")
    ax_xy.set_ylabel("Y")
    ax_xy.grid(True, alpha=0.25)
    ax_xy.axis("equal")

    ax_xz.plot(camera_xyz[:, 0], camera_xyz[:, 2], "-o", color="#1f77b4", markersize=3)
    ax_xz.set_title("Side View (X-Z)")
    ax_xz.set_xlabel("X")
    ax_xz.set_ylabel("Z")
    ax_xz.grid(True, alpha=0.25)
    ax_xz.axis("equal")

    if waypoints_metric is not None:
        ax_xy.plot(waypoints_metric[:, 0], waypoints_metric[:, 1], "-^", color="#d62728", markersize=4)
        ax_xz.plot(waypoints_metric[:, 0], waypoints_metric[:, 2], "-^", color="#d62728", markersize=4)

    ax_txt.axis("off")
    lines = [
        "Server JSON Summary",
        f"camera poses: {summary.get('camera_pose_count', 'N/A')}",
        f"waypoints_norm: {summary.get('waypoint_count', 'N/A')}",
        f"moge2 scale: {summary.get('moge2_scale', 'N/A')}",
        f"moge2 confidence: {summary.get('moge2_confidence', 'N/A')}",
        f"moge2 reason: {summary.get('moge2_reason', '')}",
        f"cloud source: {'real point_cloud field' if is_real_cloud else 'camera trajectory-derived pose cloud'}",
    ]
    ax_txt.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=10, family="monospace")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize Pi3/MoGe2 server JSON as 3D pose/cloud figure.")
    parser.add_argument(
        "--input",
        type=str,
        default="generated_videos/eval_outputs/candidate_001_pi3_moge2_raw.json",
        help="Path to raw server json",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Output directory; default is input file directory",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = Path.cwd() / input_path
    input_path = input_path.resolve()
    if not input_path.exists():
        raise FileNotFoundError(str(input_path))

    output_dir = Path(args.output_dir).resolve() if args.output_dir else None
    output_path = _make_output_path(input_path, output_dir)

    data = json.loads(input_path.read_text(encoding="utf-8"))
    pi3_json = data.get("pi3", {}).get("json", {})
    moge_json = data.get("moge2", {}).get("json", {})

    poses = _to_np_poses(pi3_json.get("camera_poses"))
    if poses is None:
        raise ValueError("camera_poses not found or invalid in input json")

    camera_xyz = poses[:, :3, 3]
    # Use camera local +Z as forward hint for visualization.
    camera_forward = poses[:, :3, 2]

    waypoints_norm = _to_np_waypoints(pi3_json.get("waypoints_norm"))
    scale = float(moge_json.get("scale", 1.0)) if isinstance(moge_json, dict) and moge_json.get("scale") is not None else 1.0
    waypoints_metric = None
    if waypoints_norm is not None:
        waypoints_metric = waypoints_norm * scale + camera_xyz[0]

    real_cloud = _extract_xyz_cloud(data)
    is_real_cloud = real_cloud is not None
    if real_cloud is None:
        # Fallback: draw a small jittered pose cloud from camera centers.
        rng = np.random.default_rng(123)
        jitter = rng.normal(loc=0.0, scale=0.01, size=(camera_xyz.shape[0] * 120, 3))
        real_cloud = np.repeat(camera_xyz, 120, axis=0) + jitter

    summary = {
        "camera_pose_count": int(camera_xyz.shape[0]),
        "waypoint_count": int(waypoints_norm.shape[0]) if waypoints_norm is not None else 0,
        "moge2_scale": moge_json.get("scale", "N/A"),
        "moge2_confidence": moge_json.get("confidence", "N/A"),
        "moge2_reason": moge_json.get("reason", ""),
    }

    _plot_3d_and_projections(
        camera_xyz=camera_xyz,
        camera_forward=camera_forward,
        waypoints_metric=waypoints_metric,
        cloud_xyz=real_cloud,
        is_real_cloud=is_real_cloud,
        summary=summary,
        output_path=output_path,
    )

    print(f"input_json={input_path}")
    print(f"output_png={output_path}")
    print(f"real_point_cloud={'yes' if is_real_cloud else 'no'}")


if __name__ == "__main__":
    main()
