import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visualize_ply import _downsample, _set_axes_equal, load_ply_points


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


def _pick_pi3_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    pi3 = data.get("pi3", {})
    if isinstance(pi3, dict):
        for key in ("json", "response"):
            obj = pi3.get(key)
            if isinstance(obj, dict):
                return obj
    direct = data.get("pi3_json")
    if isinstance(direct, dict):
        return direct
    return {}


def _pick_moge_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    moge = data.get("moge2", {})
    if isinstance(moge, dict):
        for key in ("json", "response"):
            obj = moge.get(key)
            if isinstance(obj, dict):
                return obj
    direct = data.get("moge2_json")
    if isinstance(direct, dict):
        return direct
    return {}


def _resolve(path_text: str) -> Path:
    p = Path(path_text)
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve()
    return p


def _fit_center_scale(src: np.ndarray, ref: np.ndarray) -> Tuple[float, np.ndarray]:
    src_c = src.mean(axis=0)
    ref_c = ref.mean(axis=0)

    src_lo = np.percentile(src, 5, axis=0)
    src_hi = np.percentile(src, 95, axis=0)
    ref_lo = np.percentile(ref, 5, axis=0)
    ref_hi = np.percentile(ref, 95, axis=0)

    src_span = np.maximum(src_hi - src_lo, 1e-6)
    ref_span = np.maximum(ref_hi - ref_lo, 1e-6)
    scale = float(np.median(ref_span / src_span))
    t = ref_c - scale * src_c
    return scale, t


def _carve_cloud_near_paths(
    cloud_xyz: np.ndarray,
    cloud_colors: Optional[np.ndarray],
    camera_xyz: np.ndarray,
    wp_metric: Optional[np.ndarray],
    radius: float,
) -> Tuple[np.ndarray, Optional[np.ndarray], int]:
    if radius <= 0.0:
        return cloud_xyz, cloud_colors, 0

    anchors = [camera_xyz]
    if wp_metric is not None:
        anchors.append(wp_metric)
    path_pts = np.vstack(anchors)

    d2 = np.sum((cloud_xyz[:, None, :] - path_pts[None, :, :]) ** 2, axis=2)
    min_d2 = np.min(d2, axis=1)
    keep = min_d2 > (radius * radius)
    removed = int((~keep).sum())
    cloud_xyz = cloud_xyz[keep]
    if cloud_colors is not None:
        cloud_colors = cloud_colors[keep]
    return cloud_xyz, cloud_colors, removed


def _plot_overlay(
    cloud_xyz: np.ndarray,
    cloud_colors: Optional[np.ndarray],
    camera_xyz: np.ndarray,
    wp_metric: Optional[np.ndarray],
    output_path: Path,
    title: str,
    point_size: float,
    cloud_alpha: float,
    cloud_gamma: float,
    cloud_contrast: float,
    camera_line_width: float,
    waypoint_line_width: float,
):
    fig = plt.figure(figsize=(12, 10), dpi=150)
    ax = fig.add_subplot(111, projection="3d")

    if cloud_colors is not None:
        plot_colors = np.clip((cloud_colors ** max(cloud_gamma, 1e-6)) * cloud_contrast, 0.0, 1.0)
        ax.scatter(
            cloud_xyz[:, 0],
            cloud_xyz[:, 1],
            cloud_xyz[:, 2],
            c=plot_colors,
            s=point_size,
            marker=".",
            linewidths=0,
            alpha=cloud_alpha,
            label="point cloud",
        )
    else:
        ax.scatter(
            cloud_xyz[:, 0],
            cloud_xyz[:, 1],
            cloud_xyz[:, 2],
            c=cloud_xyz[:, 2],
            cmap="viridis",
            s=point_size,
            marker=".",
            linewidths=0,
            alpha=cloud_alpha,
            label="point cloud",
        )

    ax.plot(
        camera_xyz[:, 0],
        camera_xyz[:, 1],
        camera_xyz[:, 2],
        color="white",
        linewidth=camera_line_width + 2.6,
        alpha=0.96,
        solid_capstyle="round",
        zorder=20,
    )
    ax.plot(
        camera_xyz[:, 0],
        camera_xyz[:, 1],
        camera_xyz[:, 2],
        color="#1565c0",
        linewidth=camera_line_width,
        solid_capstyle="round",
        label="camera trajectory (pi3 raw)",
        zorder=21,
    )
    if camera_xyz.shape[0] > 2:
        mids = camera_xyz[1:-1]
        ax.scatter(
            mids[:, 0], mids[:, 1], mids[:, 2],
            color="#4fc3f7", s=28, alpha=0.98, edgecolors="white", linewidths=0.5,
            label="camera process points", zorder=22
        )
    ax.scatter([camera_xyz[0, 0]], [camera_xyz[0, 1]], [camera_xyz[0, 2]], color="#00c853", s=120, marker="o", edgecolors="white", linewidths=1.2, label="camera start", zorder=23)
    ax.scatter([camera_xyz[-1, 0]], [camera_xyz[-1, 1]], [camera_xyz[-1, 2]], color="#d50000", s=130, marker="^", edgecolors="white", linewidths=1.2, label="camera end", zorder=23)

    if wp_metric is not None:
        ax.plot(
            wp_metric[:, 0],
            wp_metric[:, 1],
            wp_metric[:, 2],
            color="white",
            linewidth=waypoint_line_width + 2.6,
            alpha=0.96,
            solid_capstyle="round",
            zorder=20,
        )
        ax.plot(
            wp_metric[:, 0],
            wp_metric[:, 1],
            wp_metric[:, 2],
            color="#ff7f0e",
            linewidth=waypoint_line_width,
            solid_capstyle="round",
            label="waypoints after moge2 scale",
            zorder=21,
        )
        if wp_metric.shape[0] > 2:
            mids = wp_metric[1:-1]
            ax.scatter(
                mids[:, 0], mids[:, 1], mids[:, 2],
                color="#ffb74d", s=32, alpha=0.98, edgecolors="white", linewidths=0.5,
                label="waypoint process points", zorder=22
            )
        ax.scatter([wp_metric[0, 0]], [wp_metric[0, 1]], [wp_metric[0, 2]], color="#00bcd4", s=120, marker="o", edgecolors="white", linewidths=1.2, label="waypoint start", zorder=23)
        ax.scatter([wp_metric[-1, 0]], [wp_metric[-1, 1]], [wp_metric[-1, 2]], color="#ff6f00", s=130, marker="^", edgecolors="white", linewidths=1.2, label="waypoint end", zorder=23)

    _set_axes_equal(ax, np.vstack([cloud_xyz, camera_xyz] if wp_metric is None else [cloud_xyz, camera_xyz, wp_metric]))
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.view_init(elev=22, azim=122)
    ax.legend(loc="best")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Overlay pi3/moge2 trajectory onto a PLY point cloud.")
    parser.add_argument("--ply", required=True, help="Path to point cloud .ply")
    parser.add_argument("--raw-json", required=True, help="Path to *_pi3_moge2_raw.json")
    parser.add_argument("--output", default="", help="Output png path")
    parser.add_argument("--max-points", type=int, default=220000, help="Downsample max points for cloud rendering")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for point-cloud downsampling")
    parser.add_argument("--point-size", type=float, default=0.18, help="Cloud scatter point size")
    parser.add_argument("--cloud-alpha", type=float, default=0.58, help="Point-cloud opacity (larger = darker/denser)")
    parser.add_argument("--cloud-gamma", type=float, default=1.25, help="Color gamma (>1 darker, <1 brighter)")
    parser.add_argument("--cloud-contrast", type=float, default=1.12, help="Color contrast multiplier")
    parser.add_argument(
        "--trajectory-clearance-radius",
        type=float,
        default=0.09,
        help="Remove point-cloud points within this radius (meters) around trajectory/waypoints to reduce occlusion",
    )
    parser.add_argument("--camera-line-width", type=float, default=3.2, help="Main camera trajectory line width")
    parser.add_argument("--waypoint-line-width", type=float, default=3.2, help="Main waypoint line width")
    parser.add_argument(
        "--align",
        choices=["direct", "center_scale"],
        default="direct",
        help="Trajectory-to-cloud alignment mode; direct assumes same coordinate frame",
    )
    parser.add_argument("--no-waypoints", action="store_true", help="Do not draw moge-scaled waypoints")
    args = parser.parse_args()

    ply_path = _resolve(args.ply)
    raw_json_path = _resolve(args.raw_json)
    if not ply_path.exists():
        raise FileNotFoundError(str(ply_path))
    if not raw_json_path.exists():
        raise FileNotFoundError(str(raw_json_path))

    out_path = _resolve(args.output) if args.output else raw_json_path.with_name(f"{raw_json_path.stem}_on_ply.png")

    cloud_xyz, cloud_colors, _ = load_ply_points(ply_path)
    cloud_xyz, cloud_colors = _downsample(
        cloud_xyz,
        cloud_colors,
        max_points=max(1, int(args.max_points)),
        seed=int(args.seed),
    )

    data = json.loads(raw_json_path.read_text(encoding="utf-8"))
    pi3_json = _pick_pi3_payload(data)
    moge_json = _pick_moge_payload(data)

    poses = _to_np_poses(pi3_json.get("camera_poses"))
    if poses is None:
        raise ValueError("camera_poses missing/invalid in raw json")
    camera_xyz = poses[:, :3, 3].astype(float)

    wp_metric = None
    if not args.no_waypoints:
        wp = _to_np_waypoints(pi3_json.get("waypoints_norm"))
        if wp is not None:
            scale = 1.0
            try:
                if moge_json.get("scale") is not None:
                    scale = float(moge_json["scale"])
            except Exception:
                scale = 1.0
            wp_metric = wp * scale + camera_xyz[0]

    if args.align == "center_scale":
        scale, t = _fit_center_scale(camera_xyz, cloud_xyz)
        camera_xyz = camera_xyz * scale + t
        if wp_metric is not None:
            wp_metric = wp_metric * scale + t

    cloud_xyz, cloud_colors, removed_cloud_points = _carve_cloud_near_paths(
        cloud_xyz=cloud_xyz,
        cloud_colors=cloud_colors,
        camera_xyz=camera_xyz,
        wp_metric=wp_metric,
        radius=float(args.trajectory_clearance_radius),
    )

    title = f"{ply_path.name} + {raw_json_path.name} | align={args.align}"
    _plot_overlay(
        cloud_xyz=cloud_xyz,
        cloud_colors=cloud_colors,
        camera_xyz=camera_xyz,
        wp_metric=wp_metric,
        output_path=out_path,
        title=title,
        point_size=float(args.point_size),
        cloud_alpha=float(args.cloud_alpha),
        cloud_gamma=float(args.cloud_gamma),
        cloud_contrast=float(args.cloud_contrast),
        camera_line_width=float(args.camera_line_width),
        waypoint_line_width=float(args.waypoint_line_width),
    )

    cloud_min = cloud_xyz.min(axis=0)
    cloud_max = cloud_xyz.max(axis=0)
    in_box = np.logical_and(camera_xyz >= cloud_min, camera_xyz <= cloud_max).all(axis=1).mean()

    print(f"ply={ply_path}")
    print(f"raw_json={raw_json_path}")
    print(f"output_png={out_path}")
    print(f"align_mode={args.align}")
    print(f"camera_points={camera_xyz.shape[0]}")
    print(f"waypoints_points={0 if wp_metric is None else wp_metric.shape[0]}")
    print(f"camera_inside_cloud_box_ratio={in_box:.3f}")
    print(f"cloud_points_removed_near_paths={removed_cloud_points}")


if __name__ == "__main__":
    main()
