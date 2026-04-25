import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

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


def _mark_key_and_process_points(
    ax,
    pts: np.ndarray,
    prefix: str,
    process_color: str,
    start_color: str = "#00c853",
    end_color: str = "#d50000",
    start_marker_offset: Optional[np.ndarray] = None,
    end_marker_offset: Optional[np.ndarray] = None,
):
    if pts.shape[0] < 2:
        return

    # Process points = all points except start/end.
    if pts.shape[0] > 2:
        mids = pts[1:-1]
        ax.scatter(
            mids[:, 0],
            mids[:, 1],
            mids[:, 2],
            s=18,
            marker="o",
            color=process_color,
            alpha=0.9,
            edgecolors="none",
            label=f"{prefix} process points",
            zorder=5,
        )

    p0 = pts[0]
    p1 = pts[-1]
    if start_marker_offset is None:
        start_marker_offset = np.zeros(3, dtype=float)
    if end_marker_offset is None:
        end_marker_offset = np.zeros(3, dtype=float)
    p0_mark = p0 + np.asarray(start_marker_offset, dtype=float)
    p1_mark = p1 + np.asarray(end_marker_offset, dtype=float)
    ax.scatter(
        [p0_mark[0]],
        [p0_mark[1]],
        [p0_mark[2]],
        s=110,
        marker="o",
        color=start_color,
        edgecolors="black",
        linewidths=0.9,
        label=f"{prefix} start",
        zorder=7,
    )
    ax.text(p0_mark[0], p0_mark[1], p0_mark[2], " S", color=start_color, fontsize=10, zorder=8)

    ax.scatter(
        [p1_mark[0]],
        [p1_mark[1]],
        [p1_mark[2]],
        s=120,
        marker="^",
        color=end_color,
        edgecolors="black",
        linewidths=0.9,
        label=f"{prefix} end",
        zorder=7,
    )
    ax.text(p1_mark[0], p1_mark[1], p1_mark[2], " E", color=end_color, fontsize=10, zorder=8)


def main():
    parser = argparse.ArgumentParser(
        description="Open interactive trajectory window from navDreamer raw json (pi3+moge2)."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to raw json, e.g. dream_xxx_pi3_moge2_raw.json",
    )
    parser.add_argument(
        "--show-waypoints",
        action="store_true",
        help="Overlay metric waypoints (waypoints_norm * moge2.scale + origin)",
    )
    parser.add_argument(
        "--show-arrows",
        action="store_true",
        help="Show forward-direction arrows (disabled by default for clean view)",
    )
    parser.add_argument(
        "--show-camera-points",
        action="store_true",
        help="Show camera center points (disabled by default for clean view)",
    )
    parser.add_argument(
        "--arrow-step",
        type=int,
        default=0,
        help="Direction arrow stride (0 = auto)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = (Path.cwd() / input_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(str(input_path))

    data = json.loads(input_path.read_text(encoding="utf-8"))
    pi3_json = _pick_pi3_payload(data)
    moge_json = _pick_moge_payload(data)

    poses = _to_np_poses(pi3_json.get("camera_poses"))
    if poses is None:
        raise ValueError("camera_poses missing or invalid")
    camera_xyz = poses[:, :3, 3]
    camera_forward = poses[:, :3, 2]

    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="3d")

    if args.show_camera_points:
        frame_idx = np.arange(camera_xyz.shape[0])
        ax.scatter(
            camera_xyz[:, 0],
            camera_xyz[:, 1],
            camera_xyz[:, 2],
            c=frame_idx,
            cmap="viridis",
            s=20,
            label="camera centers",
        )
    ax.plot(
        camera_xyz[:, 0],
        camera_xyz[:, 1],
        camera_xyz[:, 2],
        color="#1f77b4",
        linewidth=2.0,
        label="PI3 camera_poses trajectory (raw)",
    )

    if args.show_arrows:
        step = int(args.arrow_step) if int(args.arrow_step) > 0 else max(1, camera_xyz.shape[0] // 12)
        q = camera_xyz[::step]
        d = camera_forward[::step]
        ax.quiver(
            q[:, 0],
            q[:, 1],
            q[:, 2],
            d[:, 0],
            d[:, 1],
            d[:, 2],
            length=0.08,
            normalize=True,
            color="red",
            linewidth=1.0,
            alpha=0.85,
        )

    _mark_key_and_process_points(
        ax,
        camera_xyz,
        prefix="camera",
        process_color="#4fa3ff",
        start_color="#00c853",
        end_color="#d50000",
    )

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
            ax.plot(
                wp_metric[:, 0],
                wp_metric[:, 1],
                wp_metric[:, 2],
                color="#ff7f0e",
                linewidth=2.0,
                label="PI3 waypoints after MoGe2 scale",
            )
            # If waypoint start/end overlap camera start/end, slightly lift waypoint markers so both are visible.
            span = np.ptp(camera_xyz, axis=0)
            scale_span = float(np.max(span)) if span.size else 1.0
            eps = max(1e-9, scale_span * 1e-6)
            marker_lift = max(0.03, scale_span * 0.02)
            wp_start_off = np.zeros(3, dtype=float)
            wp_end_off = np.zeros(3, dtype=float)
            if float(np.linalg.norm(wp_metric[0] - camera_xyz[0])) <= eps:
                wp_start_off[2] = marker_lift
            if float(np.linalg.norm(wp_metric[-1] - camera_xyz[-1])) <= eps:
                wp_end_off[2] = marker_lift
            _mark_key_and_process_points(
                ax,
                wp_metric,
                prefix="waypoint",
                process_color="#ffb74d",
                start_color="#00bcd4",
                end_color="#ff6f00",
                start_marker_offset=wp_start_off,
                end_marker_offset=wp_end_off,
            )

    title = f"Interactive Trajectory Viewer | {input_path.name}"
    ax.set_title(title)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend(loc="best")

    print(f"Opening interactive window for: {input_path}")
    print("Line meaning:")
    print("- Blue line  : PI3 camera_poses trajectory (raw trajectory decoded by PI3).")
    if args.show_waypoints:
        print("- Orange line: PI3 waypoints transformed to metric with MoGe2 scale.")
    print("- Process points: all intermediate points (excluding start/end).")
    print("Tip: left-drag rotate, right-drag pan, scroll zoom, close window to exit.")
    plt.show()


if __name__ == "__main__":
    main()
