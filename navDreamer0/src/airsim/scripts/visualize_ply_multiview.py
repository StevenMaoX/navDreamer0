import argparse
from pathlib import Path
from typing import Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visualize_ply import _downsample, _set_axes_equal, load_ply_points


def _resolve_path(path_text: str) -> Path:
    p = Path(path_text)
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve()
    return p


def _sanitize_points(
    xyz: np.ndarray,
    colors: Optional[np.ndarray],
    crop_percentile: Tuple[float, float],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    finite_mask = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite_mask]
    if colors is not None:
        colors = colors[finite_mask]

    lo_p, hi_p = crop_percentile
    lo = np.percentile(xyz, lo_p, axis=0)
    hi = np.percentile(xyz, hi_p, axis=0)
    keep = np.logical_and(xyz >= lo, xyz <= hi).all(axis=1)
    xyz = xyz[keep]
    if colors is not None:
        colors = colors[keep]
    return xyz, colors


def _scatter_2d(
    ax,
    x,
    y,
    colors: Optional[np.ndarray],
    c_fallback: np.ndarray,
    point_size: float,
    alpha_2d: float,
):
    if colors is not None:
        ax.scatter(x, y, c=colors, s=point_size, linewidths=0, alpha=alpha_2d, marker=".")
    else:
        ax.scatter(x, y, c=c_fallback, cmap="viridis", s=point_size, linewidths=0, alpha=alpha_2d, marker=".")
    ax.grid(True, alpha=0.25)


def render_multiview(
    xyz: np.ndarray,
    colors: Optional[np.ndarray],
    output_path: Path,
    title: str,
    point_size: float = 0.25,
    alpha_3d: float = 0.92,
    alpha_2d: float = 0.92,
    elev: float = 22.0,
    azim: float = 120.0,
):
    fig = plt.figure(figsize=(13, 11), dpi=150)
    fig.patch.set_facecolor("#efefef")
    fig.suptitle(title, fontsize=14, y=0.98)

    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.2], height_ratios=[1.1, 1.0], wspace=0.35, hspace=0.28)

    # 3D
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    if colors is not None:
        ax3d.scatter(
            xyz[:, 0], xyz[:, 1], xyz[:, 2],
            c=colors,
            s=point_size,
            marker=".",
            linewidths=0,
            alpha=alpha_3d,
        )
    else:
        ax3d.scatter(
            xyz[:, 0], xyz[:, 1], xyz[:, 2],
            c=xyz[:, 2],
            cmap="viridis",
            s=point_size,
            marker=".",
            linewidths=0,
            alpha=alpha_3d,
        )
    _set_axes_equal(ax3d, xyz)
    ax3d.set_title("Point Cloud 3D", fontsize=13)
    ax3d.set_xlabel("X")
    ax3d.set_ylabel("Y")
    ax3d.set_zlabel("Z")
    ax3d.view_init(elev=elev, azim=azim)
    ax3d.grid(True, alpha=0.25)

    # XY top view
    ax_xy = fig.add_subplot(gs[0, 1])
    _scatter_2d(ax_xy, xyz[:, 0], xyz[:, 1], colors, xyz[:, 2], point_size, alpha_2d)
    ax_xy.set_title("Top View (X-Y)", fontsize=13)
    ax_xy.set_xlabel("X")
    ax_xy.set_ylabel("Y")
    ax_xy.set_aspect("equal", adjustable="box")

    # XZ side view
    ax_xz = fig.add_subplot(gs[1, 0])
    _scatter_2d(ax_xz, xyz[:, 0], xyz[:, 2], colors, xyz[:, 1], point_size, alpha_2d)
    ax_xz.set_title("Side View (X-Z)", fontsize=13)
    ax_xz.set_xlabel("X")
    ax_xz.set_ylabel("Z")
    ax_xz.set_aspect("equal", adjustable="box")

    # YZ front view
    ax_yz = fig.add_subplot(gs[1, 1])
    _scatter_2d(ax_yz, xyz[:, 1], xyz[:, 2], colors, xyz[:, 0], point_size, alpha_2d)
    ax_yz.set_title("Front View (Y-Z)", fontsize=13)
    ax_yz.set_xlabel("Y")
    ax_yz.set_ylabel("Z")
    ax_yz.set_aspect("equal", adjustable="box")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Render PLY as 3D + XY/XZ/YZ multi-view figure.")
    parser.add_argument("--input", required=True, help="Path to .ply")
    parser.add_argument("--output", default="", help="Output PNG path (default: <input_stem>_multiview.png)")
    parser.add_argument("--max-points", type=int, default=180000, help="Downsample cap for plotting")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for downsampling")
    parser.add_argument("--point-size", type=float, default=0.22, help="Scatter point size")
    parser.add_argument("--crop-low", type=float, default=0.5, help="Low percentile for robust crop")
    parser.add_argument("--crop-high", type=float, default=99.5, help="High percentile for robust crop")
    parser.add_argument("--alpha-3d", type=float, default=0.92, help="Point alpha in 3D subplot")
    parser.add_argument("--alpha-2d", type=float, default=0.92, help="Point alpha in 2D subplots")
    parser.add_argument("--elev", type=float, default=22.0, help="3D camera elevation")
    parser.add_argument("--azim", type=float, default=120.0, help="3D camera azimuth")
    args = parser.parse_args()

    input_path = _resolve_path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(str(input_path))
    output_path = _resolve_path(args.output) if args.output else input_path.with_name(f"{input_path.stem}_multiview.png")

    xyz, colors, _ = load_ply_points(input_path)
    xyz, colors = _downsample(
        xyz,
        colors,
        max_points=max(1, int(args.max_points)),
        seed=int(args.seed),
    )
    xyz, colors = _sanitize_points(
        xyz,
        colors,
        crop_percentile=(float(args.crop_low), float(args.crop_high)),
    )

    shown_n = int(xyz.shape[0])
    title = f"{input_path.name}  |  shown points: {shown_n:,}"
    render_multiview(
        xyz=xyz,
        colors=colors,
        output_path=output_path,
        title=title,
        point_size=float(args.point_size),
        alpha_3d=float(args.alpha_3d),
        alpha_2d=float(args.alpha_2d),
        elev=float(args.elev),
        azim=float(args.azim),
    )

    print(f"input_ply={input_path}")
    print(f"output_png={output_path}")
    print(f"shown_points={shown_n}")
    print(f"has_rgb={'yes' if colors is not None else 'no'}")


if __name__ == "__main__":
    main()
