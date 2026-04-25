import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

# Keep this module backend-agnostic when imported by interactive tools.
# For CLI rendering-to-file (this script run directly), enforce non-interactive Agg.
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PLY_TYPE_TO_DTYPE = {
    "char": "i1",
    "uchar": "u1",
    "short": "i2",
    "ushort": "u2",
    "int": "i4",
    "uint": "u4",
    "float": "f4",
    "double": "f8",
    "int8": "i1",
    "uint8": "u1",
    "int16": "i2",
    "uint16": "u2",
    "int32": "i4",
    "uint32": "u4",
    "float32": "f4",
    "float64": "f8",
}


def _parse_ply_header(fp) -> Dict[str, Any]:
    fmt = None
    vertex_count = None
    vertex_props: List[Tuple[str, str]] = []
    current_element: Optional[str] = None
    header_size = 0

    first = fp.readline()
    header_size += len(first)
    if not first or first.strip() != b"ply":
        raise ValueError("Not a PLY file")

    while True:
        line = fp.readline()
        if not line:
            raise ValueError("Invalid PLY header: missing end_header")
        header_size += len(line)
        s = line.decode("ascii", errors="ignore").strip()
        if not s:
            continue
        if s.startswith("comment "):
            continue
        if s.startswith("format "):
            parts = s.split()
            if len(parts) < 3:
                raise ValueError(f"Invalid format line: {s}")
            fmt = parts[1]
            continue
        if s.startswith("element "):
            parts = s.split()
            if len(parts) != 3:
                raise ValueError(f"Invalid element line: {s}")
            current_element = parts[1]
            if current_element == "vertex":
                vertex_count = int(parts[2])
            continue
        if s.startswith("property "):
            parts = s.split()
            if current_element == "vertex":
                if len(parts) >= 2 and parts[1] == "list":
                    raise ValueError("Unsupported PLY vertex property list")
                if len(parts) != 3:
                    raise ValueError(f"Invalid property line: {s}")
                ptype, pname = parts[1], parts[2]
                if ptype not in PLY_TYPE_TO_DTYPE:
                    raise ValueError(f"Unsupported PLY property type: {ptype}")
                vertex_props.append((pname, ptype))
            continue
        if s == "end_header":
            break

    if fmt is None:
        raise ValueError("Missing PLY format")
    if vertex_count is None:
        raise ValueError("Missing PLY vertex element")
    if not vertex_props:
        raise ValueError("No vertex properties found")

    return {
        "format": fmt,
        "vertex_count": vertex_count,
        "vertex_props": vertex_props,
        "header_size": header_size,
    }


def _build_vertex_dtype(vertex_props: List[Tuple[str, str]], endian_prefix: str):
    fields = []
    for name, ptype in vertex_props:
        fields.append((name, endian_prefix + PLY_TYPE_TO_DTYPE[ptype]))
    return np.dtype(fields)


def _extract_xyz_and_color(
    arr: np.ndarray, prop_names: List[str], color_names: Tuple[str, str, str] = ("red", "green", "blue")
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    needed = ("x", "y", "z")
    for n in needed:
        if n not in prop_names:
            raise ValueError(f"Missing vertex property: {n}")

    xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32, copy=False)

    colors = None
    if all(c in prop_names for c in color_names):
        r = arr[color_names[0]].astype(np.float32, copy=False)
        g = arr[color_names[1]].astype(np.float32, copy=False)
        b = arr[color_names[2]].astype(np.float32, copy=False)
        colors = np.column_stack([r, g, b])
        if np.nanmax(colors) > 1.0:
            colors = np.clip(colors / 255.0, 0.0, 1.0)
        else:
            colors = np.clip(colors, 0.0, 1.0)
    return xyz, colors


def load_ply_points(path: Path) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    with path.open("rb") as fp:
        info = _parse_ply_header(fp)
        fmt = info["format"]
        vertex_count = info["vertex_count"]
        props = info["vertex_props"]
        prop_names = [p[0] for p in props]

        if fmt == "binary_little_endian":
            dtype = _build_vertex_dtype(props, "<")
            arr = np.fromfile(fp, dtype=dtype, count=vertex_count)
        elif fmt == "binary_big_endian":
            dtype = _build_vertex_dtype(props, ">")
            arr = np.fromfile(fp, dtype=dtype, count=vertex_count)
        elif fmt == "ascii":
            name_to_idx = {name: i for i, (name, _) in enumerate(props)}
            usecols = [name_to_idx["x"], name_to_idx["y"], name_to_idx["z"]]
            has_color = all(c in name_to_idx for c in ("red", "green", "blue"))
            if has_color:
                usecols.extend([name_to_idx["red"], name_to_idx["green"], name_to_idx["blue"]])
            data = np.loadtxt(fp, dtype=np.float64, max_rows=vertex_count, usecols=usecols)
            if data.ndim == 1:
                data = data.reshape(1, -1)
            xyz = data[:, :3].astype(np.float32)
            colors = None
            if has_color and data.shape[1] >= 6:
                colors = np.clip(data[:, 3:6].astype(np.float32) / 255.0, 0.0, 1.0)
            return xyz, colors, info
        else:
            raise ValueError(f"Unsupported PLY format: {fmt}")

    xyz, colors = _extract_xyz_and_color(arr, prop_names)
    return xyz, colors, info


def _downsample(
    xyz: np.ndarray, colors: Optional[np.ndarray], max_points: int, seed: int
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if max_points <= 0 or xyz.shape[0] <= max_points:
        return xyz, colors
    rng = np.random.default_rng(seed)
    idx = rng.choice(xyz.shape[0], size=max_points, replace=False)
    xyz_out = xyz[idx]
    colors_out = colors[idx] if colors is not None else None
    return xyz_out, colors_out


def _set_axes_equal(ax, xyz: np.ndarray):
    mins = xyz.min(axis=0)
    maxs = xyz.max(axis=0)
    center = (mins + maxs) / 2.0
    span = float(np.max(maxs - mins))
    if span <= 1e-9:
        span = 1.0
    half = span / 2.0
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)


def render_point_cloud(
    xyz: np.ndarray,
    colors: Optional[np.ndarray],
    output_path: Path,
    title: str,
    point_size: float = 0.15,
):
    fig = plt.figure(figsize=(11, 9), dpi=160)
    ax = fig.add_subplot(111, projection="3d")

    if colors is not None:
        ax.scatter(
            xyz[:, 0], xyz[:, 1], xyz[:, 2],
            c=colors,
            s=point_size,
            marker=".",
            linewidths=0,
            alpha=0.95,
        )
    else:
        c = xyz[:, 2]
        ax.scatter(
            xyz[:, 0], xyz[:, 1], xyz[:, 2],
            c=c,
            cmap="viridis",
            s=point_size,
            marker=".",
            linewidths=0,
            alpha=0.95,
        )

    _set_axes_equal(ax, xyz)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.view_init(elev=22, azim=122)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize a PLY point cloud to PNG.")
    parser.add_argument("--input", required=True, help="Path to .ply")
    parser.add_argument("--output", default="", help="Output PNG path (default: <input_stem>_viz.png)")
    parser.add_argument("--max-points", type=int, default=200000, help="Random downsample limit for plotting")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for downsampling")
    parser.add_argument("--point-size", type=float, default=0.15, help="Matplotlib scatter point size")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = (Path.cwd() / input_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(str(input_path))

    output_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}_viz.png")
    if not output_path.is_absolute():
        output_path = (Path.cwd() / output_path).resolve()

    xyz, colors, info = load_ply_points(input_path)
    original_n = int(xyz.shape[0])
    xyz, colors = _downsample(xyz, colors, max_points=max(1, int(args.max_points)), seed=int(args.seed))
    plotted_n = int(xyz.shape[0])

    title = (
        f"{input_path.name} | format={info['format']} | "
        f"points={original_n:,} (plotted={plotted_n:,})"
    )
    render_point_cloud(
        xyz=xyz,
        colors=colors,
        output_path=output_path,
        title=title,
        point_size=float(args.point_size),
    )

    print(f"input_ply={input_path}")
    print(f"output_png={output_path}")
    print(f"format={info['format']}")
    print(f"vertex_count={original_n}")
    print(f"plotted_count={plotted_n}")
    print(f"has_rgb={'yes' if colors is not None else 'no'}")


if __name__ == "__main__":
    main()
