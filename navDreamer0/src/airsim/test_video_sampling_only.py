import argparse
import base64
import importlib.util
import json
from pathlib import Path


def load_video_sampler_class(repo_root: Path):
    module_path = repo_root / "src" / "airsim" / "core" / "navigation" / "video_model_sampler.py"
    source = module_path.read_text(encoding="utf-8")
    source = source.replace(
        "from ..ui.ui_utils import Colors",
        "class Colors:\n    CYAN=''\n    YELLOW=''\n    RESET=''",
    )
    namespace = {}
    exec(compile(source, str(module_path), "exec"), namespace)
    return namespace["VideoModelSampler"]


def main():
    parser = argparse.ArgumentParser(description="Test video sampling API only.")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config json")
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument("--prompt", type=str, required=True, help="Prompt/instruction")
    parser.add_argument("--samples", type=int, default=1, help="Number of videos to generate")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        if config_path.exists():
            config_path = config_path.resolve()
        else:
            config_path = (Path(__file__).resolve().parent / args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    video_cfg = dict(config.get("navdreamer", {}).get("video_sampling", {}))
    video_cfg["enabled"] = True

    image_path = Path(args.image)
    if not image_path.is_absolute():
        if image_path.exists():
            image_path = image_path.resolve()
        else:
            image_path = (Path(__file__).resolve().parent / image_path).resolve()
    image_b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")

    VideoModelSampler = load_video_sampler_class(repo_root)
    sampler = VideoModelSampler(video_cfg)
    paths = sampler.generate_videos(image_base64=image_b64, prompt=args.prompt, num_samples=args.samples)

    print("generated_paths:", paths)
    for p in paths:
        fp = Path(p)
        if not fp.is_absolute():
            fp = (Path.cwd() / fp).resolve()
        print(f"- {fp} ({fp.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
