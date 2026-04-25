import argparse
import json
import os
from pathlib import Path
from typing import List
import importlib.util

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))


def load_oss_uploader_class(repo_root: Path):
    module_path = repo_root / "src" / "airsim" / "core" / "navigation" / "oss_uploader.py"
    spec = importlib.util.spec_from_file_location("navdreamer_oss_uploader", str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.OSSAutoUploader


def discover_files(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted([p for p in input_path.rglob("*.mp4") if p.is_file()])
    return []


def main():
    parser = argparse.ArgumentParser(description="Upload local videos to OSS and print reachable URLs.")
    parser.add_argument("--config", type=str, default="config.json", help="Path to navDreamer config file")
    parser.add_argument("--input", type=str, required=True, help="Video file or directory")
    parser.add_argument(
        "--prefix",
        type=str,
        default="",
        help="Optional object key prefix override (e.g. navdreamer/videos/session1)",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        if config_path.exists():
            config_path = config_path.resolve()
        else:
            config_path = (Path(__file__).resolve().parent.parent / args.config).resolve()

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    oss_cfg = dict(cfg.get("navdreamer", {}).get("video_sampling", {}).get("oss_upload", {}))
    if args.prefix:
        oss_cfg["object_prefix"] = args.prefix

    OSSAutoUploader = load_oss_uploader_class(PROJECT_ROOT)
    uploader = OSSAutoUploader(oss_cfg)
    if not uploader.available():
        print("OSS uploader is not configured. Please set navdreamer.video_sampling.oss_upload in config.")
        return 1

    input_path = Path(args.input)
    if not input_path.is_absolute():
        if input_path.exists():
            input_path = input_path.resolve()
        else:
            input_path = (Path.cwd() / input_path).resolve()

    files = discover_files(input_path)
    if not files:
        print(f"No mp4 files found: {input_path}")
        return 1

    print(f"Uploading {len(files)} files...")
    for path in files:
        try:
            url = uploader.upload_file(str(path))
            print(f"{path} -> {url}")
        except Exception as e:
            print(f"{path} -> FAILED: {e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
