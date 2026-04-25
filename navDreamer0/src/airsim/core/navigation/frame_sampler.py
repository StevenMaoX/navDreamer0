import base64
import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


class VideoFrameSampler:
    """Uniformly sample key frames from generated videos."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """初始化帧采样参数，例如采样帧数和调试保存开关。"""
        self.config = config or {}
        self.default_num_frames = int(self.config.get("num_frames", 8))
        self.save_debug_frames = bool(self.config.get("save_debug_frames", False))
        self.debug_dir = str(self.config.get("debug_dir", "sampled_frames"))
        if self.save_debug_frames:
            os.makedirs(self.debug_dir, exist_ok=True)

    def sample_frames(self, video_path: str, num_frames: Optional[int] = None) -> List[np.ndarray]:
        """从视频中按时间均匀采样关键帧，返回 BGR 图像列表。"""
        if not os.path.exists(video_path):
            return []

        k = int(num_frames or self.default_num_frames)
        k = max(2, k)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames: List[np.ndarray] = []

        if total > 0:
            indices = np.linspace(0, total - 1, k, dtype=int).tolist()
            seen = set()
            for idx in indices:
                if idx in seen:
                    continue
                seen.add(idx)
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(frame)
        else:
            # Fallback for codecs that cannot report frame count.
            all_frames = []
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                all_frames.append(frame)
            if all_frames:
                indices = np.linspace(0, len(all_frames) - 1, k, dtype=int).tolist()
                frames = [all_frames[i] for i in sorted(set(indices))]

        cap.release()

        if self.save_debug_frames:
            self._save_frames(video_path, frames)
        return frames

    @staticmethod
    def frame_to_base64(frame: np.ndarray) -> str:
        """将单帧图像编码为 base64，便于通过 HTTP 传给解码服务。"""
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            return ""
        return base64.b64encode(buffer).decode("utf-8")

    def _save_frames(self, video_path: str, frames: List[np.ndarray]):
        """将采样帧写入调试目录，便于人工检查采样质量。"""
        stem = os.path.splitext(os.path.basename(video_path))[0]
        subdir = os.path.join(self.debug_dir, stem)
        os.makedirs(subdir, exist_ok=True)
        for i, frame in enumerate(frames):
            cv2.imwrite(os.path.join(subdir, f"{i:02d}.jpg"), frame)
