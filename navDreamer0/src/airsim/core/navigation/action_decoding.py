import base64
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from ..ui.ui_utils import Colors
from .frame_sampler import VideoFrameSampler


@dataclass
class DecoderResult:
    """pi3 decode output used by NavDreamer."""

    waypoints_norm: List[List[float]]
    yaw_deg: List[float]
    max_velocity: float
    max_acceleration: float
    reason: str = ""
    scale_hint: Optional[float] = None
    pi3_depth_npz_b64: Optional[str] = None


class PI3WaypointDecoder:
    """Decode waypoints from video frames using remote Pi3 or local fallback."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", True))
        self.endpoint = str(self.config.get("endpoint", "")).strip()
        self.api_key = str(self.config.get("api_key", "")).strip()
        self.timeout_sec = float(self.config.get("timeout_sec", 60.0))
        self.default_waypoints = int(self.config.get("default_waypoints", 6))
        self.max_velocity = float(self.config.get("default_max_velocity", 2.2))
        self.max_acceleration = float(self.config.get("default_max_acceleration", 2.5))

        # Remote Pi3 compatibility options.
        self.remote_accept_raw_pose = bool(self.config.get("remote_accept_raw_pose", True))
        self.pose_stride = max(1, int(self.config.get("pose_stride", 1)))
        self.pose_min_translation = float(self.config.get("pose_min_translation", 0.02))
        self.normalize_pose_waypoints = bool(self.config.get("normalize_pose_waypoints", True))
        self.max_waypoints_from_pose = max(2, int(self.config.get("max_waypoints_from_pose", self.default_waypoints)))
        # Force all decoder outputs to a fixed waypoint count so downstream modules stay aligned.
        self.force_waypoint_count = max(0, int(self.config.get("force_waypoint_count", 0)))
        # Ngrok free plan may require this header to bypass browser warning interstitial.
        self.ngrok_skip_browser_warning = bool(self.config.get("ngrok_skip_browser_warning", False))

    def decode(
        self,
        video_path: str,
        sampled_frames: List[np.ndarray],
        instruction: str,
        llm=None,
    ) -> Optional[DecoderResult]:
        if not self.enabled:
            return None

        if self.endpoint:
            remote = self._decode_remote(video_path, sampled_frames, instruction)
            if remote is not None:
                return remote

        return self._decode_heuristic(sampled_frames, instruction)

    def _decode_remote(
        self,
        video_path: str,
        sampled_frames: List[np.ndarray],
        instruction: str,
    ) -> Optional[DecoderResult]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.ngrok_skip_browser_warning:
            headers["ngrok-skip-browser-warning"] = "1"

        body = {
            "instruction": instruction,
            "video_path": video_path,
            "frames_b64": [VideoFrameSampler.frame_to_base64(f) for f in sampled_frames],
            "target_waypoints": self.default_waypoints,
            "return_fields": ["waypoints_norm", "yaw_deg", "camera_poses", "scale_hint", "pi3_depth_npz_b64"],
        }
        try:
            response = requests.post(self.endpoint, json=body, headers=headers, timeout=self.timeout_sec)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                return None

            # Prefer raw Pi3/Pi3X C2W poses when available so the client owns the
            # OpenCV-camera to AirSim-body axis conversion consistently.
            if self.remote_accept_raw_pose:
                poses = self._extract_camera_poses(data)
                if poses is not None:
                    waypoints, yaw, scale_hint = self._camera_poses_to_waypoints(poses)
                    if len(waypoints) >= 2:
                        waypoints, yaw = self._align_waypoints_and_yaws(waypoints, yaw)
                        return DecoderResult(
                            waypoints_norm=waypoints,
                            yaw_deg=yaw,
                            max_velocity=float(data.get("max_velocity", self.max_velocity)),
                            max_acceleration=float(data.get("max_acceleration", self.max_acceleration)),
                            reason=str(data.get("reason", "pi3_remote_camera_poses")),
                            scale_hint=scale_hint,
                            pi3_depth_npz_b64=self._to_optional_str(data.get("pi3_depth_npz_b64")),
                        )

            # Fallback contract: server returns waypoints directly.
            waypoints = self._normalize_waypoints(data.get("waypoints_norm", []))
            if len(waypoints) >= 2:
                yaw = self._normalize_yaws(data.get("yaw_deg", []), len(waypoints))
                waypoints, yaw = self._align_waypoints_and_yaws(waypoints, yaw)
                return DecoderResult(
                    waypoints_norm=waypoints,
                    yaw_deg=yaw,
                    max_velocity=float(data.get("max_velocity", self.max_velocity)),
                    max_acceleration=float(data.get("max_acceleration", self.max_acceleration)),
                    reason=str(data.get("reason", "pi3_remote_waypoints")),
                    scale_hint=self._to_optional_float(data.get("scale_hint")),
                    pi3_depth_npz_b64=self._to_optional_str(data.get("pi3_depth_npz_b64")),
                )

            return None
        except Exception as e:
            print(f"{Colors.YELLOW}[NavDreamer] pi3 remote decode failed: {e}{Colors.RESET}")
            return None

    def _decode_heuristic(self, sampled_frames: List[np.ndarray], instruction: str) -> DecoderResult:
        n = max(4, self.default_waypoints)
        t_values = np.linspace(0.0, 1.0, n)
        lateral, vertical = self._estimate_motion_bias(sampled_frames)

        waypoints = []
        yaw = []
        for t in t_values:
            x = float(t)
            y = float(lateral * math.sin(math.pi * t))
            z = float(vertical * math.sin(math.pi * t))
            waypoints.append([x, y, z])
            yaw.append(float(math.degrees(math.atan2(y, max(1e-3, x)))))
        waypoints, yaw = self._align_waypoints_and_yaws(waypoints, yaw)

        return DecoderResult(
            waypoints_norm=waypoints,
            yaw_deg=yaw,
            max_velocity=self.max_velocity,
            max_acceleration=self.max_acceleration,
            reason="pi3_placeholder_heuristic",
            scale_hint=None,
            pi3_depth_npz_b64=None,
        )

    @staticmethod
    def _extract_camera_poses(data: Dict[str, Any]) -> Optional[np.ndarray]:
        cand = data.get("camera_poses")
        if cand is None and isinstance(data.get("output"), dict):
            cand = data["output"].get("camera_poses")
        if cand is None:
            return None
        try:
            arr = np.asarray(cand, dtype=float)
            # Accept [N,4,4] or [1,N,4,4]
            if arr.ndim == 4 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim != 3 or arr.shape[1:] != (4, 4):
                return None
            return arr
        except Exception:
            return None

    def _camera_poses_to_waypoints(self, poses: np.ndarray) -> Tuple[List[List[float]], List[float], Optional[float]]:
        # 1) Convert Pi3/Pi3X OpenCV C2W camera centers into the first camera frame.
        # Pi3 poses are camera-to-world with OpenCV camera axes: x=right, y=down, z=forward.
        # NavDreamer internal local axes are x=forward, y=right, z=up.
        r0 = poses[0, :3, :3]
        t0 = poses[0, :3, 3]
        cam0_rdf = (poses[:, :3, 3] - t0) @ r0
        xyz = np.column_stack([cam0_rdf[:, 2], cam0_rdf[:, 0], -cam0_rdf[:, 1]])
        if xyz.shape[0] < 2:
            return [], [], None

        # 2) Downsample by stride.
        xyz = xyz[:: self.pose_stride]
        if xyz.shape[0] < 2:
            return [], [], None

        # 3) Remove almost-static points.
        filtered = [xyz[0]]
        for p in xyz[1:]:
            if np.linalg.norm(p - filtered[-1]) >= self.pose_min_translation:
                filtered.append(p)
        if len(filtered) < 2:
            filtered = [xyz[0], xyz[-1]]
        xyz = np.asarray(filtered, dtype=float)

        # 4) Local coordinates with first pose as origin.
        local = xyz - xyz[0]

        # 5) Keep Pi3 raw pose displacement when requested. This is the path
        # used by MoGe2/Pi3 median-ratio scale recovery: metric = raw_pose * S.
        total_path_len = float(np.sum(np.linalg.norm(np.diff(local, axis=0), axis=1)))
        scale_hint = total_path_len if self.normalize_pose_waypoints and total_path_len > 1e-6 else None

        if self.normalize_pose_waypoints:
            end_norm = float(np.linalg.norm(local[-1]))
            denom = max(end_norm, 1e-6)
            local = local / denom

        # 6) Uniformly resample waypoint count.
        local = self._uniform_resample_points(local, self.max_waypoints_from_pose)
        if local.shape[0] < 2:
            return [], [], scale_hint

        # 7) Build yaw from XY forward direction.
        yaw = []
        for i in range(local.shape[0] - 1):
            dxy = local[i + 1, :2] - local[i, :2]
            y = float(math.degrees(math.atan2(dxy[1], max(1e-6, dxy[0]))))
            yaw.append(y)
        yaw.append(yaw[-1] if yaw else 0.0)

        waypoints = [[float(p[0]), float(p[1]), float(p[2])] for p in local]
        waypoints[0] = [0.0, 0.0, 0.0]
        return waypoints, yaw, scale_hint

    @staticmethod
    def _uniform_resample_points(points: np.ndarray, target_n: int) -> np.ndarray:
        if points.shape[0] <= target_n:
            return points
        idx = np.linspace(0, points.shape[0] - 1, target_n, dtype=int)
        idx = np.unique(idx)
        return points[idx]

    def _align_waypoints_and_yaws(
        self, waypoints: List[List[float]], yaw_deg: List[float]
    ) -> Tuple[List[List[float]], List[float]]:
        target_n = self.force_waypoint_count if self.force_waypoint_count >= 2 else 0
        if target_n <= 0 or len(waypoints) < 2:
            return waypoints, self._normalize_yaws(yaw_deg, len(waypoints))

        aligned = self._resample_waypoints(waypoints, target_n)
        if len(aligned) < 2:
            return aligned, self._normalize_yaws(yaw_deg, len(aligned))
        aligned[0] = [0.0, 0.0, 0.0]
        return aligned, self._build_yaws_from_waypoints(aligned)

    @staticmethod
    def _resample_waypoints(points: List[List[float]], target_n: int) -> List[List[float]]:
        arr = np.asarray(points, dtype=float)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 3:
            return []
        arr = arr[:, :3]
        if arr.shape[0] == target_n:
            return arr.tolist()

        seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(cum[-1])
        if total <= 1e-6:
            return np.repeat(arr[:1], target_n, axis=0).tolist()

        sample_pos = np.linspace(0.0, total, target_n)
        out = np.zeros((target_n, 3), dtype=float)
        for d in range(3):
            out[:, d] = np.interp(sample_pos, cum, arr[:, d])
        return out.tolist()

    @staticmethod
    def _build_yaws_from_waypoints(waypoints: List[List[float]]) -> List[float]:
        yaws: List[float] = []
        if len(waypoints) < 2:
            return [0.0] * len(waypoints)
        for i in range(len(waypoints) - 1):
            dxy = np.asarray(waypoints[i + 1][:2], dtype=float) - np.asarray(waypoints[i][:2], dtype=float)
            yaws.append(float(math.degrees(math.atan2(float(dxy[1]), max(1e-6, float(dxy[0]))))))
        yaws.append(yaws[-1] if yaws else 0.0)
        return yaws

    @staticmethod
    def _estimate_motion_bias(sampled_frames: List[np.ndarray]) -> Tuple[float, float]:
        if len(sampled_frames) < 2:
            return 0.0, 0.0
        first = sampled_frames[0]
        last = sampled_frames[-1]
        c1 = PI3WaypointDecoder._center_of_mass(first)
        c2 = PI3WaypointDecoder._center_of_mass(last)
        if c1 is None or c2 is None:
            return 0.0, 0.0
        dx = float(np.clip((c2[0] - c1[0]) / max(1.0, first.shape[1]), -0.5, 0.5))
        dy = float(np.clip((c2[1] - c1[1]) / max(1.0, first.shape[0]), -0.5, 0.5))
        return dx, dy

    @staticmethod
    def _center_of_mass(frame: np.ndarray):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        norm = gray.astype(np.float32) + 1e-6
        total = np.sum(norm)
        if total <= 1e-6:
            return None
        h, w = gray.shape[:2]
        xs = np.tile(np.arange(w, dtype=np.float32), (h, 1))
        ys = np.tile(np.arange(h, dtype=np.float32).reshape(-1, 1), (1, w))
        cx = float(np.sum(xs * norm) / total)
        cy = float(np.sum(ys * norm) / total)
        return cx, cy

    @staticmethod
    def _normalize_waypoints(points: Any) -> List[List[float]]:
        out = []
        if not isinstance(points, list):
            return out
        for p in points:
            if isinstance(p, list) and len(p) >= 3:
                try:
                    out.append([float(p[0]), float(p[1]), float(p[2])])
                except Exception:
                    continue
        if len(out) >= 1:
            out[0] = [0.0, 0.0, 0.0]
        return out

    @staticmethod
    def _normalize_yaws(yaws: Any, n: int) -> List[float]:
        out = []
        if isinstance(yaws, list):
            for y in yaws:
                try:
                    out.append(float(y))
                except Exception:
                    continue
        if len(out) < n:
            out.extend([0.0] * (n - len(out)))
        return out[:n]

    @staticmethod
    def _to_optional_float(value: Any) -> Optional[float]:
        try:
            if value is None:
                return None
            return float(value)
        except Exception:
            return None

    @staticmethod
    def _to_optional_str(value: Any) -> Optional[str]:
        if value is None:
            return None
        try:
            text = str(value).strip()
            return text or None
        except Exception:
            return None


class Moge2ScaleAligner:
    """Remote Moge2 aligner for recovering metric scale from a single RGB frame."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", True))
        self.endpoint = str(self.config.get("endpoint", "")).strip()
        self.api_key = str(self.config.get("api_key", "")).strip()
        self.timeout_sec = float(self.config.get("timeout_sec", 30.0))
        self.min_scale = float(self.config.get("min_scale", 0.4))
        self.max_scale = float(self.config.get("max_scale", 40.0))
        # Whether to include RGB frame in remote request; MoGe2 server uses it for geometry inference.
        self.send_image_b64 = bool(self.config.get("send_image_b64", True))
        # Whether to include task distance prior (meter) in remote request.
        self.send_desired_distance = bool(self.config.get("send_desired_distance", True))
        # Whether to include natural language command in remote request.
        self.send_instruction = bool(self.config.get("send_instruction", True))
        # Fallback confidence if server does not provide one.
        self.default_remote_confidence = float(self.config.get("default_remote_confidence", 0.7))
        # Minimum accepted remote confidence; below this value remote scale is discarded.
        self.min_remote_confidence = float(self.config.get("min_remote_confidence", 0.0))
        self.ngrok_skip_browser_warning = bool(self.config.get("ngrok_skip_browser_warning", False))

    def estimate_scale(
        self,
        waypoints_norm: np.ndarray,
        current: np.ndarray,
        desired_final: np.ndarray,
        scale_hint: Optional[float] = None,
        image_rgb: Optional[np.ndarray] = None,
        instruction: str = "",
        pi3_depth_npz_b64: Optional[str] = None,
    ) -> float:
        """Estimate metric scale by blending base geometry, remote Moge2 output, and optional Pi3 hint."""
        norm_distance = float(np.linalg.norm(waypoints_norm[-1])) if len(waypoints_norm) > 0 else 1.0
        target_distance = float(np.linalg.norm(desired_final - current))
        base_scale = target_distance / max(norm_distance, 1e-3)

        remote_scale = None
        remote_confidence = None
        remote_reason = None
        if self.enabled and self.endpoint:
            remote_scale, remote_confidence, remote_reason = self._request_remote_scale(
                waypoints_norm=waypoints_norm.tolist(),
                desired_distance_m=target_distance,
                image_rgb=image_rgb,
                instruction=instruction,
                scale_hint=scale_hint,
                pi3_depth_npz_b64=pi3_depth_npz_b64,
            )

        hint = scale_hint if scale_hint and scale_hint > 0 else None
        if remote_scale is not None:
            confidence = self.default_remote_confidence if remote_confidence is None else remote_confidence
            if not math.isfinite(confidence):
                confidence = self.default_remote_confidence
            confidence = float(np.clip(confidence, 0.0, 1.0))
            if confidence < self.min_remote_confidence:
                remote_scale = None
                confidence = 0.0
        else:
            confidence = 0.0

        if remote_scale is not None and remote_reason == "moge2_pi3_depth_median_ratio":
            return float(np.clip(remote_scale, self.min_scale, self.max_scale))

        if remote_scale is not None and hint is not None:
            # Blend remote estimate and Pi3 path-length hint first, then trust confidence for base fusion.
            remote_hint_scale = 0.6 * remote_scale + 0.4 * hint
            scale = confidence * remote_hint_scale + (1.0 - confidence) * base_scale
        elif remote_scale is not None:
            scale = confidence * remote_scale + (1.0 - confidence) * base_scale
        elif hint is not None:
            scale = 0.7 * hint + 0.3 * base_scale
        else:
            scale = base_scale
        return float(np.clip(scale, self.min_scale, self.max_scale))

    def _request_remote_scale(
        self,
        waypoints_norm: List[List[float]],
        desired_distance_m: float,
        image_rgb: Optional[np.ndarray],
        instruction: str,
        scale_hint: Optional[float] = None,
        pi3_depth_npz_b64: Optional[str] = None,
    ) -> Tuple[Optional[float], Optional[float], Optional[str]]:
        """Call remote MoGe2 service and parse `scale`/`confidence` from response."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.ngrok_skip_browser_warning:
            headers["ngrok-skip-browser-warning"] = "1"
        body: Dict[str, Any] = {"waypoints_norm": waypoints_norm}
        if self.send_desired_distance:
            body["desired_distance_m"] = float(desired_distance_m)
        if self.send_instruction and instruction:
            body["instruction"] = instruction
        if scale_hint is not None and math.isfinite(scale_hint) and scale_hint > 0:
            body["scale_hint"] = float(scale_hint)
        if pi3_depth_npz_b64:
            body["pi3_depth_npz_b64"] = pi3_depth_npz_b64
        if self.send_image_b64:
            image_b64 = self._encode_image_b64(image_rgb)
            if image_b64:
                body["image_b64"] = image_b64
        try:
            response = requests.post(self.endpoint, json=body, headers=headers, timeout=self.timeout_sec)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                return None, None, None
            value = data.get("scale")
            if value is None:
                return None, None, None
            scale = float(value)
            if not math.isfinite(scale) or scale <= 0:
                return None, None, None

            conf_val = data.get("confidence")
            confidence: Optional[float] = None
            if conf_val is not None:
                try:
                    confidence = float(conf_val)
                except Exception:
                    confidence = None
            reason = self._to_optional_str(data.get("reason"))
            return scale, confidence, reason
        except Exception as e:
            print(f"{Colors.YELLOW}[NavDreamer] Moge2 remote scale failed: {e}{Colors.RESET}")
            return None, None, None

    @staticmethod
    def _encode_image_b64(image_rgb: Optional[np.ndarray]) -> str:
        """Encode RGB frame to PNG base64 for remote HTTP transport."""
        if image_rgb is None:
            return ""
        try:
            image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR) if image_rgb.ndim == 3 else image_rgb
            ok, buffer = cv2.imencode(".png", image_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            if not ok:
                return ""
            return base64.b64encode(buffer).decode("utf-8")
        except Exception:
            return ""
