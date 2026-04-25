import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from ..ui.ui_utils import Colors
from .action_decoding import Moge2ScaleAligner, PI3WaypointDecoder
from .frame_sampler import VideoFrameSampler
from .video_model_sampler import VideoModelSampler


@dataclass
class TrajectoryCandidate:
    """单条候选轨迹数据结构（归一化航点 + 动力学约束 + 元信息）。"""
    waypoints_norm: List[List[float]]
    yaw_deg: List[float]
    max_velocity: float
    max_acceleration: float
    reason: str = ""
    source_video: str = ""
    sampled_frame_count: int = 0
    scale_hint: Optional[float] = None
    scale_image_rgb: Optional[np.ndarray] = None
    pi3_depth_npz_b64: Optional[str] = None


@dataclass
class CandidateScore:
    """候选轨迹评分结果（TP/AS/SC 与是否通过）。"""
    status: str
    tp: float
    action_safety: float
    scene_consistency: float
    total: float
    reason: str = ""


class NavDreamerNavigator:
    """NavDreamer-style high-level planner + low-level EgoPlanner executor."""

    def __init__(self, planner, llm_interface, visual_detector, config: Optional[Dict[str, Any]] = None):
        """初始化 NavDreamer 主流程和各子模块（视频采样/帧抽样/解码/尺度恢复）。"""
        self.planner = planner
        self.llm = llm_interface
        self.detector = visual_detector
        self.config = config or {}

        self.enabled = bool(self.config.get("enabled", True))
        self.num_samples = int(self.config.get("num_samples", 4))
        self.num_waypoints = int(self.config.get("candidate_waypoints", 6))
        self.use_vlm_judge = bool(self.config.get("use_vlm_judge", True))
        self.search_360 = bool(self.config.get("search_360", True))
        self.waypoint_timeout_sec = float(self.config.get("waypoint_timeout_sec", 45.0))
        self.waypoint_reach_tolerance = float(self.config.get("waypoint_reach_tolerance", 1.0))
        self.min_scale = float(self.config.get("min_scale", 0.4))
        self.max_scale = float(self.config.get("max_scale", 40.0))
        self.max_velocity_bounds = self.config.get("max_velocity_bounds", [0.8, 5.0])
        self.max_acceleration_bounds = self.config.get("max_acceleration_bounds", [0.5, 6.0])
        self.moge2_use_video_frame = bool(self.config.get("moge2_use_video_frame", True))

        self.video_sampler = VideoModelSampler(self.config.get("video_sampling", {}))
        self.frame_sampler = VideoFrameSampler(self.config.get("frame_sampling", {}))
        pi3_cfg = dict(self.config.get("pi3", {}))
        # Keep waypoint format aligned across Pi3 decode -> scale alignment -> execution.
        pi3_cfg["default_waypoints"] = self.num_waypoints
        pi3_cfg["force_waypoint_count"] = self.num_waypoints
        if "max_waypoints_from_pose" not in pi3_cfg:
            pi3_cfg["max_waypoints_from_pose"] = self.num_waypoints
        self.pi3_decoder = PI3WaypointDecoder(pi3_cfg)
        moge_cfg = dict(self.config.get("moge2", {}))
        moge_cfg.setdefault("min_scale", self.min_scale)
        moge_cfg.setdefault("max_scale", self.max_scale)
        self.moge2_aligner = Moge2ScaleAligner(moge_cfg)
        self.video_sample_frames = int(self.config.get("video_sample_frames", self.frame_sampler.default_num_frames))
        self.video_prompt_template = str(self.config.get("video_prompt_template", "")).strip()
        self.video_negative_prompt = str(self.config.get("video_negative_prompt", "")).strip()
        self.video_prompt_mode = str(self.config.get("video_prompt_mode", "refined")).strip().lower() or "refined"
        if self.video_prompt_mode not in ("legacy", "refined"):
            self.video_prompt_mode = "refined"
        self.video_oversample_factor = max(1.0, float(self.config.get("video_oversample_factor", 1.0)))
        self.log_video_prompt = bool(self.config.get("log_video_prompt", False))
        refiner_cfg = self.config.get("video_prompt_refiner", {})
        if not isinstance(refiner_cfg, dict):
            refiner_cfg = {}
        self.video_prompt_refiner_enabled = bool(refiner_cfg.get("enabled", False))
        self.video_prompt_refiner_model = str(refiner_cfg.get("model", "gpt-5.4")).strip() or "gpt-5.4"
        self.video_prompt_refiner_base_url = (
            str(refiner_cfg.get("base_url", "")).strip() or "https://api.zhizengzeng.com/v1"
        )
        self.video_prompt_refiner_max_tokens = max(128, int(refiner_cfg.get("max_tokens", 420)))
        self.video_prompt_refiner_temperature = float(refiner_cfg.get("temperature", 0.2))
        self.video_prompt_refiner_timeout_sec = max(5.0, float(refiner_cfg.get("timeout_sec", 45.0)))
        self.video_prompt_refiner_log_response = bool(refiner_cfg.get("log_response", False))
        self.video_prompt_refiner_system_prompt = str(
            refiner_cfg.get(
                "system_prompt",
                (
                    "You are an expert prompt engineer for first-person drone navigation video generation. "
                    "Given one start frame and a user instruction, produce one concise, high-quality prompt "
                    "that preserves scene geometry and navigation intent while maximizing motion realism. "
                    "Output only the final prompt text."
                ),
            )
        ).strip()
        root_cfg = getattr(self.llm, "config", None) if self.llm is not None else None
        root_api_key = ""
        if root_cfg is not None and hasattr(root_cfg, "get"):
            try:
                root_api_key = str(root_cfg.get("OPENAI_API_KEY", "")).strip()
                self.video_prompt_refiner_base_url = (
                    self.video_prompt_refiner_base_url
                    or str(root_cfg.get("OPENAI_BASE_URL", "https://api.zhizengzeng.com/v1")).strip()
                )
            except Exception:
                root_api_key = ""
        self.video_prompt_refiner_api_key = (
            str(refiner_cfg.get("api_key", "")).strip()
            or os.getenv("OPENAI_API_KEY", "").strip()
            or root_api_key
        )

        quality_cfg = self.config.get("video_quality_filter", {})
        if not isinstance(quality_cfg, dict):
            quality_cfg = {}
        self.video_quality_filter_enabled = bool(quality_cfg.get("enabled", True))
        self.video_quality_min_frames = max(4, int(quality_cfg.get("min_frames", 12)))
        self.video_quality_max_eval_frames = max(8, int(quality_cfg.get("max_eval_frames", 48)))
        self.video_quality_min_motion_mean = float(quality_cfg.get("min_motion_mean", 1.2))
        self.video_quality_max_motion_cv = float(quality_cfg.get("max_motion_cv", 1.8))
        self.video_quality_max_jump_ratio = float(quality_cfg.get("max_jump_ratio", 6.0))
        self.video_quality_min_score = float(quality_cfg.get("min_quality_score", 0.15))

        judge_cfg = self.config.get("video_judge", {})
        if not isinstance(judge_cfg, dict):
            judge_cfg = {}
        self.video_judge_enabled = bool(judge_cfg.get("enabled", True))
        self.video_judge_select_top_k = max(1, int(judge_cfg.get("select_top_k", 1)))
        self.video_judge_require_pass = bool(judge_cfg.get("require_pass", True))
        self.video_judge_fps = max(1, int(judge_cfg.get("video_fps", 2)))
        self.video_judge_transport = str(judge_cfg.get("transport", "dashscope_local_file")).strip().lower()
        self.video_judge_url_template = str(judge_cfg.get("video_url_template", "")).strip()
        self.video_judge_allow_file_url = bool(judge_cfg.get("allow_file_url", False))
        self.video_judge_dashscope_api_key = str(
            judge_cfg.get("dashscope_api_key", "")
        ).strip() or os.getenv("DASHSCOPE_API_KEY", "").strip()
        if not self.video_judge_dashscope_api_key:
            sampling_cfg = self.config.get("video_sampling", {})
            if isinstance(sampling_cfg, dict):
                self.video_judge_dashscope_api_key = str(sampling_cfg.get("api_key", "")).strip()
        self.video_judge_model_override = str(judge_cfg.get("model_override", "")).strip()
        self.video_judge_max_tokens = max(256, int(judge_cfg.get("max_tokens", 1200)))
        self.video_judge_temperature = float(judge_cfg.get("temperature", 0.0))
        self.video_judge_log_prompt = bool(judge_cfg.get("log_prompt", False))
        weights = judge_cfg.get("weights", {})
        if not isinstance(weights, dict):
            weights = {}
        self.video_judge_w_tp = float(weights.get("task_performance", 1.4))
        self.video_judge_w_as = float(weights.get("action_safety", 0.8))
        self.video_judge_w_sc = float(weights.get("scene_consistency", 0.8))
        self.video_judge_prompt_template = str(judge_cfg.get("prompt_template", "")).strip()
        precomputed_cfg = self.config.get("precomputed_raw_json", {})
        if not isinstance(precomputed_cfg, dict):
            precomputed_cfg = {}
        self.precomputed_raw_enabled = bool(precomputed_cfg.get("enabled", False))
        self.precomputed_raw_path = str(precomputed_cfg.get("path", "")).strip()
        self.precomputed_use_moge2_scale = bool(precomputed_cfg.get("use_moge2_scale", True))
        self.precomputed_fallback_scale = float(precomputed_cfg.get("fallback_scale", 1.0))
        self.precomputed_scale_multiplier = float(precomputed_cfg.get("scale_multiplier", 1.0))
        self.precomputed_reach_tolerance = float(precomputed_cfg.get("reach_tolerance", 0.15))
        self.precomputed_goal_tolerance = float(precomputed_cfg.get("planner_goal_tolerance", 0.15))
        self.precomputed_execution_mode = str(precomputed_cfg.get("execution_mode", "direct_move")).strip().lower()
        if self.precomputed_execution_mode not in ("direct_move", "ego_planner"):
            self.precomputed_execution_mode = "direct_move"
        self.precomputed_direct_move_velocity = float(precomputed_cfg.get("direct_move_velocity", 1.5))
        self.precomputed_direct_move_timeout_sec = float(
            precomputed_cfg.get("direct_move_timeout_sec", self.waypoint_timeout_sec)
        )
        self.precomputed_direct_move_poll_interval_sec = float(
            precomputed_cfg.get("direct_move_poll_interval_sec", 0.2)
        )
        self.precomputed_disable_fallback = bool(precomputed_cfg.get("disable_fallback", True))

        remote_cfg = self.config.get("remote_server", {})
        if not isinstance(remote_cfg, dict):
            remote_cfg = {}
        self.remote_server_enabled = bool(remote_cfg.get("enabled", False))
        self.remote_server_endpoint = (
            str(remote_cfg.get("endpoint", "")).strip()
            or os.getenv("NAVDREAMER_SERVER_URL", "").strip()
        )
        self.remote_server_api_key = str(remote_cfg.get("api_key", "")).strip()
        self.remote_server_timeout_sec = float(remote_cfg.get("timeout_sec", 900.0))
        self.remote_server_disable_fallback = bool(remote_cfg.get("disable_fallback", True))
        self.remote_server_scale_multiplier = float(remote_cfg.get("scale_multiplier", 1.0))
        self.remote_server_fallback_scale = float(remote_cfg.get("fallback_scale", 1.0))
        self.remote_server_execution_mode = str(remote_cfg.get("execution_mode", "ego_planner")).strip().lower()
        if self.remote_server_execution_mode not in ("ego_planner", "direct_move"):
            self.remote_server_execution_mode = "ego_planner"
        self.remote_server_direct_move_velocity = float(remote_cfg.get("direct_move_velocity", 1.5))
        self.remote_server_ngrok_skip_browser_warning = bool(remote_cfg.get("ngrok_skip_browser_warning", False))

    def navigate(self, user_command: str) -> Tuple[bool, str]:
        """导航总入口：目标检测 -> 候选轨迹生成/筛选 -> waypoint 执行。"""
        if not self.enabled:
            return False, "navdreamer_disabled"
        if self.remote_server_enabled:
            return self._navigate_with_remote_server(user_command)
        if self.precomputed_raw_enabled:
            print(f"{Colors.CYAN}[NavDreamer] Using precomputed trajectory raw json{Colors.RESET}")
            return self._navigate_from_precomputed_raw_json(user_command)
        if self.detector is None:
            return False, "visual_detector_unavailable"

        client = self.planner.client
        print(f"{Colors.YELLOW}[NavDreamer] Dreaming trajectories...{Colors.RESET}")

        target_found, target_position = self.detector.detect_visual_target(
            client, user_command, search_360=self.search_360
        )
        if not target_found or target_position == (0, 0, 0):
            return False, "target_not_found"

        current = self.planner.get_drone_pose()["position"]
        target = np.array(target_position, dtype=float)
        desired_final = self._compute_standoff_goal(current, target)
        print(
            f"{Colors.CYAN}[NavDreamer] target=({target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f}), "
            f"goal=({desired_final[0]:.2f}, {desired_final[1]:.2f}, {desired_final[2]:.2f}){Colors.RESET}"
        )

        img_rgb, _, _, _ = self.detector.capture_rgbd(client)

        candidates: List[TrajectoryCandidate] = []
        candidates.extend(self._dream_candidates_from_video(img_rgb, user_command))
        if len(candidates) < self.num_samples:
            candidates.extend(self._dream_candidates_with_vlm(img_rgb, user_command, self.num_samples - len(candidates)))
        if len(candidates) < self.num_samples:
            candidates.extend(self._build_heuristic_candidates())

        if not candidates:
            return False, "trajectory_sampling_failed"

        selection = self._select_best_candidate(img_rgb, candidates, current, desired_final, user_command)
        if selection is None:
            return False, "no_valid_trajectory"

        candidate, world_waypoints, score = selection
        source = os.path.basename(candidate.source_video) if candidate.source_video else "non_video"
        print(
            f"{Colors.GREEN}[NavDreamer] selected trajectory score={score.total:.2f}, "
            f"status={score.status}, source={source}, reason={score.reason}{Colors.RESET}"
        )
        nav_ok, nav_reason = self._execute_waypoints(world_waypoints, candidate)
        return nav_ok, nav_reason

    def _navigate_with_remote_server(self, user_command: str) -> Tuple[bool, str]:
        """Send only the AirSim first frame + instruction to a server-side NavDreamer pipeline."""
        if not self.remote_server_endpoint:
            print(f"{Colors.YELLOW}[NavDreamer] remote_server.endpoint is empty{Colors.RESET}")
            return self._remote_or_fallback(user_command, "remote_server_endpoint_missing")
        if self.detector is None:
            print(f"{Colors.YELLOW}[NavDreamer] visual detector is required to capture the first frame{Colors.RESET}")
            return self._remote_or_fallback(user_command, "visual_detector_unavailable")

        try:
            print(f"{Colors.YELLOW}[NavDreamer] Requesting server-side trajectory...{Colors.RESET}")
            img_rgb, _, _, _ = self.detector.capture_rgbd(self.planner.client)
            image_b64 = self.detector.encode_image(img_rgb)
            payload = {
                "instruction": user_command,
                "image_b64": image_b64,
                "target_waypoints": self.num_waypoints,
            }
            headers = {"Content-Type": "application/json"}
            if self.remote_server_api_key:
                headers["Authorization"] = f"Bearer {self.remote_server_api_key}"
            if self.remote_server_ngrok_skip_browser_warning:
                headers["ngrok-skip-browser-warning"] = "1"

            response = requests.post(
                self.remote_server_endpoint,
                json=payload,
                headers=headers,
                timeout=self.remote_server_timeout_sec,
            )
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                return self._remote_or_fallback(user_command, "remote_server_invalid_json")

            candidate, scale = self._candidate_from_remote_response(data)
            current = np.asarray(self.planner.get_drone_pose()["position"], dtype=float)
            world_waypoints = self._to_metric_waypoints_direct(candidate, current, scale)
            source = os.path.basename(candidate.source_video) if candidate.source_video else "server_pipeline"
            print(
                f"{Colors.GREEN}[NavDreamer] server trajectory received: "
                f"waypoints={len(candidate.waypoints_norm)}, scale={scale:.3f}, source={source}{Colors.RESET}"
            )
            if self.remote_server_execution_mode == "direct_move":
                return self._execute_waypoints_direct_move(
                    world_waypoints,
                    candidate,
                    move_velocity=self.remote_server_direct_move_velocity,
                )
            return self._execute_waypoints(world_waypoints, candidate)
        except Exception as e:
            print(f"{Colors.YELLOW}[NavDreamer] remote server pipeline failed: {e}{Colors.RESET}")
            return self._remote_or_fallback(user_command, "remote_server_failed")

    def _remote_or_fallback(self, user_command: str, reason: str) -> Tuple[bool, str]:
        if self.remote_server_disable_fallback:
            return False, reason
        was_enabled = self.remote_server_enabled
        self.remote_server_enabled = False
        try:
            print(f"{Colors.YELLOW}[NavDreamer] remote failed ({reason}), fallback to local pipeline{Colors.RESET}")
            return self.navigate(user_command)
        finally:
            self.remote_server_enabled = was_enabled

    def _candidate_from_remote_response(self, data: Dict[str, Any]) -> Tuple[TrajectoryCandidate, float]:
        candidate_obj = data.get("selected_candidate")
        if not isinstance(candidate_obj, dict):
            candidate_obj = data.get("candidate")
        if not isinstance(candidate_obj, dict):
            candidate_obj = data

        waypoints = self._normalize_waypoints(candidate_obj.get("waypoints_norm", []))
        if len(waypoints) < 2:
            raise ValueError("remote response does not contain valid waypoints_norm")
        yaws = self._normalize_yaws(candidate_obj.get("yaw_deg", []), len(waypoints))

        raw_scale = self._safe_float(candidate_obj.get("scale"), default=None)
        if raw_scale is None:
            raw_scale = self._safe_float(data.get("scale"), default=None)
        if raw_scale is None and isinstance(candidate_obj.get("moge2"), dict):
            raw_scale = self._safe_float(candidate_obj["moge2"].get("scale"), default=None)
        if raw_scale is None:
            raw_scale = self._safe_float(candidate_obj.get("scale_hint"), default=None)
        if raw_scale is None:
            raw_scale = self.remote_server_fallback_scale
        scale = float(np.clip(raw_scale * max(0.01, self.remote_server_scale_multiplier), self.min_scale, self.max_scale))

        candidate = TrajectoryCandidate(
            waypoints_norm=waypoints,
            yaw_deg=yaws,
            max_velocity=self._safe_float(
                candidate_obj.get("max_velocity"),
                default=float(getattr(self.pi3_decoder, "max_velocity", self.max_velocity_bounds[1])),
            ),
            max_acceleration=self._safe_float(
                candidate_obj.get("max_acceleration"),
                default=float(getattr(self.pi3_decoder, "max_acceleration", self.max_acceleration_bounds[1])),
            ),
            reason=str(candidate_obj.get("reason", data.get("reason", "remote_server"))),
            source_video=str(candidate_obj.get("source_video", data.get("source_video", ""))),
            sampled_frame_count=int(candidate_obj.get("sampled_frame_count", data.get("sampled_frame_count", 0)) or 0),
            scale_hint=scale,
            pi3_depth_npz_b64=self._safe_str(candidate_obj.get("pi3_depth_npz_b64")),
        )
        return candidate, scale

    def _navigate_from_precomputed_raw_json(self, user_command: str) -> Tuple[bool, str]:
        raw_path_text = self.precomputed_raw_path
        if not raw_path_text:
            print(f"{Colors.YELLOW}[NavDreamer] precomputed raw json path is empty{Colors.RESET}")
            return False, "precomputed_raw_json_path_missing"

        raw_path = Path(raw_path_text)
        if not raw_path.is_absolute():
            raw_path = (Path.cwd() / raw_path).resolve()
        if not raw_path.exists():
            print(f"{Colors.YELLOW}[NavDreamer] precomputed raw json not found: {raw_path}{Colors.RESET}")
            return False, "precomputed_raw_json_not_found"

        try:
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                print(f"{Colors.YELLOW}[NavDreamer] precomputed raw json must be an object{Colors.RESET}")
                return False, "precomputed_raw_json_invalid"
        except Exception as e:
            print(f"{Colors.YELLOW}[NavDreamer] failed to load precomputed raw json: {e}{Colors.RESET}")
            return False, "precomputed_raw_json_invalid"

        pi3_json = self._pick_raw_json_payload(payload, "pi3")
        moge2_json = self._pick_raw_json_payload(payload, "moge2")
        waypoints: List[List[float]] = []
        yaws: List[float] = []
        poses = self.pi3_decoder._extract_camera_poses(pi3_json)
        if poses is not None:
            waypoints, yaws, pose_scale_hint = self.pi3_decoder._camera_poses_to_waypoints(poses)
            if len(waypoints) >= 2:
                waypoints, yaws = self.pi3_decoder._align_waypoints_and_yaws(waypoints, yaws)
                if pi3_json.get("scale_hint") is None and pose_scale_hint is not None:
                    pi3_json["scale_hint"] = pose_scale_hint

        if len(waypoints) < 2:
            waypoints = self._normalize_waypoints(pi3_json.get("waypoints_norm", []))
            yaws = self._normalize_yaws(pi3_json.get("yaw_deg", []), len(waypoints))
        if len(waypoints) < 2:
            print(f"{Colors.YELLOW}[NavDreamer] invalid waypoints_norm in precomputed raw json{Colors.RESET}")
            return False, "precomputed_waypoints_missing"

        current = np.asarray(self.planner.get_drone_pose()["position"], dtype=float)
        base_scale = self._resolve_precomputed_scale(pi3_json, moge2_json)
        scale = float(np.clip(base_scale * max(0.01, self.precomputed_scale_multiplier), self.min_scale, self.max_scale))

        candidate = TrajectoryCandidate(
            waypoints_norm=waypoints,
            yaw_deg=yaws,
            max_velocity=self._safe_float(
                pi3_json.get("max_velocity"),
                default=float(getattr(self.pi3_decoder, "max_velocity", self.max_velocity_bounds[1])),
            ),
            max_acceleration=self._safe_float(
                pi3_json.get("max_acceleration"),
                default=float(getattr(self.pi3_decoder, "max_acceleration", self.max_acceleration_bounds[1])),
            ),
            reason=f"precomputed_raw_json:{raw_path.name}",
            source_video=str(payload.get("video_path", "")),
            scale_hint=scale,
            pi3_depth_npz_b64=self._safe_str(pi3_json.get("pi3_depth_npz_b64")),
        )
        world_waypoints = self._to_metric_waypoints_direct(
            candidate=candidate,
            current=current,
            scale=scale,
        )

        print(
            f"{Colors.CYAN}[NavDreamer] precomputed trajectory loaded: waypoints={len(waypoints)}, "
            f"base_scale={base_scale:.3f}, scale_multiplier={self.precomputed_scale_multiplier:.2f}, "
            f"final_scale={scale:.3f}, source={raw_path}{Colors.RESET}"
        )
        if user_command:
            print(f"{Colors.CYAN}[NavDreamer] current command: {user_command}{Colors.RESET}")
        print(
            f"{Colors.CYAN}[NavDreamer] precomputed execution mode: {self.precomputed_execution_mode}{Colors.RESET}"
        )
        if self.precomputed_execution_mode == "direct_move":
            return self._execute_waypoints_direct_move(
                world_waypoints,
                candidate,
                reach_tolerance_override=self.precomputed_reach_tolerance,
                move_velocity=self.precomputed_direct_move_velocity,
                move_timeout_sec=self.precomputed_direct_move_timeout_sec,
                poll_interval_sec=self.precomputed_direct_move_poll_interval_sec,
            )
        return self._execute_waypoints(
            world_waypoints,
            candidate,
            reach_tolerance_override=self.precomputed_reach_tolerance,
            planner_goal_tolerance_override=self.precomputed_goal_tolerance,
        )

    @staticmethod
    def _pick_raw_json_payload(data: Dict[str, Any], key: str) -> Dict[str, Any]:
        section = data.get(key, {})
        if isinstance(section, dict):
            for sub_key in ("json", "response"):
                sub_obj = section.get(sub_key)
                if isinstance(sub_obj, dict):
                    return sub_obj
            if section:
                return section
        direct = data.get(f"{key}_json")
        if isinstance(direct, dict):
            return direct
        return {}

    def _resolve_precomputed_scale(self, pi3_json: Dict[str, Any], moge2_json: Dict[str, Any]) -> float:
        scale: Optional[float] = None
        if self.precomputed_use_moge2_scale:
            scale = self._safe_float(moge2_json.get("scale"), default=None)
        if scale is None:
            scale = self._safe_float(pi3_json.get("scale"), default=None)
        if scale is None:
            # Fallback to Pi3 hint when explicit metric scale is unavailable.
            scale = self._safe_float(pi3_json.get("scale_hint"), default=None)
        if scale is None:
            scale = self.precomputed_fallback_scale
        return float(scale)

    def _to_metric_waypoints_direct(
        self,
        candidate: TrajectoryCandidate,
        current: np.ndarray,
        scale: float,
    ) -> List[np.ndarray]:
        local_points = np.array(candidate.waypoints_norm, dtype=float)
        if len(local_points) == 0:
            return [current.copy()]

        world_points = []
        for local in local_points:
            body_local = self._trajectory_local_to_body_ned(local * scale)
            world_points.append(self._body_local_to_world(current, body_local))
        world_points[0] = current.copy()
        return world_points

    def _dream_candidates_from_video(self, img_rgb: np.ndarray, user_command: str) -> List[TrajectoryCandidate]:
        """完整视频链路：采样视频、抽帧、pi3 解码，得到候选轨迹。"""
        if not self.video_sampler.enabled:
            return []
        if self.detector is None:
            return []

        try:
            image_b64 = self.detector.encode_image(img_rgb)
            video_prompt = self._compose_video_prompt(user_command, image_b64=image_b64)
            if self.log_video_prompt:
                print(f"{Colors.CYAN}[NavDreamer] video prompt >>>\n{video_prompt}\n<<<{Colors.RESET}")
            request_count = max(self.num_samples, int(math.ceil(self.num_samples * self.video_oversample_factor)))
            video_paths = self.video_sampler.generate_videos(image_b64, video_prompt, request_count)
            if not video_paths:
                return []
            video_paths = self._select_video_paths(video_paths, user_command)
            if not video_paths:
                return []

            print(f"{Colors.CYAN}[NavDreamer] video samples generated: {len(video_paths)}{Colors.RESET}")
            out: List[TrajectoryCandidate] = []
            for video_path in video_paths:
                frames = self.frame_sampler.sample_frames(video_path, self.video_sample_frames)
                if not frames:
                    continue
                decoded = self.pi3_decoder.decode(video_path=video_path, sampled_frames=frames, instruction=user_command, llm=self.llm)
                if decoded is None:
                    continue
                waypoints = self._normalize_waypoints(decoded.waypoints_norm)
                if len(waypoints) < 2:
                    continue
                yaws = self._normalize_yaws(decoded.yaw_deg, len(waypoints))
                scale_image = self._pick_scale_frame_rgb(frames)
                out.append(
                    TrajectoryCandidate(
                        waypoints_norm=waypoints,
                        yaw_deg=yaws,
                        max_velocity=float(decoded.max_velocity),
                        max_acceleration=float(decoded.max_acceleration),
                        reason=str(decoded.reason),
                        source_video=video_path,
                        sampled_frame_count=len(frames),
                        scale_hint=decoded.scale_hint,
                        scale_image_rgb=scale_image,
                        pi3_depth_npz_b64=decoded.pi3_depth_npz_b64,
                    )
                )
            return out
        except Exception as e:
            print(f"{Colors.YELLOW}[NavDreamer] video pipeline failed: {e}{Colors.RESET}")
            return []

    def _compose_video_prompt(self, user_command: str, image_b64: str = "") -> str:
        """Build a constrained prompt so video generation stays close to FPV + smooth constant-speed motion."""
        instruction = (user_command or "").strip()
        template = self.video_prompt_template
        if not template:
            template = (
                "Generate a realistic future navigation video conditioned on the given starting image.\n\n"
                "Primary instruction:\n"
                "{instruction}\n\n"
                "Viewpoint constraints:\n"
                "- The video must remain strictly egocentric from a forward-facing camera mounted on a flying drone.\n"
                "- Do not show the drone itself at any time: no propellers, no landing gear, no drone body, no shadow, no reflection, and no external or third-person view.\n"
                "- Maintain a stable onboard drone camera perspective throughout the video.\n\n"
                "Flight motion constraints:\n"
                "- Execute the navigation as an ordered navigation task and follow the instruction exactly.\n"
                "- Use smooth and physically plausible drone flight dynamics.\n"
                "- Maintain stable forward motion with controlled velocity and minimal rotation.\n"
                "- Avoid sudden acceleration, abrupt turns, or unrealistic movements.\n"
                "- Gradually approach the target while maintaining a steady flight trajectory.\n"
                "- Stop at a safe and precise distance directly in front of the intended target.\n\n"
                "Scene consistency constraints:\n"
                "- Keep the video scene consistent from start to finish.\n"
                "- Preserve the layout, object identities, and geometry of the input scene.\n"
                "- Do not hallucinate new objects.\n"
                "- Do not swap object identities.\n"
                "- Do not change the state of doors, elevators, or movable structures unless explicitly instructed.\n"
                "- No impossible camera jumps, no sudden zooms, no abrupt tilts, and no environment collapse.\n\n"
                "Target disambiguation:\n"
                "- If multiple similar objects exist, follow the spatial description in the instruction exactly.\n"
                "- Never switch to a different target, doorway, elevator, or destination."
            )

        if "{instruction}" in template:
            prompt = template.format(instruction=instruction)
        else:
            prompt = f"{template}\nTask: {instruction}"
        if self.video_negative_prompt:
            prompt = f"{prompt}\nNegative constraints: {self.video_negative_prompt}"
        prompt = prompt.strip()
        if self.video_prompt_mode == "legacy":
            return prompt
        refined = self._refine_video_prompt_with_gpt(image_b64=image_b64, instruction=instruction, base_prompt=prompt)
        return refined if refined else prompt

    @staticmethod
    def _sanitize_prompt_text(text: Any) -> str:
        if not isinstance(text, str):
            return ""
        cleaned = text.strip()
        fence_match = re.search(r"```(?:text)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        cleaned = cleaned.strip().strip("\"'`")
        return cleaned

    def _refine_video_prompt_with_gpt(self, image_b64: str, instruction: str, base_prompt: str) -> str:
        if not self.video_prompt_refiner_enabled:
            return ""
        if not image_b64 or not instruction:
            return ""
        if not self.video_prompt_refiner_api_key:
            print(f"{Colors.YELLOW}[NavDreamer] prompt refiner skipped: missing OPENAI api key{Colors.RESET}")
            return ""
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=self.video_prompt_refiner_api_key,
                base_url=self.video_prompt_refiner_base_url,
                timeout=self.video_prompt_refiner_timeout_sec,
            )
            user_text = (
                "Rewrite the draft into one improved prompt for image-to-video generation.\n\n"
                "Instruction:\n"
                f"{instruction}\n\n"
                "Draft prompt (all constraints below are mandatory and must be preserved):\n"
                f"{base_prompt}\n\n"
                "Requirements:\n"
                "- Keep strict first-person onboard drone viewpoint and smooth realistic flight dynamics.\n"
                "- Keep scene geometry and object identities consistent with the input image.\n"
                "- Use concise but rich wording that improves video quality.\n"
                "- Output plain prompt text only (no markdown, no explanation, no JSON)."
            )
            completion = client.chat.completions.create(
                model=self.video_prompt_refiner_model,
                messages=[
                    {"role": "system", "content": self.video_prompt_refiner_system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                            {"type": "text", "text": user_text},
                        ],
                    },
                ],
                max_tokens=self.video_prompt_refiner_max_tokens,
                temperature=self.video_prompt_refiner_temperature,
            )
            raw = ""
            if completion.choices and completion.choices[0].message:
                raw = completion.choices[0].message.content or ""
            refined = self._sanitize_prompt_text(raw)
            if self.video_prompt_refiner_log_response and raw:
                print(f"{Colors.CYAN}[NavDreamer] prompt refiner raw >>>\n{raw}\n<<<{Colors.RESET}")
            if len(refined) < 24:
                print(f"{Colors.YELLOW}[NavDreamer] prompt refiner returned too short text, fallback{Colors.RESET}")
                return ""
            return refined
        except Exception as e:
            print(f"{Colors.YELLOW}[NavDreamer] prompt refiner failed: {e}{Colors.RESET}")
            return ""

    def _select_video_paths(self, video_paths: List[str], user_command: str) -> List[str]:
        """Rank generated videos by temporal quality and keep the best subset for downstream decoding."""
        if not video_paths:
            return []

        keep_n = max(self.num_samples, self.video_judge_select_top_k)
        selected: List[str] = []
        if not self.video_quality_filter_enabled:
            selected = video_paths[:keep_n]
        else:
            scored: List[Tuple[str, float, str]] = []
            for path in video_paths:
                score, reason = self._score_video_quality(path)
                scored.append((path, score, reason))

            scored.sort(key=lambda x: x[1], reverse=True)
            preview = ", ".join(
                f"{os.path.basename(path)}:{score:.2f}({reason})"
                for path, score, reason in scored[: min(4, len(scored))]
            )
            if preview:
                print(f"{Colors.CYAN}[NavDreamer] video quality rank: {preview}{Colors.RESET}")

            selected = [path for path, score, _ in scored if score >= self.video_quality_min_score]
            if len(selected) < keep_n:
                selected = [path for path, _, _ in scored[:keep_n]]
            else:
                selected = selected[:keep_n]

        if self.video_judge_enabled:
            judged = self._rank_videos_with_vlm(selected, user_command)
            if judged:
                return judged

        return selected[: self.num_samples]

    def _build_video_judge_prompt(self, candidate_ids: List[str], instruction: str) -> str:
        template = self.video_judge_prompt_template
        if not template:
            template = (
                "You are a video quality ranking arbitrator and task verification expert.\n"
                "You will review candidate navigation videos {candidate_list}. All videos share the following properties:\n"
                "- They start from the same initial scene and are evaluated against the same instruction.\n"
                "- They are captured from the egocentric first-person viewpoint of a quadruped robot dog.\n"
                "- The onboard camera is mounted at a low height, approximately 0.5 meters above the ground.\n\n"
                "When evaluating the videos, treat this low-height robot-dog viewpoint as the normal observation setting.\n"
                "Do not penalize reasonable ground-near perspective, mild body-induced motion, or gait-consistent camera movement unless they clearly cause task failure, unsafe behavior, severe blur, or loss of scene fidelity.\n\n"
                "Current instruction:\n"
                "{instruction}\n\n"
                "Follow this exact evaluation policy:\n"
                "1. Task Verification (binary filter)\n"
                "    - Determine whether each candidate is Pass or Fail.\n"
                "    - Fail conditions include any visible part of the robot body appearing in the frame, or any logically inconsistent scene transition, spatial discontinuity, or environmental mismatch that breaks the continuity of the navigation scene.\n"
                "    - A Pass candidate must not violate the red lines above. Multi-stage instructions must show the intent of every main stage.\n\n"
                "2. Relative Ranking\n"
                "    - Score every candidate on task_performance, action_safety, and scene_consistency on a 0.0 to 5.0 scale.\n"
                "    - Prioritize task_performance above the other two dimensions.\n\n"
                "3. Output\n"
                "    - Return JSON only, with no markdown fences and no additional commentary.\n"
                "    - Use this schema exactly:\n"
                "        {\n"
                "        \"scores\": [\n"
                "            {\n"
                "            \"candidate_id\": \"candidate_001\",\n"
                "            \"status\": \"pass\",\n"
                "            \"task_performance\": 4.5,\n"
                "            \"action_safety\": 4.2,\n"
                "            \"scene_consistency\": 4.1,\n"
                "            \"reason\": \"short explanation\"\n"
                "            }\n"
                "        ],\n"
                "        \"best_candidate_id\": \"candidate_001\"\n"
                "        }\n\n"
                "Keep reasoning concise and grounded in the visible evidence from the videos."
            )
        return template.replace("{candidate_list}", str(candidate_ids)).replace("{instruction}", instruction)

    def _resolve_video_judge_url(self, video_path: str) -> str:
        """Resolve public URL for a generated video so judge model can consume `video_url` directly."""
        if not isinstance(video_path, str) or not video_path:
            return ""
        if video_path.startswith("http://") or video_path.startswith("https://"):
            return video_path

        source_url = ""
        if self.video_sampler is not None and hasattr(self.video_sampler, "get_source_url"):
            try:
                source_url = str(self.video_sampler.get_source_url(video_path) or "").strip()
            except Exception:
                source_url = ""
        if source_url.startswith("http://") or source_url.startswith("https://"):
            return source_url

        if self.video_judge_url_template:
            filename = os.path.basename(video_path)
            abs_path = os.path.abspath(video_path).replace("\\", "/")
            try:
                templated = self.video_judge_url_template.format(
                    filename=filename,
                    path=abs_path,
                    basename=filename,
                )
                if isinstance(templated, str) and templated:
                    return templated
            except Exception:
                pass

        if self.video_judge_allow_file_url:
            abs_url_path = os.path.abspath(video_path).replace("\\", "/")
            return f"file:///{abs_url_path}"
        return ""

    def _rank_videos_with_vlm(self, video_paths: List[str], instruction: str) -> List[str]:
        """Use VLM to do binary filtering (Pass/Fail) and weighted ranking on candidate videos."""
        if not video_paths:
            return []

        if self.video_judge_transport in ("dashscope_local_file", "dashscope_file", "local_file", "file_uri"):
            ranked = self._rank_videos_with_dashscope_local_file(video_paths, instruction)
            if ranked:
                return ranked
            # Fallback to video_url pipeline when local-file mode is unavailable.
            print(f"{Colors.YELLOW}[NavDreamer] local-file judge unavailable, fallback to video_url mode{Colors.RESET}")

        if self.llm is None:
            return video_paths[: self.video_judge_select_top_k]

        id_to_path: Dict[str, str] = {}
        candidate_ids: List[str] = []
        video_inputs: List[Dict[str, Any]] = []
        evidence_lines: List[str] = []

        for idx, path in enumerate(video_paths, start=1):
            cid = f"candidate_{idx:03d}"
            candidate_ids.append(cid)
            id_to_path[cid] = path
            url = self._resolve_video_judge_url(path)
            evidence_lines.append(f"- {cid}: source={os.path.basename(path)}, video_url={url or 'N/A'}")
            if not url:
                continue
            video_inputs.append({"candidate_id": cid, "url": url, "fps": self.video_judge_fps})

        if not video_inputs:
            print(f"{Colors.YELLOW}[NavDreamer] video judge skipped: no usable video_url found{Colors.RESET}")
            return video_paths[: self.video_judge_select_top_k]

        prompt = self._build_video_judge_prompt(candidate_ids, instruction)
        prompt = f"{prompt}\n\nCandidate mapping:\n" + "\n".join(evidence_lines)
        if self.video_judge_log_prompt:
            print(f"{Colors.CYAN}[NavDreamer] video judge prompt >>>\n{prompt}\n<<<{Colors.RESET}")

        try:
            ask_kwargs: Dict[str, Any] = {
                "max_tokens": self.video_judge_max_tokens,
                "temperature": self.video_judge_temperature,
            }
            if self.video_judge_model_override:
                ask_kwargs["model"] = self.video_judge_model_override
            response = self.llm.ask_with_videos(
                prompt,
                video_inputs,
                stream=False,
                **ask_kwargs,
            )
            obj = self._extract_json_object(response)
            if obj is None:
                print(f"{Colors.YELLOW}[NavDreamer] video judge parse failed, fallback to prefilter{Colors.RESET}")
                return video_paths[: self.video_judge_select_top_k]

            raw_scores = obj.get("scores", [])
            if not isinstance(raw_scores, list):
                raw_scores = []

            score_map: Dict[str, Dict[str, Any]] = {}
            for item in raw_scores:
                if not isinstance(item, dict):
                    continue
                cid = str(item.get("candidate_id", "")).strip()
                if cid not in id_to_path:
                    continue
                status = str(item.get("status", "fail")).strip().lower()
                is_pass = status.startswith("pass")
                tp = float(item.get("task_performance", 0.0))
                action_safety = float(item.get("action_safety", 0.0))
                scene_consistency = float(item.get("scene_consistency", 0.0))
                w_sum = self.video_judge_w_tp + self.video_judge_w_as + self.video_judge_w_sc
                weighted = (
                    self.video_judge_w_tp * tp
                    + self.video_judge_w_as * action_safety
                    + self.video_judge_w_sc * scene_consistency
                ) / max(w_sum, 1e-6)
                score_map[cid] = {"pass": is_pass, "weighted": weighted}

            for cid in candidate_ids:
                if cid not in score_map:
                    score_map[cid] = {"pass": False, "weighted": -1.0}

            best_candidate_id = str(obj.get("best_candidate_id", "")).strip()
            if best_candidate_id in score_map:
                score_map[best_candidate_id]["weighted"] = float(score_map[best_candidate_id]["weighted"]) + 1e-3

            ranked = sorted(
                candidate_ids,
                key=lambda cid: (1 if score_map[cid]["pass"] else 0, float(score_map[cid]["weighted"])),
                reverse=True,
            )

            if self.video_judge_require_pass:
                passed = [cid for cid in ranked if score_map[cid]["pass"]]
                choose_from = passed if passed else ranked
            else:
                choose_from = ranked

            chosen_ids = choose_from[: self.video_judge_select_top_k]
            preview = ", ".join(
                f"{cid}:{score_map[cid]['weighted']:.2f}({'pass' if score_map[cid]['pass'] else 'fail'})"
                for cid in ranked[: min(4, len(ranked))]
            )
            print(f"{Colors.CYAN}[NavDreamer] video judge rank: {preview}{Colors.RESET}")
            return [id_to_path[cid] for cid in chosen_ids if cid in id_to_path]
        except Exception as e:
            print(f"{Colors.YELLOW}[NavDreamer] video judge failed, fallback to prefilter: {e}{Colors.RESET}")
            return video_paths[: self.video_judge_select_top_k]

    @staticmethod
    def _as_file_uri(video_path: str) -> str:
        if not isinstance(video_path, str) or not video_path:
            return ""
        if video_path.startswith("file://"):
            return video_path
        try:
            abs_path = str(Path(os.path.abspath(video_path))).replace("\\", "/")
            # On Windows, DashScope SDK's local-file resolver expects `file://E:/...`
            # so it can parse drive letter from netloc and auto-upload local media.
            return f"file://{abs_path}"
        except Exception:
            return ""

    @staticmethod
    def _extract_dashscope_text(response: Any) -> str:
        def read_field(obj: Any, key: str, default: Any = None) -> Any:
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        output = read_field(response, "output", None)
        choices = read_field(output, "choices", None)
        if isinstance(choices, list) and choices:
            message = read_field(choices[0], "message", None)
            content = read_field(message, "content", None)
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                texts: List[str] = []
                for item in content:
                    text = read_field(item, "text", None)
                    if isinstance(text, str) and text.strip():
                        texts.append(text.strip())
                if texts:
                    return "\n".join(texts)

        # SDK fallback fields.
        msg = read_field(response, "message", None)
        if isinstance(msg, str) and msg.strip():
            return msg.strip()
        text = read_field(response, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()
        return ""

    def _ask_dashscope_local_file_judge(self, prompt: str, local_video_uris: List[str]) -> str:
        try:
            import dashscope
            from dashscope import MultiModalConversation
        except Exception as e:
            raise RuntimeError("dashscope SDK is not installed; run: pip install dashscope") from e

        if not self.video_judge_dashscope_api_key:
            raise RuntimeError("missing DashScope API key (set navdreamer.video_judge.dashscope_api_key or DASHSCOPE_API_KEY)")

        dashscope.api_key = self.video_judge_dashscope_api_key
        content: List[Dict[str, str]] = [{"video": uri} for uri in local_video_uris]
        content.append({"text": prompt})

        call_kwargs: Dict[str, Any] = {
            "model": self.video_judge_model_override or "qwen3.6-plus",
            "messages": [{"role": "user", "content": content}],
            "temperature": self.video_judge_temperature,
            "max_tokens": self.video_judge_max_tokens,
        }
        response = MultiModalConversation.call(**call_kwargs)

        status_code = getattr(response, "status_code", None)
        if status_code is not None:
            try:
                status_code = int(status_code)
            except Exception:
                status_code = None
        if status_code is not None and status_code >= 400:
            err = getattr(response, "message", "") or getattr(response, "code", "") or "unknown error"
            raise RuntimeError(f"DashScope local-file judge failed ({status_code}): {err}")

        text = self._extract_dashscope_text(response)
        if not text:
            raise RuntimeError("DashScope local-file judge returned empty text")
        return text

    def _rank_videos_with_dashscope_local_file(self, video_paths: List[str], instruction: str) -> List[str]:
        if not video_paths:
            return []

        id_to_path: Dict[str, str] = {}
        candidate_ids: List[str] = []
        file_uris: List[str] = []
        evidence_lines: List[str] = []

        for idx, path in enumerate(video_paths, start=1):
            cid = f"candidate_{idx:03d}"
            candidate_ids.append(cid)
            id_to_path[cid] = path
            exists = os.path.exists(path)
            uri = self._as_file_uri(path) if exists else ""
            evidence_lines.append(
                f"- {cid}: source={os.path.basename(path)}, local_path={os.path.abspath(path)}, file_uri={uri or 'N/A'}"
            )
            if uri:
                file_uris.append(uri)

        if not file_uris:
            print(f"{Colors.YELLOW}[NavDreamer] local-file judge skipped: no usable local video files{Colors.RESET}")
            return []

        prompt = self._build_video_judge_prompt(candidate_ids, instruction)
        prompt = f"{prompt}\n\nCandidate mapping:\n" + "\n".join(evidence_lines)
        if self.video_judge_log_prompt:
            print(f"{Colors.CYAN}[NavDreamer] local-file judge prompt >>>\n{prompt}\n<<<{Colors.RESET}")

        try:
            response = self._ask_dashscope_local_file_judge(prompt, file_uris)
            obj = self._extract_json_object(response)
            if obj is None:
                print(f"{Colors.YELLOW}[NavDreamer] local-file judge parse failed{Colors.RESET}")
                return []

            raw_scores = obj.get("scores", [])
            if not isinstance(raw_scores, list):
                raw_scores = []

            score_map: Dict[str, Dict[str, Any]] = {}
            for item in raw_scores:
                if not isinstance(item, dict):
                    continue
                cid = str(item.get("candidate_id", "")).strip()
                if cid not in id_to_path:
                    continue
                status = str(item.get("status", "fail")).strip().lower()
                is_pass = status.startswith("pass")
                tp = float(item.get("task_performance", 0.0))
                action_safety = float(item.get("action_safety", 0.0))
                scene_consistency = float(item.get("scene_consistency", 0.0))
                w_sum = self.video_judge_w_tp + self.video_judge_w_as + self.video_judge_w_sc
                weighted = (
                    self.video_judge_w_tp * tp
                    + self.video_judge_w_as * action_safety
                    + self.video_judge_w_sc * scene_consistency
                ) / max(w_sum, 1e-6)
                score_map[cid] = {"pass": is_pass, "weighted": weighted}

            # Mark missing candidates as fail.
            for cid in candidate_ids:
                if cid not in score_map:
                    score_map[cid] = {"pass": False, "weighted": -1.0}

            best_candidate_id = str(obj.get("best_candidate_id", "")).strip()
            if best_candidate_id in score_map:
                score_map[best_candidate_id]["weighted"] = float(score_map[best_candidate_id]["weighted"]) + 1e-3

            ranked = sorted(
                candidate_ids,
                key=lambda cid: (1 if score_map[cid]["pass"] else 0, float(score_map[cid]["weighted"])),
                reverse=True,
            )
            if self.video_judge_require_pass:
                passed = [cid for cid in ranked if score_map[cid]["pass"]]
                choose_from = passed if passed else ranked
            else:
                choose_from = ranked

            chosen_ids = choose_from[: self.video_judge_select_top_k]
            preview = ", ".join(
                f"{cid}:{score_map[cid]['weighted']:.2f}({'pass' if score_map[cid]['pass'] else 'fail'})"
                for cid in ranked[: min(4, len(ranked))]
            )
            print(f"{Colors.CYAN}[NavDreamer] local-file judge rank: {preview}{Colors.RESET}")
            return [id_to_path[cid] for cid in chosen_ids if cid in id_to_path]
        except Exception as e:
            print(f"{Colors.YELLOW}[NavDreamer] local-file judge failed: {e}{Colors.RESET}")
            return []

    def _score_video_quality(self, video_path: str) -> Tuple[float, str]:
        """Compute a lightweight temporal score: enough motion, stable speed, low abrupt jumps."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return -1.0, "open_failed"

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames_gray: List[np.ndarray] = []
        while len(frames_gray) < self.video_quality_max_eval_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            frames_gray.append(gray)
        cap.release()

        if total_frames <= 0:
            total_frames = len(frames_gray)
        if total_frames < self.video_quality_min_frames or len(frames_gray) < 2:
            return -1.0, "too_short"

        diffs = []
        for i in range(1, len(frames_gray)):
            diff = cv2.absdiff(frames_gray[i], frames_gray[i - 1])
            diffs.append(float(np.mean(diff)))
        if not diffs:
            return -1.0, "no_motion_data"

        motion_mean = float(np.mean(diffs))
        motion_std = float(np.std(diffs))
        motion_cv = motion_std / max(motion_mean, 1e-6)
        jump_ratio = float(np.max(diffs)) / max(motion_mean, 1e-6)

        motion_score = float(np.clip((motion_mean - self.video_quality_min_motion_mean) / 6.0, 0.0, 1.0))
        smooth_score = 1.0 - float(np.clip(motion_cv / max(self.video_quality_max_motion_cv, 1e-6), 0.0, 1.0))
        jump_score = 1.0 - float(np.clip(jump_ratio / max(self.video_quality_max_jump_ratio, 1e-6), 0.0, 1.0))
        score = 0.5 * motion_score + 0.35 * smooth_score + 0.15 * jump_score

        if motion_mean < self.video_quality_min_motion_mean * 0.5:
            return score, "motion_too_small"
        if motion_cv > self.video_quality_max_motion_cv * 1.3:
            return score, "speed_unstable"
        if jump_ratio > self.video_quality_max_jump_ratio * 1.2:
            return score, "jump_detected"
        return score, "ok"

    def _dream_candidates_with_vlm(
        self,
        img_rgb: np.ndarray,
        user_command: str,
        sample_count: Optional[int] = None,
    ) -> List[TrajectoryCandidate]:
        """单图回退链路：直接让 VLM 输出归一化轨迹候选。"""
        if self.llm is None or self.detector is None:
            return []

        k = int(sample_count if sample_count is not None else self.num_samples)
        if k <= 0:
            return []

        try:
            image_b64 = self.detector.encode_image(img_rgb)
            prompt = f"""
You are a drone trajectory dreamer.
Given one first-person drone image and a command, generate {k} candidate local trajectories.

Command: "{user_command}"

Coordinate convention (local NED):
- +x: forward
- +y: right
- +z: down

Return STRICT JSON:
{{
  "candidates": [
    {{
      "waypoints_norm": [[x,y,z], ...],
      "yaw_deg": [yaw0, yaw1, ...],
      "max_velocity": 2.0,
      "max_acceleration": 2.0,
      "reason": "short explanation"
    }}
  ]
}}

Requirements:
- Output exactly {k} candidates.
- Each trajectory has {self.num_waypoints} waypoints.
- First waypoint must be [0,0,0].
- Last waypoint should be close to [1,0,0].
- Keep motion smooth and physically plausible.
- Return JSON only.
""".strip()

            response = self.llm.ask_with_image(prompt, image_b64, stream=False)
            obj = self._extract_json_object(response)
            if obj is None:
                return []

            out: List[TrajectoryCandidate] = []
            for item in obj.get("candidates", []):
                waypoints = self._normalize_waypoints(item.get("waypoints_norm", []))
                if len(waypoints) < 2:
                    continue
                yaws = self._normalize_yaws(item.get("yaw_deg", []), len(waypoints))
                out.append(
                    TrajectoryCandidate(
                        waypoints_norm=waypoints,
                        yaw_deg=yaws,
                        max_velocity=float(item.get("max_velocity", 2.0)),
                        max_acceleration=float(item.get("max_acceleration", 2.0)),
                        reason=str(item.get("reason", "vlm_single_image")),
                    )
                )
            return out
        except Exception as e:
            print(f"{Colors.YELLOW}[NavDreamer] VLM dreaming failed: {e}{Colors.RESET}")
            return []

    def _build_heuristic_candidates(self) -> List[TrajectoryCandidate]:
        """最终回退链路：生成一组固定形状的启发式轨迹。"""
        curves = [0.0, 0.25, -0.25, 0.0]
        z_bends = [0.0, 0.0, 0.0, -0.2]
        result: List[TrajectoryCandidate] = []
        n = max(4, self.num_waypoints)
        t_samples = np.linspace(0.0, 1.0, n)

        for curve, z_bend in zip(curves, z_bends):
            waypoints = []
            yaws = []
            for t in t_samples:
                x = float(t)
                y = float(curve * math.sin(math.pi * t))
                z = float(z_bend * math.sin(math.pi * t))
                waypoints.append([x, y, z])
                yaws.append(float(math.degrees(math.atan2(y, max(1e-3, x)))))
            result.append(
                TrajectoryCandidate(
                    waypoints_norm=waypoints,
                    yaw_deg=yaws,
                    max_velocity=2.0 + 0.6 * (1.0 - abs(curve)),
                    max_acceleration=2.0,
                    reason="heuristic_fallback",
                )
            )
        return result

    def _select_best_candidate(
        self,
        img_rgb: np.ndarray,
        candidates: List[TrajectoryCandidate],
        current: np.ndarray,
        desired_final: np.ndarray,
        user_command: str,
    ) -> Optional[Tuple[TrajectoryCandidate, List[np.ndarray], CandidateScore]]:
        """将候选转到米制空间打分，并选出最优轨迹。"""
        self.planner.update_obstacles()
        metric_candidates: List[Tuple[TrajectoryCandidate, List[np.ndarray], CandidateScore]] = []

        for candidate in candidates:
            # Prefer frame from the generated trajectory video for MoGe2 scale recovery.
            align_image = (
                candidate.scale_image_rgb
                if self.moge2_use_video_frame and candidate.scale_image_rgb is not None
                else img_rgb
            )
            world_waypoints = self._to_metric_waypoints(
                candidate,
                current,
                desired_final,
                image_rgb=align_image,
                user_command=user_command,
                pi3_depth_npz_b64=candidate.pi3_depth_npz_b64,
            )
            score = self._heuristic_score(world_waypoints, desired_final)
            metric_candidates.append((candidate, world_waypoints, score))

        if self.use_vlm_judge:
            self._merge_vlm_scores(img_rgb, metric_candidates, user_command)

        passing = [x for x in metric_candidates if x[2].status == "Pass"]
        pool = passing if passing else metric_candidates
        if not pool:
            return None
        pool.sort(key=lambda x: x[2].total, reverse=True)
        return pool[0]

    def _merge_vlm_scores(
        self,
        img_rgb: np.ndarray,
        metric_candidates: List[Tuple[TrajectoryCandidate, List[np.ndarray], CandidateScore]],
        user_command: str,
    ):
        """使用 VLM 对候选轨迹做 TP/AS/SC 复评并融合到总分。"""
        if self.llm is None or self.detector is None:
            return
        try:
            image_b64 = self.detector.encode_image(img_rgb)
            lines = []
            for idx, (candidate, waypoints, score) in enumerate(metric_candidates, start=1):
                preview = []
                for p in waypoints[: min(4, len(waypoints))]:
                    preview.append([round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)])
                source = os.path.basename(candidate.source_video) if candidate.source_video else "non_video"
                lines.append(
                    f"candidate_{idx}: source={source}, preview_waypoints={preview}, "
                    f"heuristic_status={score.status}, heuristic_total={score.total:.2f}"
                )

            prompt = f"""
You are a drone video quality ranking arbitrator and task verification expert.
Instruction: "{user_command}"

Rank candidate trajectories with 0~5 scores:
- TP (task performance, weight 1.4)
- AS (action safety, weight 0.8)
- SC (scene consistency, weight 0.8)
Total = (TP*1.4 + AS*0.8 + SC*0.8) / 3

Candidates:
{chr(10).join(lines)}

Return STRICT JSON:
{{
  "results": [
    {{"index": 1, "status": "Pass|Fail", "tp": 0.0, "as": 0.0, "sc": 0.0, "reason": "short"}}
  ]
}}
""".strip()

            response = self.llm.ask_with_image(prompt, image_b64, stream=False)
            obj = self._extract_json_object(response)
            if obj is None:
                return

            for item in obj.get("results", []):
                idx = int(item.get("index", 0)) - 1
                if idx < 0 or idx >= len(metric_candidates):
                    continue
                status = str(item.get("status", "Pass")).strip().title()
                tp = float(item.get("tp", 3.0))
                action_safety = float(item.get("as", 3.0))
                scene_consistency = float(item.get("sc", 3.0))
                total = (1.4 * tp + 0.8 * action_safety + 0.8 * scene_consistency) / 3.0
                _, _, old_score = metric_candidates[idx]
                old_score.total = 0.6 * old_score.total + 0.4 * total
                old_score.tp = 0.6 * old_score.tp + 0.4 * tp
                old_score.action_safety = 0.6 * old_score.action_safety + 0.4 * action_safety
                old_score.scene_consistency = 0.6 * old_score.scene_consistency + 0.4 * scene_consistency
                old_score.reason = str(item.get("reason", old_score.reason))
                if status in ("Pass", "Fail"):
                    old_score.status = status
        except Exception as e:
            print(f"{Colors.YELLOW}[NavDreamer] VLM judge failed, use heuristic only: {e}{Colors.RESET}")

    def _to_metric_waypoints(
        self,
        candidate: TrajectoryCandidate,
        current: np.ndarray,
        desired_final: np.ndarray,
        image_rgb: Optional[np.ndarray] = None,
        user_command: str = "",
        pi3_depth_npz_b64: Optional[str] = None,
    ) -> List[np.ndarray]:
        """将归一化航点映射到世界坐标系，并做终点对齐。"""
        local_points = np.array(candidate.waypoints_norm, dtype=float)
        if len(local_points) == 0:
            return [current.copy(), desired_final.copy()]

        scale = self.moge2_aligner.estimate_scale(
            waypoints_norm=local_points,
            current=current,
            desired_final=desired_final,
            scale_hint=candidate.scale_hint,
            image_rgb=image_rgb,
            instruction=user_command,
            pi3_depth_npz_b64=pi3_depth_npz_b64,
        )

        world_points = []
        for local in local_points:
            body_local = self._trajectory_local_to_body_ned(local * scale)
            p = self._body_local_to_world(current, body_local)
            world_points.append(p)

        if len(world_points) == 1:
            world_points.append(desired_final.copy())
            return world_points

        delta = desired_final - world_points[-1]
        denom = max(1, len(world_points) - 1)
        for i in range(len(world_points)):
            world_points[i] = world_points[i] + delta * (i / denom)
        world_points[0] = current.copy()
        return world_points

    @staticmethod
    def _pick_scale_frame_rgb(frames: List[np.ndarray]) -> Optional[np.ndarray]:
        if not frames:
            return None
        # Use the last sampled frame so scale estimation is closer to the landing segment.
        chosen = frames[-1]
        try:
            return cv2.cvtColor(chosen, cv2.COLOR_BGR2RGB)
        except Exception:
            return None

    def _heuristic_score(self, world_waypoints: List[np.ndarray], desired_final: np.ndarray) -> CandidateScore:
        """基于碰撞风险、终点误差、绕路程度计算候选轨迹得分。"""
        has_collision = False
        path_length = 0.0
        for i in range(len(world_waypoints) - 1):
            start = world_waypoints[i]
            end = world_waypoints[i + 1]
            path_length += float(np.linalg.norm(end - start))
            if self.planner.check_segment_collision(start, end):
                has_collision = True

        endpoint_error = float(np.linalg.norm(world_waypoints[-1] - desired_final))
        straight_distance = float(np.linalg.norm(desired_final - world_waypoints[0])) + 1e-6
        detour_ratio = path_length / straight_distance

        tp = float(np.clip(5.0 - endpoint_error, 0.0, 5.0))
        action_safety = 0.5 if has_collision else float(np.clip(5.0 - max(0.0, detour_ratio - 1.6) * 2.0, 1.0, 5.0))
        scene_consistency = float(np.clip(5.0 - max(0.0, detour_ratio - 1.2) * 1.5, 1.0, 5.0))
        total = (1.4 * tp + 0.8 * action_safety + 0.8 * scene_consistency) / 3.0

        reach_threshold = max(self.waypoint_reach_tolerance * 1.5, self.planner.goal_tolerance * 2.0)
        status = "Pass"
        reason = "ok"
        if has_collision:
            status = "Fail"
            reason = "collision_risk"
        elif endpoint_error > reach_threshold:
            status = "Fail"
            reason = "endpoint_too_far"

        return CandidateScore(
            status=status,
            tp=tp,
            action_safety=action_safety,
            scene_consistency=scene_consistency,
            total=total,
            reason=reason,
        )

    def _execute_waypoints(
        self,
        world_waypoints: List[np.ndarray],
        candidate: TrajectoryCandidate,
        reach_tolerance_override: Optional[float] = None,
        planner_goal_tolerance_override: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """按序执行 waypoint，并把高层动态约束下发给低层规划器。"""
        max_v = float(np.clip(candidate.max_velocity, self.max_velocity_bounds[0], self.max_velocity_bounds[1]))
        max_a = float(
            np.clip(candidate.max_acceleration, self.max_acceleration_bounds[0], self.max_acceleration_bounds[1])
        )
        self.planner.set_dynamic_limits(max_velocity=max_v, max_acceleration=max_a)
        reach_tol = float(
            self.waypoint_reach_tolerance
            if reach_tolerance_override is None
            else max(0.01, reach_tolerance_override)
        )
        original_goal_tolerance: Optional[float] = None
        if planner_goal_tolerance_override is not None and hasattr(self.planner, "goal_tolerance"):
            try:
                original_goal_tolerance = float(self.planner.goal_tolerance)
                self.planner.goal_tolerance = float(max(0.05, planner_goal_tolerance_override))
            except Exception:
                original_goal_tolerance = None

        try:
            total = max(0, len(world_waypoints) - 1)
            for idx in range(1, len(world_waypoints)):
                waypoint = world_waypoints[idx]
                current = np.asarray(self.planner.get_drone_pose()["position"], dtype=float)
                dist = float(np.linalg.norm(waypoint - current))
                print(
                    f"{Colors.CYAN}[NavDreamer] waypoint {idx}/{total}: "
                    f"dist={dist:.2f}m, reach_tol={reach_tol:.2f}m{Colors.RESET}"
                )
                if dist < reach_tol:
                    continue

                self.planner.take_control()
                self.planner.plan_to_position(waypoint)
                nav_ok, nav_reason = self.planner.wait_for_completion(timeout=self.waypoint_timeout_sec)
                if not nav_ok:
                    self.planner.stop_planning()
                    return False, f"waypoint_{idx}_failed:{nav_reason}"
            return True, "success"
        finally:
            if original_goal_tolerance is not None:
                self.planner.goal_tolerance = original_goal_tolerance

    def _execute_waypoints_direct_move(
        self,
        world_waypoints: List[np.ndarray],
        candidate: TrajectoryCandidate,
        reach_tolerance_override: Optional[float] = None,
        move_velocity: Optional[float] = None,
        move_timeout_sec: Optional[float] = None,
        poll_interval_sec: float = 0.2,
    ) -> Tuple[bool, str]:
        max_v = float(np.clip(candidate.max_velocity, self.max_velocity_bounds[0], self.max_velocity_bounds[1]))
        max_a = float(
            np.clip(candidate.max_acceleration, self.max_acceleration_bounds[0], self.max_acceleration_bounds[1])
        )
        self.planner.set_dynamic_limits(max_velocity=max_v, max_acceleration=max_a)
        reach_tol = float(
            self.waypoint_reach_tolerance
            if reach_tolerance_override is None
            else max(0.01, reach_tolerance_override)
        )
        velocity = float(max(0.1, move_velocity if move_velocity is not None else max_v))
        velocity = min(velocity, max_v)
        timeout_sec = float(max(2.0, move_timeout_sec if move_timeout_sec is not None else self.waypoint_timeout_sec))
        poll_sec = float(max(0.05, poll_interval_sec))

        client = self.planner.client
        drone_name = str(getattr(self.planner, "drone_name", "Drone1"))
        if bool(getattr(self.planner, "is_running", False)):
            try:
                self.planner.stop_planning()
            except Exception:
                pass

        total = max(0, len(world_waypoints) - 1)
        self.planner.take_control()
        for idx in range(1, len(world_waypoints)):
            waypoint = np.asarray(world_waypoints[idx], dtype=float)
            current = np.asarray(self.planner.get_drone_pose()["position"], dtype=float)
            dist = float(np.linalg.norm(waypoint - current))
            print(
                f"{Colors.CYAN}[NavDreamer] waypoint {idx}/{total}: dist={dist:.2f}m, "
                f"reach_tol={reach_tol:.2f}m, mode=direct_move{Colors.RESET}"
            )
            if dist < reach_tol:
                continue

            start_time = time.time()
            reached = False
            while (time.time() - start_time) < timeout_sec:
                current = np.asarray(self.planner.get_drone_pose()["position"], dtype=float)
                delta = waypoint - current
                dist = float(np.linalg.norm(delta))
                if dist < reach_tol:
                    reached = True
                    break
                direction = delta / max(dist, 1e-6)
                step_speed = min(velocity, max(0.2, dist * 0.8))
                vx, vy, vz = direction * step_speed
                client.moveByVelocityAsync(
                    float(vx),
                    float(vy),
                    float(vz),
                    poll_sec,
                    vehicle_name=drone_name,
                )
                time.sleep(poll_sec)
            if not reached:
                try:
                    client.hoverAsync(vehicle_name=drone_name)
                except Exception:
                    pass
                return False, f"waypoint_{idx}_failed:direct_move_timeout(dist={dist:.2f}m)"
        return True, "success"

    def _compute_standoff_goal(self, current: np.ndarray, target: np.ndarray) -> np.ndarray:
        """计算目标前的安全停靠点，避免直接贴到目标上。"""
        standoff = float(getattr(self.planner, "target_standoff_distance", 2.5))
        direction = target - current
        distance = np.linalg.norm(direction)
        if distance <= standoff or distance < 1e-6:
            return current.copy()
        return target - direction / distance * standoff

    def _current_yaw(self) -> float:
        """读取无人机当前偏航角（弧度）。"""
        q = self.planner.get_drone_pose()["orientation"]
        x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def _body_local_to_world(self, origin: np.ndarray, local: np.ndarray) -> np.ndarray:
        """Map a body-frame local point to AirSim world coordinates using EgoPlanner pose helpers."""
        origin = np.asarray(origin, dtype=float)
        local = np.asarray(local, dtype=float)
        try:
            pose = self.planner.get_drone_pose()
            orientation = np.asarray(pose["orientation"], dtype=float)
            quat_to_rot = getattr(self.planner, "quaternion_to_rotation_matrix", None)
            if callable(quat_to_rot):
                rotation = np.asarray(quat_to_rot(orientation), dtype=float)
                if rotation.shape == (3, 3) and np.isfinite(rotation).all():
                    return np.dot(local, rotation.T) + origin
        except Exception:
            pass

        return self._local_to_world(origin, self._current_yaw(), local)

    @staticmethod
    def _trajectory_local_to_body_ned(local: np.ndarray) -> np.ndarray:
        """Convert trajectory-local coordinates to AirSim body NED coordinates."""
        x, y, z = np.asarray(local, dtype=float)[:3]
        return np.array([x, y, -z], dtype=float)

    @staticmethod
    def _local_to_world(origin: np.ndarray, yaw: float, local: np.ndarray) -> np.ndarray:
        """将局部轨迹点按当前 yaw 旋转并转换到世界坐标。"""
        x, y, z = float(local[0]), float(local[1]), float(local[2])
        dx = math.cos(yaw) * x - math.sin(yaw) * y
        dy = math.sin(yaw) * x + math.cos(yaw) * y
        return origin + np.array([dx, dy, z], dtype=float)

    def _normalize_waypoints(self, waypoints: Any) -> List[List[float]]:
        """清洗航点格式并规范为浮点数列表。"""
        if not isinstance(waypoints, list):
            return []
        out: List[List[float]] = []
        for point in waypoints:
            if not isinstance(point, list) or len(point) < 3:
                continue
            try:
                out.append([float(point[0]), float(point[1]), float(point[2])])
            except Exception:
                continue
        if len(out) < 2:
            return []
        out[0] = [0.0, 0.0, 0.0]
        return out

    @staticmethod
    def _normalize_yaws(yaws: Any, expected: int) -> List[float]:
        """清洗航向角并补齐长度。"""
        out: List[float] = []
        if isinstance(yaws, list):
            for value in yaws:
                try:
                    out.append(float(value))
                except Exception:
                    pass
        if len(out) < expected:
            out.extend([0.0] * (expected - len(out)))
        return out[:expected]

    @staticmethod
    def _safe_float(value: Any, default: Optional[float] = 0.0) -> Optional[float]:
        try:
            if value is None:
                return default
            parsed = float(value)
            if not math.isfinite(parsed):
                return default
            return parsed
        except Exception:
            return default

    @staticmethod
    def _safe_str(value: Any) -> Optional[str]:
        if value is None:
            return None
        try:
            text = str(value).strip()
            return text or None
        except Exception:
            return None

    @staticmethod
    def _extract_json_object(text: Any) -> Optional[Dict[str, Any]]:
        """从 LLM 文本中提取 JSON 对象。"""
        if not isinstance(text, str) or not text.strip():
            return None

        cleaned = text.strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        else:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start >= 0 and end > start:
                cleaned = cleaned[start : end + 1]

        try:
            obj = json.loads(cleaned)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
