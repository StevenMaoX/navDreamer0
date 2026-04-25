"""Configuration management module"""
import json
import os
from typing import Dict, Any


class Config:
    
    def __init__(self, config_path: str = "config.json"):
        self.config_path = config_path
        self._config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def get(self, key: str, default: Any = None) -> Any:
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def get_vision_config(self) -> Dict[str, Any]:
        api_type = self.get("API_TYPE", "openai")
        
        if api_type == "openai":
            return {
                "enabled": self.get("vision.enabled", False),
                "api_key": self.get("OPENAI_API_KEY", ""),
                "base_url": self.get("OPENAI_BASE_URL", ""),
                "model": self.get("OPENAI_MODEL", "qwen2.5-vl-72b-instruct")
            }
        elif api_type == "ollama":
            return {
                "enabled": self.get("vision.enabled", False),
                "api_key": "",
                "base_url": self.get("vision.base_url", "http://127.0.0.1:11434"),
                "model": self.get("OLLAMA_MODEL", "qwen3-vl:4b-instruct")
            }
        elif api_type == "vllm":
            return {
                "enabled": self.get("vision.enabled", False),
                "api_key": "EMPTY",
                "base_url": self.get("VLLM_BASE_URL", "http://192.168.10.4:8000/v1"),
                "model": self.get("VLLM_MODEL", "qwen2.5-vl-72b-instruct")
            }
        else:
            return {
                "enabled": False,
                "api_key": "",
                "base_url": "",
                "model": ""
            }
    
    def get_control_config(self) -> Dict[str, Any]:
        api_type = self.get("API_TYPE", "openai")
        
        if api_type == "openai":
            return {
                "enabled": self.get("control.enabled", True),
                "api_key": self.get("OPENAI_API_KEY", ""),
                "base_url": self.get("OPENAI_BASE_URL", ""),
                "model": self.get("OPENAI_MODEL", "qwen2.5-vl-72b-instruct")
            }
        elif api_type == "ollama":
            return {
                "enabled": self.get("control.enabled", True),
                "api_key": "",
                "base_url": self.get("control.base_url", "http://127.0.0.1:11434"),
                "model": self.get("OLLAMA_MODEL", "qwen3-vl:4b-instruct")
            }
        elif api_type == "vllm":
            return {
                "enabled": self.get("control.enabled", True),
                "api_key": "EMPTY",
                "base_url": self.get("VLLM_BASE_URL", "http://192.168.10.4:8000/v1"),
                "model": self.get("VLLM_MODEL", "qwen2.5-vl-72b-instruct")
            }
        else:
            return {
                "enabled": True,
                "api_key": "",
                "base_url": "",
                "model": ""
            }
    
    def get_planner_config(self) -> Dict[str, Any]:
        return {
            "lidar_sensors": self.get("planner.lidar_sensors", ["LidarSensor1"]),
            "safety_distance": self.get("planner.safety_distance", 1.8),
            "goal_tolerance": self.get("planner.goal_tolerance", 0.8),
            "target_standoff_distance": self.get("planner.target_standoff_distance", 2.5)
        }

    def get_navdreamer_config(self) -> Dict[str, Any]:
        """返回 NavDreamer 相关配置，包括视频/解码/尺度恢复子模块参数。"""
        return {
            "enabled": self.get("navdreamer.enabled", True),
            "num_samples": self.get("navdreamer.num_samples", 4),
            "candidate_waypoints": self.get("navdreamer.candidate_waypoints", 6),
            "use_vlm_judge": self.get("navdreamer.use_vlm_judge", True),
            "search_360": self.get("navdreamer.search_360", True),
            "waypoint_timeout_sec": self.get("navdreamer.waypoint_timeout_sec", 45.0),
            "waypoint_reach_tolerance": self.get("navdreamer.waypoint_reach_tolerance", 1.0),
            "min_scale": self.get("navdreamer.min_scale", 0.4),
            "max_scale": self.get("navdreamer.max_scale", 40.0),
            "moge2_use_video_frame": self.get("navdreamer.moge2_use_video_frame", True),
            "max_velocity_bounds": self.get("navdreamer.max_velocity_bounds", [0.8, 5.0]),
            "max_acceleration_bounds": self.get("navdreamer.max_acceleration_bounds", [0.5, 6.0]),
            "video_sample_frames": self.get("navdreamer.video_sample_frames", 8),
            "video_prompt_template": self.get(
                "navdreamer.video_prompt_template",
                (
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
                ),
            ),
            "video_negative_prompt": self.get(
                "navdreamer.video_negative_prompt",
                "",
            ),
            "video_prompt_mode": self.get(
                "navdreamer.video_prompt_mode",
                "refined",
            ),
            "video_prompt_refiner": self.get(
                "navdreamer.video_prompt_refiner",
                {
                    "enabled": False,
                    "api_key": "",
                    "base_url": self.get("OPENAI_BASE_URL", "https://api.zhizengzeng.com/v1"),
                    "model": "gpt-5.4",
                    "max_tokens": 420,
                    "temperature": 0.2,
                    "timeout_sec": 45.0,
                    "log_response": False,
                    "system_prompt": (
                        "You are an expert prompt engineer for first-person drone navigation video generation. "
                        "Given one start frame and a user instruction, produce one concise, high-quality prompt "
                        "that preserves scene geometry and navigation intent while maximizing motion realism. "
                        "Output only the final prompt text."
                    ),
                },
            ),
            "video_oversample_factor": self.get("navdreamer.video_oversample_factor", 1.0),
            "log_video_prompt": self.get("navdreamer.log_video_prompt", False),
            "video_quality_filter": self.get(
                "navdreamer.video_quality_filter",
                {
                    "enabled": True,
                    "min_frames": 12,
                    "max_eval_frames": 48,
                    "min_motion_mean": 1.2,
                    "max_motion_cv": 1.8,
                    "max_jump_ratio": 6.0,
                    "min_quality_score": 0.15,
                },
            ),
            "video_judge": self.get(
                "navdreamer.video_judge",
                {
                    "enabled": True,
                    "select_top_k": 1,
                    "require_pass": True,
                    "video_fps": 2,
                    "transport": "dashscope_local_file",
                    "video_url_template": "",
                    "allow_file_url": False,
                    "dashscope_api_key": "",
                    "model_override": "",
                    "max_tokens": 1200,
                    "temperature": 0.0,
                    "log_prompt": False,
                    "weights": {
                        "task_performance": 1.4,
                        "action_safety": 0.8,
                        "scene_consistency": 0.8,
                    },
                    "prompt_template": (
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
                    ),
                },
            ),
            "video_sampling": self.get("navdreamer.video_sampling", {
                "enabled": False,
                "provider": "dashscope_image2video",
                "base_url": "",
                "endpoint": "/api/v1/services/aigc/video-generation/video-synthesis",
                "model": "",
                "api_key": "",
                "timeout_sec": 180.0,
                "output_dir": "generated_videos",
                "mock_video_paths": [],
                "task_status_url_template": "https://dashscope.aliyuncs.com/api/v1/tasks/{task_id}",
                "poll_interval_sec": 3.0,
                "poll_timeout_sec": 300.0,
                "use_data_uri": True,
                "input_image_field": "img_url",
                "input_prompt_field": "prompt",
                "image_url": "",
                "audio_url": "",
                "attach_prompt_to_input": True,
                "parameters": {},
                "oss_upload": {
                    "enabled": False,
                    "force_upload": False,
                    "upload_when_has_source_url": False,
                    "endpoint": "",
                    "bucket": "",
                    "access_key_id": "",
                    "access_key_secret": "",
                    "security_token": "",
                    "object_prefix": "navdreamer/videos",
                    "public_base_url": "",
                    "signed_url_expire_seconds": 0,
                    "overwrite": False
                }
            }),
            "frame_sampling": self.get("navdreamer.frame_sampling", {
                "num_frames": 8,
                "save_debug_frames": False,
                "debug_dir": "sampled_frames"
            }),
            "pi3": self.get("navdreamer.pi3", {
                "enabled": True,
                "endpoint": "",
                "api_key": "",
                "timeout_sec": 60.0,
                "default_waypoints": 6,
                "default_max_velocity": 2.2,
                "default_max_acceleration": 2.5,
                "remote_accept_raw_pose": True,
                "pose_stride": 1,
                "pose_min_translation": 0.02,
                "normalize_pose_waypoints": True,
                "max_waypoints_from_pose": 8,
                "force_waypoint_count": 0,
                "ngrok_skip_browser_warning": False,
            }),
            "moge2": self.get("navdreamer.moge2", {
                "enabled": True,
                "endpoint": "",
                "api_key": "",
                "timeout_sec": 30.0,
                "send_image_b64": True,
                "send_desired_distance": True,
                "send_instruction": True,
                "default_remote_confidence": 0.7,
                "min_remote_confidence": 0.0,
                "ngrok_skip_browser_warning": False,
            }),
            "remote_server": self.get("navdreamer.remote_server", {
                "enabled": False,
                "endpoint": "http://YOUR_SERVER_IP:8020/plan",
                "api_key": "",
                "timeout_sec": 900.0,
                "disable_fallback": True,
                "execution_mode": "ego_planner",
                "fallback_scale": 1.0,
                "scale_multiplier": 1.0,
                "direct_move_velocity": 1.5,
                "ngrok_skip_browser_warning": False,
            }),
            "server": self.get("navdreamer.server", {
                "auth_token": "",
                "fallback_scale": 1.0,
                "scale_multiplier": 1.0,
                "default_desired_distance_m": None,
                "local_pi3": {
                    "enabled": False,
                    "repo_path": "../../../pi3/Pi3-main",
                    "api_key": "",
                    "save_cloud": True,
                },
                "local_moge2": {
                    "enabled": False,
                    "repo_path": "../../../moge2/MoGe-main",
                    "api_key": "",
                },
            }),
            "precomputed_raw_json": self.get("navdreamer.precomputed_raw_json", {
                "enabled": False,
                "path": "",
                "use_moge2_scale": True,
                "fallback_scale": 1.0,
                "scale_multiplier": 1.0,
                "reach_tolerance": 0.15,
                "planner_goal_tolerance": 0.15,
                "execution_mode": "direct_move",
                "direct_move_velocity": 1.5,
                "direct_move_timeout_sec": 45.0,
                "direct_move_poll_interval_sec": 0.2,
                "disable_fallback": True,
            }),
        }
