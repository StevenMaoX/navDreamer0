import base64
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from ..ui.ui_utils import Colors
from .oss_uploader import OSSAutoUploader


class VideoModelSampler:
    """Call external video APIs and save sampled videos locally."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Read sampler config and initialize provider-specific behavior."""
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", False))
        self.provider = str(self.config.get("provider", "openai_compatible"))
        self.base_url = str(self.config.get("base_url", "")).rstrip("/")
        self.endpoint = str(self.config.get("endpoint", "/videos/generations"))
        self.model = str(self.config.get("model", ""))
        self.api_key = str(self.config.get("api_key", ""))
        self.timeout_sec = float(self.config.get("timeout_sec", 180.0))
        self.output_dir = str(self.config.get("output_dir", "generated_videos"))
        self.mock_video_paths = self.config.get("mock_video_paths", [])

        self.extra_body = self.config.get("extra_body", {})
        self.image_field = str(self.config.get("image_field", "image"))
        self.prompt_field = str(self.config.get("prompt_field", "prompt"))
        self.model_field = str(self.config.get("model_field", "model"))
        self.seed_field = str(self.config.get("seed_field", "seed"))

        # DashScope async settings.
        self.async_header_value = str(self.config.get("async_header_value", "enable"))
        self.task_status_url_template = str(
            self.config.get("task_status_url_template", "https://dashscope.aliyuncs.com/api/v1/tasks/{task_id}")
        )
        self.poll_interval_sec = float(self.config.get("poll_interval_sec", 3.0))
        self.poll_timeout_sec = float(self.config.get("poll_timeout_sec", 300.0))
        self.image_url_override = str(self.config.get("image_url", "")).strip()
        self.audio_url = str(self.config.get("audio_url", "")).strip()
        self.use_data_uri = bool(self.config.get("use_data_uri", True))
        self.input_image_field = str(self.config.get("input_image_field", "img_url"))
        self.input_prompt_field = str(self.config.get("input_prompt_field", "prompt"))
        self.attach_prompt_to_input = bool(self.config.get("attach_prompt_to_input", False))
        self.parameters = self.config.get("parameters", {})
        self.oss_upload_cfg = self.config.get("oss_upload", {})
        if not isinstance(self.oss_upload_cfg, dict):
            self.oss_upload_cfg = {}
        self.oss_force_upload = bool(self.oss_upload_cfg.get("force_upload", False))
        self.oss_upload_when_has_source_url = bool(self.oss_upload_cfg.get("upload_when_has_source_url", False))
        self.oss_uploader = OSSAutoUploader(self.oss_upload_cfg)
        # Keep mapping so downstream modules can reuse source video URLs (for direct video_url judging).
        self.last_video_records: List[Dict[str, str]] = []

    def generate_videos(self, image_base64: str, prompt: str, num_samples: int) -> List[str]:
        """Generate K videos and return local mp4 paths."""
        if not self.enabled:
            return []
        self.last_video_records = []

        os.makedirs(self.output_dir, exist_ok=True)
        mock_hits = self._resolve_mock_videos(num_samples)
        if mock_hits:
            for path in mock_hits:
                self._record_video(path, "")
            print(f"{Colors.CYAN}[NavDreamer] Use mock video set: {len(mock_hits)}{Colors.RESET}")
            return mock_hits

        if not self.base_url or not self.model:
            print(f"{Colors.YELLOW}[NavDreamer] video sampler missing base_url/model, skip{Colors.RESET}")
            return []

        provider = self._resolve_provider()
        if provider == "dashscope_image2video":
            return self._generate_dashscope_i2v(image_base64, prompt, num_samples)
        if provider == "openai_compatible":
            return self._generate_openai_compatible(image_base64, prompt, num_samples)

        print(f"{Colors.YELLOW}[NavDreamer] unsupported video provider: {provider}{Colors.RESET}")
        return []

    def _resolve_provider(self) -> str:
        provider = (self.provider or "").strip().lower()
        if provider in ("dashscope", "dashscope_image2video"):
            return "dashscope_image2video"
        if "dashscope.aliyuncs.com" in self.base_url and "video-synthesis" in self.endpoint:
            return "dashscope_image2video"
        return "openai_compatible"

    def _generate_openai_compatible(self, image_base64: str, prompt: str, num_samples: int) -> List[str]:
        results: List[str] = []
        for i in range(num_samples):
            seed = int(time.time() * 1000) % 10000000 + i
            try:
                payload = self._build_payload(prompt, image_base64, seed)
                json_resp = self._post_json(payload)
                video_path, source_url = self._extract_and_save_one(json_resp, seed, i)
                if video_path:
                    results.append(video_path)
                    source_url = self._resolve_final_source_url(video_path, source_url or "")
                    self._record_video(video_path, source_url)
            except Exception as e:
                print(f"{Colors.YELLOW}[NavDreamer] video sample {i + 1} failed: {e}{Colors.RESET}")
        return results

    def _generate_dashscope_i2v(self, image_base64: str, prompt: str, num_samples: int) -> List[str]:
        results: List[str] = []
        for i in range(num_samples):
            seed = int(time.time() * 1000) % 10000000 + i
            try:
                task_id, create_resp = self._dashscope_create_task(image_base64, prompt, seed)
                video_url = self._extract_video_url_from_create(create_resp)
                if not video_url and task_id:
                    task_obj = self._dashscope_wait_task(task_id)
                    video_url = self._extract_video_url_from_task(task_obj)
                if not video_url:
                    raise ValueError("DashScope did not return a video url")

                file_path = os.path.join(self.output_dir, f"dream_{seed}_{i}.mp4")
                self._download_video(video_url, file_path)
                results.append(file_path)
                source_url = self._resolve_final_source_url(file_path, video_url)
                self._record_video(file_path, source_url)
            except Exception as e:
                print(f"{Colors.YELLOW}[NavDreamer] dashscope sample {i + 1} failed: {e}{Colors.RESET}")
        return results

    def _dashscope_create_task(self, image_base64: str, prompt: str, seed: int) -> Tuple[Optional[str], Dict[str, Any]]:
        url = self._join_url(self.base_url, self.endpoint)
        headers = {
            "Content-Type": "application/json",
            "X-DashScope-Async": self.async_header_value,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = self._build_dashscope_payload(image_base64, prompt, seed)
        response = requests.post(url, json=payload, headers=headers, timeout=self.timeout_sec)
        data = self._parse_json_response(response)

        if response.status_code >= 400:
            msg = data.get("message") or data.get("error", {}).get("message") or response.text[:300]
            raise RuntimeError(f"DashScope create failed ({response.status_code}): {msg}")

        task_id = (
            self._dig(data, ["output", "task_id"])
            or self._dig(data, ["data", "task_id"])
            or data.get("task_id")
        )
        if task_id is not None:
            task_id = str(task_id)
        return task_id, data

    def _dashscope_wait_task(self, task_id: str) -> Dict[str, Any]:
        status_url = self.task_status_url_template.format(task_id=task_id)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        start = time.time()
        last_status = None

        while True:
            if (time.time() - start) > self.poll_timeout_sec:
                raise TimeoutError(f"DashScope task timeout after {self.poll_timeout_sec:.0f}s: {task_id}")

            response = requests.get(status_url, headers=headers, timeout=self.timeout_sec)
            data = self._parse_json_response(response)
            if response.status_code >= 400:
                msg = data.get("message") or data.get("error", {}).get("message") or response.text[:300]
                raise RuntimeError(f"DashScope task polling failed ({response.status_code}): {msg}")

            status = self._task_status(data)
            if status != last_status:
                print(f"{Colors.CYAN}[NavDreamer] dashscope task {task_id} status={status}{Colors.RESET}")
                last_status = status

            if status in ("SUCCEEDED", "COMPLETED", "SUCCESS"):
                return data
            if status in ("FAILED", "CANCELED", "CANCELLED", "EXPIRED"):
                msg = self._dig(data, ["output", "message"]) or data.get("message") or "task failed"
                raise RuntimeError(f"DashScope task failed ({task_id}): {msg}")

            time.sleep(self.poll_interval_sec)

    def _build_dashscope_payload(self, image_base64: str, prompt: str, seed: int) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"model": self.model}
        input_obj: Dict[str, Any] = {}
        lower_model = self.model.lower()

        image_url = self.image_url_override or self._as_data_uri(image_base64)
        if not image_url:
            raise ValueError("No image_url provided for DashScope")
        input_obj[self.input_image_field] = image_url

        if "wan2.2-s2v" in lower_model and not self.audio_url:
            raise ValueError("wan2.2-s2v requires input.audio_url; set navdreamer.video_sampling.audio_url")
        if self.audio_url:
            input_obj["audio_url"] = self.audio_url

        # i2v models require prompt in input; s2v can omit it.
        force_prompt = "-i2v" in lower_model or "i2v-" in lower_model
        if prompt and (self.attach_prompt_to_input or force_prompt):
            input_obj[self.input_prompt_field] = prompt

        payload["input"] = input_obj
        if isinstance(self.parameters, dict) and self.parameters:
            payload["parameters"] = dict(self.parameters)
        else:
            payload["parameters"] = {}
        payload["parameters"]["seed"] = seed
        return payload

    def _extract_video_url_from_create(self, data: Dict[str, Any]) -> Optional[str]:
        # Some endpoints may return url directly in creation response.
        for path in (
            ["output", "video_url"],
            ["output", "results", "video_url"],
            ["output", "result_url"],
            ["data", "video_url"],
        ):
            value = self._dig(data, path)
            if isinstance(value, str) and value:
                return value
        return None

    def _extract_video_url_from_task(self, data: Dict[str, Any]) -> Optional[str]:
        output = data.get("output", {})
        if isinstance(output, dict):
            if isinstance(output.get("video_url"), str):
                return output.get("video_url")
            results = output.get("results")
            if isinstance(results, list):
                for item in results:
                    if isinstance(item, dict):
                        for key in ("video_url", "url", "output_url"):
                            val = item.get(key)
                            if isinstance(val, str) and val:
                                return val
            if isinstance(results, dict):
                for key in ("video_url", "url", "output_url"):
                    val = results.get(key)
                    if isinstance(val, str) and val:
                        return val

        # Generic fallback for other response structures.
        for path in (["data", "video_url"], ["data", "url"], ["url"]):
            val = self._dig(data, path)
            if isinstance(val, str) and val:
                return val
        return None

    def _download_video(self, url: str, file_path: str):
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        response = requests.get(url, headers=headers, timeout=self.timeout_sec)
        response.raise_for_status()
        with open(file_path, "wb") as f:
            f.write(response.content)

    def _build_payload(self, prompt: str, image_base64: str, seed: int) -> Dict[str, Any]:
        body = dict(self.extra_body) if isinstance(self.extra_body, dict) else {}
        body[self.model_field] = self.model
        body[self.prompt_field] = prompt
        body[self.image_field] = image_base64
        body[self.seed_field] = seed
        return body

    def _post_json(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = self._join_url(self.base_url, self.endpoint)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        response = requests.post(url, json=payload, headers=headers, timeout=self.timeout_sec)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Video API response is not a JSON object")
        return data

    def _extract_and_save_one(self, json_resp: Dict[str, Any], seed: int, idx: int) -> Tuple[str, Optional[str]]:
        items = self._extract_video_items(json_resp)
        if not items:
            raise ValueError("No video data found in API response")

        for item in items:
            file_path = os.path.join(self.output_dir, f"dream_{seed}_{idx}.mp4")
            if "b64_json" in item:
                raw = base64.b64decode(item["b64_json"])
                with open(file_path, "wb") as f:
                    f.write(raw)
                return file_path, None

            if "base64" in item:
                raw = base64.b64decode(item["base64"])
                with open(file_path, "wb") as f:
                    f.write(raw)
                return file_path, None

            if "url" in item:
                video_data = requests.get(item["url"], timeout=self.timeout_sec)
                video_data.raise_for_status()
                with open(file_path, "wb") as f:
                    f.write(video_data.content)
                return file_path, str(item["url"])

        raise ValueError("Unsupported video item format")

    def _record_video(self, local_path: str, source_url: str):
        if not local_path:
            return
        self.last_video_records.append(
            {
                "local_path": os.path.normpath(local_path),
                "source_url": source_url or "",
            }
        )

    def _resolve_final_source_url(self, local_path: str, source_url: str) -> str:
        """
        Return the best source URL for downstream judge:
        - keep existing provider URL by default
        - optionally upload local file to OSS and use uploaded URL
        """
        existing = (source_url or "").strip()
        should_upload = False
        if self.oss_uploader.available():
            if self.oss_force_upload:
                should_upload = True
            elif existing:
                should_upload = self.oss_upload_when_has_source_url
            else:
                should_upload = True

        if not should_upload:
            return existing

        try:
            uploaded_url = self.oss_uploader.upload_file(local_path)
            if uploaded_url:
                print(f"{Colors.CYAN}[NavDreamer] OSS uploaded: {os.path.basename(local_path)}{Colors.RESET}")
                return uploaded_url
        except Exception as e:
            print(f"{Colors.YELLOW}[NavDreamer] OSS upload failed ({os.path.basename(local_path)}): {e}{Colors.RESET}")
        return existing

    def get_source_url(self, local_path: str) -> str:
        if not local_path:
            return ""
        target = os.path.normpath(local_path)
        for item in reversed(self.last_video_records):
            if os.path.normpath(item.get("local_path", "")) == target:
                return str(item.get("source_url", ""))
        return ""

    @staticmethod
    def _extract_video_items(data: Dict[str, Any]) -> List[Dict[str, Any]]:
        candidates = []
        for key in ("data", "videos", "results"):
            value = data.get(key)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        candidates.append(item)

        if not candidates and isinstance(data.get("video"), dict):
            candidates.append(data["video"])
        if not candidates and any(k in data for k in ("url", "b64_json", "base64")):
            candidates.append(data)
        return candidates

    def _resolve_mock_videos(self, num_samples: int) -> List[str]:
        if not isinstance(self.mock_video_paths, list):
            return []
        valid = []
        for path in self.mock_video_paths:
            if isinstance(path, str) and os.path.exists(path):
                valid.append(path)
        return valid[:num_samples]

    def _as_data_uri(self, image_base64: str) -> str:
        if not image_base64:
            return ""
        if self.use_data_uri:
            return f"data:image/png;base64,{image_base64}"
        return image_base64

    @staticmethod
    def _join_url(base: str, endpoint: str) -> str:
        if endpoint.startswith("http://") or endpoint.startswith("https://"):
            return endpoint
        if not base:
            return endpoint
        if endpoint.startswith("/"):
            return base + endpoint
        return base + "/" + endpoint

    @staticmethod
    def _parse_json_response(response: requests.Response) -> Dict[str, Any]:
        try:
            data = response.json()
            if isinstance(data, dict):
                return data
            return {"raw": data}
        except Exception:
            return {"raw_text": response.text}

    @staticmethod
    def _dig(obj: Any, path: List[str]) -> Any:
        cur = obj
        for key in path:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(key)
        return cur

    @staticmethod
    def _task_status(data: Dict[str, Any]) -> str:
        status = (
            VideoModelSampler._dig(data, ["output", "task_status"])
            or data.get("status")
            or data.get("task_status")
        )
        if status is None:
            return "UNKNOWN"
        return str(status).upper()
