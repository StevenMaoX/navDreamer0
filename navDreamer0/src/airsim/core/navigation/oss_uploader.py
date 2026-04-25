import os
import posixpath
import time
from typing import Any, Dict, Optional
from urllib.parse import quote


class OSSAutoUploader:
    """Upload local files to Alibaba Cloud OSS and return a reachable URL."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", False))
        self.bucket_name = str(self.config.get("bucket", "")).strip() or os.getenv("OSS_BUCKET", "").strip()
        self.endpoint = str(self.config.get("endpoint", "")).strip() or os.getenv("OSS_ENDPOINT", "").strip()
        self.access_key_id = str(self.config.get("access_key_id", "")).strip() or os.getenv("OSS_ACCESS_KEY_ID", "").strip()
        self.access_key_secret = str(self.config.get("access_key_secret", "")).strip() or os.getenv(
            "OSS_ACCESS_KEY_SECRET", ""
        ).strip()
        self.security_token = str(self.config.get("security_token", "")).strip() or os.getenv("OSS_SECURITY_TOKEN", "").strip()
        self.object_prefix = str(self.config.get("object_prefix", "navdreamer/videos")).strip().strip("/")
        self.public_base_url = str(self.config.get("public_base_url", "")).strip().rstrip("/")
        self.signed_url_expire_seconds = int(self.config.get("signed_url_expire_seconds", 0))
        self.overwrite = bool(self.config.get("overwrite", False))

        self._oss2 = None
        self._bucket = None

    def available(self) -> bool:
        if not self.enabled:
            return False
        if not self.bucket_name or not self.endpoint:
            return False
        if not self.access_key_id or not self.access_key_secret:
            return False
        return True

    def _ensure_client(self):
        if self._bucket is not None:
            return
        import oss2

        self._oss2 = oss2
        auth = oss2.Auth(self.access_key_id, self.access_key_secret)
        endpoint = self.endpoint
        if endpoint.startswith("http://"):
            endpoint = endpoint[len("http://") :]
        if endpoint.startswith("https://"):
            endpoint = endpoint[len("https://") :]
        self._bucket = oss2.Bucket(auth, endpoint, self.bucket_name)

    def _build_object_key(self, local_path: str, object_key: Optional[str] = None) -> str:
        if object_key:
            return object_key.strip().lstrip("/")
        filename = os.path.basename(local_path)
        if self.overwrite:
            return posixpath.join(self.object_prefix, filename) if self.object_prefix else filename
        stem, ext = os.path.splitext(filename)
        ts = int(time.time() * 1000)
        final_name = f"{stem}_{ts}{ext}"
        return posixpath.join(self.object_prefix, final_name) if self.object_prefix else final_name

    def _public_url(self, object_key: str) -> str:
        key = quote(object_key)
        if self.public_base_url:
            return f"{self.public_base_url}/{key}"

        endpoint = self.endpoint
        if endpoint.startswith("http://") or endpoint.startswith("https://"):
            return f"{endpoint.rstrip('/')}/{key}"
        return f"https://{self.bucket_name}.{endpoint}/{key}"

    def upload_file(self, local_path: str, object_key: Optional[str] = None) -> str:
        if not self.available():
            raise RuntimeError("OSS uploader is not configured")
        if not os.path.exists(local_path):
            raise FileNotFoundError(local_path)

        self._ensure_client()
        key = self._build_object_key(local_path, object_key)
        self._bucket.put_object_from_file(key, local_path)

        if self.signed_url_expire_seconds > 0:
            signed = self._bucket.sign_url("GET", key, self.signed_url_expire_seconds)
            if isinstance(signed, str) and signed:
                return signed
        return self._public_url(key)
