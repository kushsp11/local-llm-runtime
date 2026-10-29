"""Hugging Face Hub Model Downloader for local-llm-runtime.

Provides:
1. Curated catalog of 100% compatible models on Apple Silicon (MLX & Safetensors).
2. Background downloading with real-time byte & progress tracking.
3. Automatic placement into local model repositories (~/.lmstudio/models or ./models).
4. Cancellation and status reporting for Web UI and CLI.
"""
from __future__ import annotations

import logging
from pathlib import Path
import re
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

# Curated catalog of verified, high-performance compatible models for Apple Silicon
RECOMMENDED_MODELS: list[dict[str, Any]] = [
    {
        "repo_id": "mlx-community/Llama-3.2-3B-Instruct-4bit",
        "name": "Llama 3.2 3B Instruct (4-bit)",
        "parameters": "3.2B",
        "size_gb": 1.8,
        "format": "mlx-quantized",
        "category": "General Assistant",
        "recommended_ram_gb": 2.5,
        "description": "Meta's official lightweight model, optimized with 4-bit MLX quantization for ultra-fast, smooth Mac inference.",
        "badge": "Popular",
    },
    {
        "repo_id": "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
        "name": "Qwen 2.5 Coder 7B Instruct (4-bit)",
        "parameters": "7B",
        "size_gb": 4.5,
        "format": "mlx-quantized",
        "category": "Coding & Tech",
        "recommended_ram_gb": 5.0,
        "description": "Top-tier open-source coding model. Exceptional code generation, refactoring, and bug finding across 92 languages.",
        "badge": "Best for Coding",
    },
    {
        "repo_id": "mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit",
        "name": "Qwen 2.5 Coder 1.5B Instruct (4-bit)",
        "parameters": "1.5B",
        "size_gb": 1.0,
        "format": "mlx-quantized",
        "category": "Fast Coding Assistant",
        "recommended_ram_gb": 1.5,
        "description": "Ultra-responsive coding model with instant startup and fast generation on all Apple Silicon Macbooks.",
        "badge": "Fast",
    },
    {
        "repo_id": "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "name": "Qwen 2.5 3B Instruct (4-bit)",
        "parameters": "3B",
        "size_gb": 2.0,
        "format": "mlx-quantized",
        "category": "General Assistant",
        "recommended_ram_gb": 2.5,
        "description": "Balanced high-quality conversational model with robust reasoning and clean instruction following.",
        "badge": "Recommended",
    },
    {
        "repo_id": "mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit",
        "name": "DeepSeek R1 Distill Qwen 7B (4-bit)",
        "parameters": "7B",
        "size_gb": 4.5,
        "format": "mlx-quantized",
        "category": "Reasoning & Math",
        "recommended_ram_gb": 5.0,
        "description": "Distilled DeepSeek-R1 reasoning model featuring step-by-step chain-of-thought for complex logic and math.",
        "badge": "Reasoning",
    },
    {
        "repo_id": "mlx-community/Llama-3.2-1B-Instruct-4bit",
        "name": "Llama 3.2 1B Instruct (4-bit)",
        "parameters": "1.2B",
        "size_gb": 0.8,
        "format": "mlx-quantized",
        "category": "Lightweight Assistant",
        "recommended_ram_gb": 1.2,
        "description": "Compact Meta Llama model, ideal for lightweight background tasks, CLI assistants, and battery efficiency.",
        "badge": "Lightweight",
    },
    {
        "repo_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "name": "SmolLM2 135M Instruct",
        "parameters": "135M",
        "size_gb": 0.3,
        "format": "safetensors",
        "category": "Ultra-Lightweight / Test",
        "recommended_ram_gb": 0.5,
        "description": "Tiny 135M parameter official Hugging Face model running at 100+ tok/s with virtually zero memory footprint. Ideal for instant tests.",
        "badge": "Instant",
    },
    {
        "repo_id": "RecursiveSI/flint-int4",
        "name": "Flint Sparse MoE (INT4)",
        "parameters": "35B MoE",
        "size_gb": 21.0,
        "format": "safetensors",
        "category": "Sparse MoE",
        "recommended_ram_gb": 2.5,
        "description": "High-capacity sparse Mixture of Experts architecture running efficiently on Mac unified memory via selective streaming.",
        "badge": "MoE",
    },
    {
        "repo_id": "mlx-community/gpt-oss-20b-MXFP4-Q8",
        "name": "GPT-OSS 20B (MXFP4-Q8)",
        "parameters": "20B MoE",
        "size_gb": 11.2,
        "format": "mlx-quantized",
        "category": "Sparse MoE",
        "recommended_ram_gb": 2.5,
        "description": "Open-weights MoE model quantized with MXFP4 for high accuracy and sparse expert memory caching.",
        "badge": "MoE",
    },
]

# Patterns to include when downloading models (skips unneeded GGUF, pytorch_model.bin, onnx, etc.)
DEFAULT_ALLOW_PATTERNS = [
    "*.safetensors",
    "model.safetensors.index.json",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.json",
    "generation_config.json",
]


class HFDownloadManager:
    """Singleton manager for background model downloads from Hugging Face Hub."""

    _instance: HFDownloadManager | None = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.status: str = "idle"  # "idle", "downloading", "completed", "error"
        self.repo_id: str | None = None
        self.dest_path: str | None = None
        self.downloaded_bytes: int = 0
        self.total_bytes: int = 0
        self.current_file: str | None = None
        self.speed_mb_s: float = 0.0
        self.error: str | None = None
        self.percent: float = 0.0
        self._thread: threading.Thread | None = None
        self._cancel_requested: bool = False
        self._start_time: float = 0.0

    @classmethod
    def get_instance(cls) -> "HFDownloadManager":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @staticmethod
    def is_valid_repo_id(repo_id: str) -> bool:
        """Validate that repo_id conforms to Hugging Face naming conventions and contains no path traversal."""
        if not repo_id or not isinstance(repo_id, str):
            return False
        clean = repo_id.strip()
        if not clean:
            return False
        # Disallow backslashes, double dots, null bytes, or leading/trailing slashes
        if ".." in clean or "\\" in clean or "\0" in clean or clean.startswith("/") or clean.endswith("/"):
            return False
        # Hugging Face format: [namespace/]model_name
        pattern = r"^[a-zA-Z0-9][a-zA-Z0-9._-]*(?:/[a-zA-Z0-9][a-zA-Z0-9._-]*)*$"
        if not re.match(pattern, clean):
            return False
        parts = clean.split("/")
        if len(parts) > 2:
            return False
        for part in parts:
            if part in (".", "..") or not part:
                return False
        return True

    @staticmethod
    def resolve_destination(repo_id: str, custom_dest: Path | str | None = None) -> Path:
        """Resolve physical destination path for the repo with path traversal protection."""
        if not HFDownloadManager.is_valid_repo_id(repo_id):
            raise ValueError(
                f"Invalid repository ID '{repo_id}'. Must be in 'owner/model' or 'model' format "
                "without directory traversal sequences ('..') or invalid characters."
            )

        parts = repo_id.strip("/").split("/")
        org = parts[0] if len(parts) > 1 else "misc"
        model_name = parts[1] if len(parts) > 1 else parts[0]

        if custom_dest is not None:
            custom_path = Path(custom_dest).expanduser().resolve()
            # If the user passed a directory ending with the model name, use directly
            if custom_path.name == model_name:
                dest = custom_path
                base_dir = custom_path.parent
            else:
                dest = custom_path / org / model_name
                base_dir = custom_path
        else:
            lmstudio_dir = (Path.home() / ".lmstudio" / "models").resolve()
            if lmstudio_dir.exists():
                base_dir = lmstudio_dir
            else:
                base_dir = (Path.cwd() / "models").resolve()
            dest = base_dir / org / model_name

        dest = dest.resolve()
        # Verify that dest is strictly contained within base_dir
        try:
            dest.relative_to(base_dir)
        except ValueError:
            raise ValueError(f"Security error: Destination '{dest}' escapes base directory '{base_dir}'.")

        dest.mkdir(parents=True, exist_ok=True)
        return dest

    def get_status(self) -> dict[str, Any]:
        """Return download progress and status for UI & API polling."""
        with self._lock:
            return {
                "status": self.status,
                "repo_id": self.repo_id,
                "dest_path": self.dest_path,
                "downloaded_bytes": self.downloaded_bytes,
                "total_bytes": self.total_bytes,
                "downloaded_mb": round(self.downloaded_bytes / (1024 * 1024), 1),
                "total_mb": round(self.total_bytes / (1024 * 1024), 1) if self.total_bytes else 0,
                "percent": round(self.percent, 1),
                "speed_mb_s": round(self.speed_mb_s, 2),
                "current_file": self.current_file,
                "error": self.error,
            }

    def start_download(self, repo_id: str, custom_dest: Path | str | None = None) -> dict[str, Any]:
        """Initiate background download of a Hugging Face model repository."""
        clean_repo = (repo_id or "").strip()
        if not self.is_valid_repo_id(clean_repo):
            return {
                "status": "error",
                "message": f"Invalid repository ID '{repo_id}'. Must be in 'owner/model' or 'model' format without directory traversal.",
            }

        try:
            resolved_dest = str(self.resolve_destination(clean_repo, custom_dest))
        except ValueError as err:
            return {
                "status": "error",
                "message": str(err),
            }

        with self._lock:
            if self.status == "downloading":
                return {
                    "status": "error",
                    "message": f"Another download is already in progress ({self.repo_id}).",
                }

            self.status = "downloading"
            self.repo_id = clean_repo
            self.dest_path = resolved_dest
            self.downloaded_bytes = 0
            self.total_bytes = 0
            self.current_file = "Preparing download..."
            self.speed_mb_s = 0.0
            self.error = None
            self.percent = 0.0
            self._cancel_requested = False
            self._start_time = time.time()

        self._thread = threading.Thread(
            target=self._run_download,
            args=(self.repo_id, Path(self.dest_path)),
            daemon=True,
        )
        self._thread.start()
        return {
            "status": "ok",
            "message": f"Started downloading {self.repo_id} to {self.dest_path}",
            "dest_path": self.dest_path,
        }

    def cancel_download(self) -> dict[str, Any]:
        """Request cancellation of the active download."""
        with self._lock:
            if self.status != "downloading":
                return {"status": "ok", "message": "No active download to cancel."}
            self._cancel_requested = True
            self.status = "error"
            self.error = "Download cancelled by user."
        return {"status": "ok", "message": "Download cancellation requested."}

    def _run_download(self, repo_id: str, dest_dir: Path) -> None:
        """Worker thread executing snapshot_download with file tracking."""
        from huggingface_hub import HfApi, snapshot_download

        manager = self

        try:
            api = HfApi()
            # Verify repo exists and compute total size
            model_info = api.model_info(repo_id=repo_id)
            total_size = 0
            if model_info.siblings:
                for s in model_info.siblings:
                    rfilename = s.rfilename
                    # Check if matches allow patterns
                    if any(
                        rfilename.endswith(p.replace("*", "")) or rfilename == p
                        for p in DEFAULT_ALLOW_PATTERNS
                    ):
                        if getattr(s, "size", None):
                            total_size += s.size

            with manager._lock:
                manager.total_bytes = total_size

            # Custom tqdm class to intercept file download progress
            from tqdm import tqdm

            class CustomProgressTracker(tqdm):
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    super().__init__(*args, **kwargs)
                    desc = kwargs.get("desc") or ""
                    with manager._lock:
                        manager.current_file = desc

                def update(self, n: int = 1) -> None:
                    super().update(n)
                    if manager._cancel_requested:
                        raise KeyboardInterrupt("Download cancelled")
                    with manager._lock:
                        manager.downloaded_bytes += n
                        if manager.total_bytes > 0:
                            manager.percent = min(100.0, (manager.downloaded_bytes / manager.total_bytes) * 100.0)
                        elapsed = time.time() - manager._start_time
                        if elapsed > 0:
                            manager.speed_mb_s = (manager.downloaded_bytes / (1024 * 1024)) / elapsed

            # Perform the snapshot download
            snapshot_download(
                repo_id=repo_id,
                local_dir=dest_dir,
                allow_patterns=DEFAULT_ALLOW_PATTERNS,
                tqdm_class=CustomProgressTracker,
                max_workers=4,
            )

            # Profile model with HFModelResolver to create .llmrt_profile.json
            try:
                from llmrt.models.hf_resolver import HFModelResolver
                HFModelResolver.resolve(dest_dir)
            except Exception as e:
                logger.debug("Failed to auto-profile downloaded model: %s", e)

            try:
                from llmrt.server.model_discovery import register_custom_model_dir
                register_custom_model_dir(dest_dir.parent)
                register_custom_model_dir(dest_dir)
            except Exception:
                pass

            with manager._lock:
                manager.status = "completed"
                manager.percent = 100.0
                manager.current_file = "Download completed!"

        except KeyboardInterrupt:
            with manager._lock:
                manager.status = "error"
                manager.error = "Download cancelled by user."
        except Exception as e:
            logger.error("Error downloading Hugging Face model %s: %s", repo_id, e)
            with manager._lock:
                manager.status = "error"
                manager.error = str(e)
