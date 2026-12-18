"""Where the LLM runs: a GGUF model in this process (llama-cpp-python), or an OpenAI-compatible server.

Both backends answer ``chat(messages, **kwargs)`` with an OpenAI-shaped response
(``{"choices": [{"message": {"content": ...}, "finish_reason": ...}], "usage": {...}}``) and have ``load()``,
``unload()`` and ``holds_model`` (True while model weights sit in this process's memory). ``LLMManager`` picks one
by ``LLM_API_URL``; everything above it (prompts, retries, JSON parsing) is the same for both.
"""

import gc
import logging
import os
from typing import Protocol

from config import LLM_API_KEY, LLM_API_MODEL, LLM_API_URL, LLM_MODEL_REPO, LLM_N_CTX, LLM_THREADS, LLM_TIMEOUT
from core.gpu_manager import GPUManager
from infrastructure.llm_client import OpenAICompatibleClient

try:
    import torch
except ImportError:
    torch = None

try:
    from llama_cpp import Llama, llama_supports_gpu_offload
except (ImportError, RuntimeError, OSError):
    logging.warning("LLM: Failed to import llama_cpp (likely missing CUDA libs). LLM will not be available.")
    Llama = None

    def llama_supports_gpu_offload():
        return False


class LLMUnavailable(RuntimeError):
    """The backend cannot run at all in this environment (no llama-cpp-python)."""


class ChatBackend(Protocol):
    holds_model: bool

    def download(self) -> None:
        """Fetches the model files when they are missing (no-op for a server)."""

    def load(self) -> None:
        """Gets ready to answer; raises LLMUnavailable when the backend cannot run here."""

    def chat(self, messages, **kwargs) -> dict:
        """One chat completion, OpenAI-shaped."""

    def unload(self) -> None:
        """Frees what ``load`` took (no-op for a server)."""


class LlamaCppBackend:
    """The GGUF model in this process, on the GPU with the most free VRAM (or the CPU)."""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.llm = None
        self.device = "cpu"

    @property
    def holds_model(self) -> bool:
        return self.llm is not None

    def download(self):
        """Downloads the model file when it is missing. Does NOT load it."""
        if os.path.exists(self.model_path):
            return
        logging.info(f"LLM: Model not found at {self.model_path}. Starting automatic download...")
        from huggingface_hub import hf_hub_download

        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        hf_hub_download(
            repo_id=LLM_MODEL_REPO,
            filename=os.path.basename(self.model_path),
            local_dir=os.path.dirname(self.model_path),
            local_dir_use_symlinks=False,
        )
        logging.info("LLM: Download completed successfully.")

    def load(self):
        if Llama is None:
            logging.error("LLM: llama_cpp library is not available.")
            raise LLMUnavailable("llama-cpp-python import failed. Check logs for details (missing libcuda?).")
        self.download()

        # Gemma 12B Q4 + 8k context needs approx 10GB total
        self.device = GPUManager.get_best_gpu(needed_mb=10000, purpose="LLM (Gemma 3 12B)")
        logging.info(f"LLM: Loading on {self.device}...")
        logging.info(f"LLM: GPU Offload Supported: {llama_supports_gpu_offload()}")
        if "cuda" in self.device:
            n_gpu_layers = 99
            main_gpu = int(self.device.split(":")[-1])
        else:
            n_gpu_layers = 0  # CPU mode
            main_gpu = 0
        self.llm = Llama(
            model_path=self.model_path,
            n_gpu_layers=n_gpu_layers,
            main_gpu=main_gpu,
            n_ctx=LLM_N_CTX,
            n_batch=512,
            n_threads=LLM_THREADS,
            flash_attn=(n_gpu_layers > 0),  # Flash Attn only works with CUDA
            verbose=False,
        )
        logging.info("LLM: Ready.")

    def chat(self, messages, **kwargs) -> dict:
        if self.llm is None:
            raise RuntimeError("LLM failed to load!")
        return self.llm.create_chat_completion(messages=messages, **kwargs)

    def unload(self):
        """Releases the model from VRAM."""
        if self.llm is None:
            return
        del self.llm
        self.llm = None
        gc.collect()
        if torch and "cuda" in self.device:
            torch.cuda.empty_cache()


class ServerBackend(OpenAICompatibleClient):
    """An OpenAI-compatible server (``LLM_API_URL``): nothing is downloaded or loaded here."""

    holds_model = False

    def download(self):
        pass

    def load(self):
        logging.info(f"LLM: Using external server at {LLM_API_URL}")

    def unload(self):
        pass


def make_backend(model_path: str, mock: bool = False) -> ChatBackend:
    """The server backend when ``LLM_API_URL`` is set (never in MOCK_MODE), else the in-process model."""
    if LLM_API_URL and not mock:
        return ServerBackend(LLM_API_URL, LLM_API_MODEL, LLM_API_KEY, LLM_TIMEOUT)
    return LlamaCppBackend(model_path)
