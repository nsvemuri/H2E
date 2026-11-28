"""Apple Silicon M1 16 GB memory discipline utilities."""

from __future__ import annotations

import gc

import httpx


def release_torch_memory() -> None:
    """Force Python GC and release Apple Silicon MPS / PyTorch cached buffers."""
    gc.collect()
    try:
        import torch

        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.synchronize()
            torch.mps.empty_cache()
    except Exception:
        pass
    gc.collect()


def unload_ollama_model(model: str, base_url: str = "http://localhost:11434") -> bool:
    """Ask Ollama to unload a model immediately (keep_alive=0) to free unified memory."""
    try:
        resp = httpx.post(
            f"{base_url.rstrip('/')}/api/generate",
            json={"model": model, "prompt": "", "keep_alive": 0},
            timeout=10.0,
        )
        return resp.status_code == 200
    except Exception:
        return False
