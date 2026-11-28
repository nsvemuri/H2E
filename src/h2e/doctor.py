"""System & local dependency verification (`h2e doctor`)."""

from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import dataclass

import httpx

from h2e.models import H2EConfig


@dataclass
class CheckItem:
    name: str
    ok: bool
    detail: str
    required: bool = True


def run_doctor(cfg: H2EConfig) -> list[CheckItem]:
    checks: list[CheckItem] = []

    # 1. Python & Hardware
    checks.append(
        CheckItem(
            name="Python & Platform",
            ok=True,
            detail=f"Python {platform.python_version()} on {platform.machine()} ({platform.system()})",
        )
    )

    # 2. Ollama & local model
    ollama_ok = False
    ollama_detail = "Ollama server not reachable at " + cfg.translation.ollama_base_url
    try:
        resp = httpx.get(f"{cfg.translation.ollama_base_url.rstrip('/')}/api/tags", timeout=3.0)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            target = cfg.translation.local_model
            has_model = any(m == target or m.startswith(f"{target}:") for m in models)
            ollama_ok = has_model
            if has_model:
                ollama_detail = f"Running; model '{target}' available ({len(models)} total)"
            else:
                ollama_detail = (
                    f"Running, but '{target}' not pulled. Run: ollama pull {target} "
                    f"(found: {', '.join(models) or 'none'})"
                )
    except Exception as exc:
        ollama_detail = f"Unreachable ({exc}). Start Ollama or run `ollama serve`."
    checks.append(CheckItem("Ollama Local LLM", ollama_ok, ollama_detail))

    # 3. Tesseract + Hindi/Sanskrit tessdata
    tess_bin = shutil.which("tesseract")
    if tess_bin:
        out = subprocess.run(
            [tess_bin, "--list-langs"], capture_output=True, text=True, check=False
        )
        langs = {line.strip() for line in out.stdout.splitlines() if line.strip()}
        has_hin = "hin" in langs
        has_san = "san" in langs
        checks.append(
            CheckItem(
                name="Tesseract OCR (hin/san)",
                ok=has_hin,
                detail=(
                    f"Found at {tess_bin}; hin={'yes' if has_hin else 'NO'}, "
                    f"san={'yes' if has_san else 'no (optional)'}"
                ),
            )
        )
    else:
        checks.append(
            CheckItem(
                name="Tesseract OCR (hin/san)",
                ok=False,
                detail="tesseract not found. Install via: brew install tesseract tesseract-lang",
            )
        )

    # 4. Surya OCR & PyTorch MPS
    try:
        import surya  # noqa: F401
        import torch

        mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        checks.append(
            CheckItem(
                name="Surya OCR + PyTorch MPS",
                ok=True,
                detail=f"Installed; Apple MPS acceleration={'enabled' if mps else 'CPU only'}",
                required=False,
            )
        )
    except Exception:
        checks.append(
            CheckItem(
                name="Surya OCR + PyTorch MPS",
                ok=False,
                detail="Optional extra not installed. Run: uv sync --extra ocr (Tesseract fallback active)",
                required=False,
            )
        )

    # 5. LaMa inpainting (TorchScript big-lama.pt via PyTorch)
    from pathlib import Path as _Path

    lama_cache = _Path.home() / ".cache" / "h2e" / "big-lama.pt"
    try:
        import torch  # noqa: F401

        if lama_cache.exists():
            detail = f"Ready (PyTorch + cached {lama_cache})"
        else:
            detail = "PyTorch available; big-lama.pt downloads on first textured diagram (OpenCV Telea active for uniform backgrounds)"
        checks.append(CheckItem(name="LaMa Inpainting", ok=True, detail=detail, required=False))
    except Exception:
        checks.append(
            CheckItem(
                name="LaMa Inpainting",
                ok=False,
                detail="Optional PyTorch not installed. OpenCV Telea/NS inpainting active (uv sync --extra inpaint)",
                required=False,
            )
        )

    # 6. Typst compiler
    typst_bin = shutil.which("typst")
    if typst_bin:
        ver = subprocess.run([typst_bin, "--version"], capture_output=True, text=True, check=False)
        checks.append(
            CheckItem(
                name="Typst PDF Compiler",
                ok=True,
                detail=f"{ver.stdout.strip()} ({typst_bin})",
            )
        )
    else:
        checks.append(
            CheckItem(
                name="Typst PDF Compiler",
                ok=False,
                detail="typst not found. Install via: brew install typst",
            )
        )

    # 7. Devanagari & Serif Fonts
    if typst_bin:
        font_out = subprocess.run([typst_bin, "fonts"], capture_output=True, text=True, check=False)
        available = {line.strip() for line in font_out.stdout.splitlines() if line.strip()}
        body_match = [f for f in cfg.pdf.body_font if f in available]
        deva_match = [f for f in cfg.pdf.devanagari_font if f in available]
        checks.append(
            CheckItem(
                name="Book Fonts (Serif + Devanagari)",
                ok=bool(body_match and deva_match),
                detail=(
                    f"Serif: {', '.join(body_match) or 'MISSING'}; "
                    f"Devanagari: {', '.join(deva_match) or 'MISSING'}"
                ),
            )
        )
    else:
        checks.append(
            CheckItem(
                name="Book Fonts (Serif + Devanagari)",
                ok=False,
                detail="Cannot query fonts until typst is installed",
                required=False,
            )
        )

    return checks
