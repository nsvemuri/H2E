"""Unified local Ollama + budget-capped cloud LiteLLM client."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

import httpx

from h2e.memory import unload_ollama_model
from h2e.models import TranslationConfig
from h2e.state import BudgetExceededError, ProjectState


@dataclass
class LlmResponse:
    text: str
    tier: str  # local | cloud
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0


def _estimate_tokens(text: str) -> int:
    # Conservative token estimate covering Devanagari (often ~1.5-2 chars/token)
    return max(1, int(len(text) / 2.2))


def _estimate_cloud_cost(model: str, prompt_tokens: int, expected_completion_tokens: int) -> float:
    """Conservative upfront cost estimate before calling LiteLLM."""
    try:
        import litellm

        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=expected_completion_tokens,
        )
        return float(prompt_cost + completion_cost)
    except Exception:
        # Safe fallback estimate: ~$1.50/M input, ~$6.00/M output
        return (prompt_tokens * 1.5 + expected_completion_tokens * 6.0) / 1_000_000.0


class HybridLlmClient:
    """Routes text and multimodal calls to local Ollama or budget-guarded LiteLLM."""

    def __init__(self, cfg: TranslationConfig, state: ProjectState | None = None) -> None:
        self.cfg = cfg
        self.state = state

    def is_ollama_available(self) -> bool:
        try:
            resp = httpx.get(f"{self.cfg.ollama_base_url.rstrip('/')}/api/tags", timeout=3.0)
            return resp.status_code == 200
        except Exception:
            return False

    def unload_local(self) -> bool:
        return unload_ollama_model(self.cfg.local_model, self.cfg.ollama_base_url)

    def chat_local(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        stage: str,
        item_key: str,
        image_path: Path | None = None,
        temperature: float | None = None,
        model_override: str | None = None,
    ) -> LlmResponse:
        model = model_override or self.cfg.local_model
        user_msg: dict[str, object] = {"role": "user", "content": user_prompt}
        if image_path is not None:
            encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
            user_msg["images"] = [encoded]

        options: dict[str, object] = {
            "temperature": self.cfg.local_temperature if temperature is None else temperature,
        }
        # Cap generation so a rambling reply cannot run until the HTTP timeout.
        # Translation length tracks the source; OCR crops stay short.
        source_chars = len(user_prompt)
        options["num_predict"] = min(1536, max(384, source_chars // 2))
        payload = {
            "model": model,
            "stream": False,
            "keep_alive": "30m",
            "options": options,
            "messages": [
                {"role": "system", "content": system_prompt},
                user_msg,
            ],
        }
        # Older project configs saved a 180s timeout, which gemma3:12b on an M1
        # exceeds while loading or translating a long passage. Never wait less than 10 minutes.
        read_timeout = max(float(self.cfg.ollama_timeout_seconds), 600.0)
        resp = httpx.post(
            f"{self.cfg.ollama_base_url.rstrip('/')}/api/chat",
            json=payload,
            timeout=httpx.Timeout(connect=30.0, read=read_timeout, write=60.0, pool=30.0),
        )
        resp.raise_for_status()
        data = resp.json()
        content = (data.get("message") or {}).get("content", "").strip()
        prompt_tokens = int(data.get("prompt_eval_count") or _estimate_tokens(system_prompt + user_prompt))
        completion_tokens = int(data.get("eval_count") or _estimate_tokens(content))

        result = LlmResponse(
            text=content,
            tier="local",
            provider="ollama",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=0.0,
        )
        if self.state:
            self.state.record_usage(
                stage=stage,
                item_key=item_key,
                tier="local",
                provider="ollama",
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=0.0,
            )
        return result

    def chat_cloud(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        stage: str,
        item_key: str,
        image_path: Path | None = None,
        model_override: str | None = None,
        temperature: float | None = None,
        notes: str = "",
    ) -> LlmResponse:
        if not self.cfg.cloud_enabled:
            raise BudgetExceededError("Cloud escalation is disabled in configuration.")

        model = model_override or self.cfg.cloud_model
        est_in = _estimate_tokens(system_prompt + user_prompt) + (500 if image_path else 0)
        est_out = max(256, int(est_in * 0.9))
        est_cost = _estimate_cloud_cost(model, est_in, est_out)

        if self.state and not self.state.can_spend(est_cost, self.cfg.max_budget_usd):
            spent = self.state.total_cloud_spend()
            raise BudgetExceededError(
                f"Estimated call cost ${est_cost:.4f} would exceed budget cap "
                f"${self.cfg.max_budget_usd:.2f} (already spent ${spent:.4f})."
            )

        import litellm

        if image_path is not None:
            b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
            mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
            user_content: object = [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ]
        else:
            user_content = user_prompt

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        response = litellm.completion(
            model=model,
            messages=messages,
            temperature=self.cfg.cloud_temperature if temperature is None else temperature,
        )
        text = (response.choices[0].message.content or "").strip()
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", est_in) or est_in)
        completion_tokens = int(getattr(usage, "completion_tokens", _estimate_tokens(text)) or 0)
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        cached_tokens = int(getattr(prompt_details, "cached_tokens", 0) or 0)

        try:
            actual_cost = float(litellm.completion_cost(completion_response=response))
        except Exception:
            actual_cost = _estimate_cloud_cost(model, prompt_tokens, completion_tokens)

        result = LlmResponse(
            text=text,
            tier="cloud",
            provider=model.split("/")[0] if "/" in model else "litellm",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            cost_usd=actual_cost,
        )
        if self.state:
            self.state.record_usage(
                stage=stage,
                item_key=item_key,
                tier="cloud",
                provider=result.provider,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                cost_usd=actual_cost,
                notes=notes,
            )
        return result
