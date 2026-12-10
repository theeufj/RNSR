"""OpenAI provider."""

from __future__ import annotations

import base64
import re

from rnsr.llm.base import LLMResponse, prompt_text
from rnsr.llm.cost import make_usage

# Reasoning families (o-series, gpt-5.x, gpt-6.x) reject sampling parameters:
# any temperature other than the default 1 fails with 400 unsupported_value,
# and seed is likewise unsupported. Verified against the API 2026-12.
_NO_SAMPLING = re.compile(r"^(gpt-[56]|o1|o3|o4)")


def _openai_usage(model: str, usage):
    if usage is None:
        return make_usage(model, 0, 0)
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0
    details = getattr(usage, "prompt_tokens_details", None)
    cached = (getattr(details, "cached_tokens", 0) or 0) if details is not None else 0
    cached = min(cached, prompt)
    return make_usage(model, prompt - cached, completion, cache_read_tokens=cached)


def _sampling_kwargs(model: str, temperature: float, seed: int | None) -> dict:
    if _NO_SAMPLING.match(model):
        return {}
    kwargs: dict = {"temperature": temperature}
    if seed is not None:
        kwargs["seed"] = seed
    return kwargs


class OpenAIClient:
    provider = "openai"

    def __init__(self, api_key: str | None = None):
        import openai

        # Retries belong to map_prompts, where every attempt is budgeted.
        self._client = openai.AsyncOpenAI(api_key=api_key, max_retries=0)

    async def list_models(self) -> set[str]:
        page = await self._client.models.list()
        return {m.id async for m in page}

    async def complete(self, prompt, *, model, system=None, max_tokens=4096,
                       temperature=0.0, seed=None):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt_text(prompt)})
        resp = await self._client.chat.completions.create(
            model=model,
            messages=messages,
            max_completion_tokens=max_tokens,
            **_sampling_kwargs(model, temperature, seed),
        )
        return LLMResponse(
            resp.choices[0].message.content or "", model,
            _openai_usage(model, resp.usage),
        )

    async def embed(self, texts, *, model):
        resp = await self._client.embeddings.create(model=model, input=texts)
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]

    async def vision(self, prompt, image_png, *, model, max_tokens=4096):
        b64 = base64.b64encode(image_png).decode()
        resp = await self._client.chat.completions.create(
            model=model,
            max_completion_tokens=max_tokens,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        return LLMResponse(
            resp.choices[0].message.content or "", model,
            _openai_usage(model, resp.usage),
        )

    async def vision_many(self, prompt, images_png, *, model, labels=None, max_tokens=4096):
        content: list[dict] = []
        for idx, img in enumerate(images_png):
            if labels and idx < len(labels) and labels[idx]:
                content.append({"type": "text", "text": str(labels[idx])})
            b64 = base64.b64encode(img).decode()
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"}})
        content.append({"type": "text", "text": prompt})
        resp = await self._client.chat.completions.create(
            model=model,
            max_completion_tokens=max_tokens,
            messages=[{"role": "user", "content": content}],
        )
        return LLMResponse(
            resp.choices[0].message.content or "", model,
            _openai_usage(model, resp.usage),
        )
