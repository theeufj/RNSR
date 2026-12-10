"""Google Gemini provider (google-genai SDK)."""

from __future__ import annotations

from rnsr.llm.base import LLMResponse, prompt_text
from rnsr.llm.cost import make_usage


def _usage_tokens(resp) -> tuple[int, int, int]:
    meta = getattr(resp, "usage_metadata", None)
    if meta is None:
        return 0, 0, 0
    prompt = getattr(meta, "prompt_token_count", 0) or 0
    out = getattr(meta, "candidates_token_count", 0) or 0
    cached = min(getattr(meta, "cached_content_token_count", 0) or 0, prompt)
    return prompt - cached, out, cached


class GeminiClient:
    provider = "gemini"
    # Each text is a separate HTTP request; the governor must admit each one.
    embeds_individually = True

    def __init__(self, api_key: str | None = None):
        from google import genai

        self._client = genai.Client(api_key=api_key,
                                    http_options={"retry_options": {"attempts": 1}})

    async def list_models(self) -> set[str]:
        models = await self._client.aio.models.list()
        return {(m.name or "").removeprefix("models/") async for m in models}

    async def complete(self, prompt, *, model, system=None, max_tokens=4096,
                       temperature=0.0, seed=None):
        from google.genai import types

        resp = await self._client.aio.models.generate_content(
            model=model,
            contents=prompt_text(prompt),
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
            ),
        )
        i, o, cached = _usage_tokens(resp)
        return LLMResponse(resp.text or "", model,
                           make_usage(model, i, o, cache_read_tokens=cached))

    async def embed(self, texts, *, model):
        # gemini-embedding-2 is multimodal: a contents LIST is fused into ONE
        # embedding (parts of a single content), not treated as a batch — so
        # each text gets its own request, bounded-concurrent.
        import asyncio

        sem = asyncio.Semaphore(8)

        async def one(text: str) -> list[float]:
            async with sem:
                resp = await self._client.aio.models.embed_content(
                    model=model, contents=text)
                embs = resp.embeddings or []
                if not embs or embs[0].values is None:
                    raise RuntimeError("gemini embed_content returned no embedding values")
                return list(embs[0].values)

        vectors = list(await asyncio.gather(*(one(t) for t in texts)))
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"embedding count mismatch: {len(texts)} texts -> {len(vectors)} vectors")
        return vectors

    async def embed_images(self, images_png: list[bytes], *, model: str) -> list[list[float]]:
        """Multimodal page-image embeddings (gemini-embedding-2 unified space)."""
        import asyncio

        from google.genai import types

        sem = asyncio.Semaphore(8)

        async def one(png: bytes) -> list[float]:
            async with sem:
                resp = await self._client.aio.models.embed_content(
                    model=model,
                    contents=types.Part.from_bytes(data=png, mime_type="image/png"),
                )
                embs = resp.embeddings or []
                if not embs or embs[0].values is None:
                    raise RuntimeError("gemini embed_content returned no image embedding values")
                return list(embs[0].values)

        vectors = list(await asyncio.gather(*(one(b) for b in images_png)))
        if len(vectors) != len(images_png):
            raise RuntimeError(
                f"image embedding count mismatch: {len(images_png)} images -> {len(vectors)} vectors")
        return vectors

    async def vision(self, prompt, image_png, *, model, max_tokens=4096):
        from google.genai import types

        resp = await self._client.aio.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=image_png, mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(max_output_tokens=max_tokens),
        )
        i, o, cached = _usage_tokens(resp)
        return LLMResponse(resp.text or "", model,
                           make_usage(model, i, o, cache_read_tokens=cached))

    async def vision_many(self, prompt, images_png, *, model, labels=None, max_tokens=4096):
        from google.genai import types

        parts: list = []
        for idx, img in enumerate(images_png):
            if labels and idx < len(labels) and labels[idx]:
                parts.append(str(labels[idx]))
            parts.append(types.Part.from_bytes(data=img, mime_type="image/png"))
        parts.append(prompt)
        resp = await self._client.aio.models.generate_content(
            model=model,
            contents=parts,
            config=types.GenerateContentConfig(max_output_tokens=max_tokens),
        )
        i, o, cached = _usage_tokens(resp)
        return LLMResponse(resp.text or "", model,
                           make_usage(model, i, o, cache_read_tokens=cached))
