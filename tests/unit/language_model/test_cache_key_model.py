# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Cache keys must change when the configured model or call_args change."""

import asyncio
from typing import Any

import litellm
import pytest
from graphrag_cache.memory_cache import MemoryCache
from graphrag_llm.completion import create_completion
from graphrag_llm.config import ModelConfig
from graphrag_llm.embedding import create_embedding


async def _fake_acompletion(**kwargs: Any) -> litellm.ModelResponse:  # noqa: RUF029
    content = f"{kwargs['model']} temperature={kwargs.get('temperature')}"
    return litellm.ModelResponse(
        model=kwargs["model"],
        choices=[{"message": {"role": "assistant", "content": content}}],
    )


async def _fake_aembedding(**kwargs: Any) -> litellm.EmbeddingResponse:  # noqa: RUF029
    dimensions = 3 if kwargs["model"].endswith("small") else 5
    return litellm.EmbeddingResponse(
        model=kwargs["model"],
        data=[
            {"object": "embedding", "index": i, "embedding": [0.1] * dimensions}
            for i, _ in enumerate(kwargs["input"])
        ],
    )


@pytest.fixture(autouse=True)
def _fake_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "acompletion", _fake_acompletion)
    monkeypatch.setattr(litellm, "aembedding", _fake_aembedding)


def _complete(cache: MemoryCache, model: str, call_args: dict[str, Any]) -> str:
    llm = create_completion(
        ModelConfig(
            model_provider="openai", model=model, api_key="key", call_args=call_args
        ),
        cache=cache,
    )
    response = asyncio.run(
        llm.completion_async(messages=[{"role": "user", "content": "hello"}])
    )
    return response.content  # type: ignore


def test_completion_cache_key_includes_model() -> None:
    cache = MemoryCache()
    assert _complete(cache, "gpt-4.1", {}) == "openai/gpt-4.1 temperature=None"
    assert _complete(cache, "gpt-4o", {}) == "openai/gpt-4o temperature=None"
    # same model again is still served from the cache
    assert _complete(cache, "gpt-4.1", {}) == "openai/gpt-4.1 temperature=None"


def test_completion_cache_key_includes_call_args() -> None:
    cache = MemoryCache()
    assert _complete(cache, "gpt-4o", {"temperature": 0}) == (
        "openai/gpt-4o temperature=0"
    )
    assert _complete(cache, "gpt-4o", {"temperature": 1}) == (
        "openai/gpt-4o temperature=1"
    )


def test_embedding_cache_key_includes_model() -> None:
    cache = MemoryCache()
    dimensions = []
    for model in ["text-embedding-3-small", "text-embedding-3-large"]:
        embedder = create_embedding(
            ModelConfig(model_provider="openai", model=model, api_key="key"),
            cache=cache,
        )
        response = asyncio.run(embedder.embedding_async(input=["hello"]))
        dimensions.append(len(response.first_embedding))
    assert dimensions == [3, 5]
