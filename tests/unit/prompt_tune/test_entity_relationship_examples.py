# Copyright (C) 2025 Microsoft
# Licensed under the MIT License

"""Unit tests for generate_entity_relationship_examples."""

import asyncio
from types import SimpleNamespace
from typing import Any

from graphrag.prompt_tune.generator.entity_relationship import (
    generate_entity_relationship_examples,
)


class RecordingModel:
    """Record the messages of every call and answer the last user message."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []

    async def completion_async(self, messages: list[dict[str, Any]], **_: Any):
        self.calls.append(list(messages))
        await asyncio.sleep(0)
        last = messages[-1]["content"]
        doc = last[last.index("DOC-") :][:5]
        return SimpleNamespace(content=f"example for {doc}")


async def test_each_example_uses_only_its_own_document():
    model = RecordingModel()
    docs = [f"Text about DOC-{i} and its people." for i in range(1, 4)]

    examples = await generate_entity_relationship_examples(
        model,  # type: ignore[arg-type]
        persona="You are an expert.",
        entity_types=["person"],
        docs=docs,
        language="English",
    )

    assert examples == ["example for DOC-1", "example for DOC-2", "example for DOC-3"]
    for call, doc_number in zip(model.calls, range(1, 4), strict=True):
        assert [m["role"] for m in call] == ["system", "user"]
        assert call[0]["content"] == "You are an expert."
        assert f"DOC-{doc_number}" in call[1]["content"]
