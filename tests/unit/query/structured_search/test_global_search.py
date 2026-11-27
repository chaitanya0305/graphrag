# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for the global search map step."""

import json

from graphrag.query.context_builder.builders import (
    ContextBuilderResult,
    GlobalContextBuilder,
)
from graphrag.query.structured_search.global_search.search import GlobalSearch
from graphrag_llm.completion import create_completion
from graphrag_llm.config import LLMProviderType, ModelConfig

MAP_RESPONSE = json.dumps({
    "points": [{"description": "Acme builds rockets [Data: Reports (1)]", "score": 80}]
})


class _SingleBatchContext(GlobalContextBuilder):
    async def build_context(self, query, conversation_history=None, **kwargs):
        return ContextBuilderResult(
            context_chunks=["id|title|content\n1|Acme|Acme builds rockets"],
            context_records={},
        )


def _create_search(**kwargs) -> GlobalSearch:
    model = create_completion(
        ModelConfig(
            type=LLMProviderType.MockLLM,
            model_provider="openai",
            model="gpt-4o",
            mock_responses=[MAP_RESPONSE],
        )
    )
    return GlobalSearch(model=model, context_builder=_SingleBatchContext(), **kwargs)


async def test_map_step_with_json_mode():
    search = _create_search(json_mode=True)

    result = await search.search("What does Acme build?")

    assert result.map_responses[0].response == [
        {"answer": "Acme builds rockets [Data: Reports (1)]", "score": 80}
    ]


async def test_map_step_without_json_mode():
    search = _create_search(json_mode=False)

    result = await search.search("What does Acme build?")

    assert result.map_responses[0].response == [
        {"answer": "Acme builds rockets [Data: Reports (1)]", "score": 80}
    ]
