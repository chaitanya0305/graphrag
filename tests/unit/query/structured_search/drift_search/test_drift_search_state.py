# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for DRIFT search query state handling."""

import json
from types import SimpleNamespace
from typing import Any

import pandas as pd
from graphrag.config.models.drift_search_config import DRIFTSearchConfig
from graphrag.query.context_builder.builders import ContextBuilderResult
from graphrag.query.structured_search.drift_search.action import DriftAction
from graphrag.query.structured_search.drift_search.primer import PrimerResponse
from graphrag.query.structured_search.drift_search.search import DRIFTSearch
from graphrag.query.structured_search.drift_search.state import QueryState
from graphrag.tokenizer.get_tokenizer import get_tokenizer

QUERIES = ["Who is Alice?", "What is Project Zephyr?"]


async def _stream(text: str):  # noqa: RUF029
    yield SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text))]
    )


class _FakeModel:
    """Answers primer, local search and reduce calls without a real model."""

    def __init__(self) -> None:
        self.tokenizer = get_tokenizer()
        self.primer_queries: list[str] = []
        self.reduce_prompts: list[str] = []

    async def completion_async(
        self, messages: Any, stream: bool = False, response_format: Any = None, **_
    ):
        if response_format is PrimerResponse:
            query = next(q for q in QUERIES if q in messages)
            self.primer_queries.append(query)
            response = PrimerResponse(
                intermediate_answer=f"primer answer about {query}",
                score=80,
                follow_up_queries=[f"follow-up {i} for {query}" for i in range(2)],
            )
            return SimpleNamespace(
                formatted_response=response, content=response.model_dump_json()
            )
        system, user = messages[0]["content"], messages[1]["content"]
        if user.startswith("follow-up"):
            return _stream(
                json.dumps({
                    "response": f"answer to [{user}]",
                    "score": 50,
                    "follow_up_queries": [],
                })
            )
        self.reduce_prompts.append(system)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="final"))]
        )


class _FakeLocalContext:
    def build_context(self, query: str, **_) -> ContextBuilderResult:
        return ContextBuilderResult(
            context_chunks=f"ctx for {query}", context_records={}
        )


class _FakeDriftContext:
    def __init__(self) -> None:
        self.config = DRIFTSearchConfig(n_depth=1, drift_k_followups=2, primer_folds=1)
        self.local_system_prompt = (
            "{context_data}{response_type}{global_query}{followups}"
        )
        self.reduce_system_prompt = "{context_data} {response_type}"
        self.response_type = "multiple paragraphs"
        self.local_mixed_context = _FakeLocalContext()

    async def build_context(self, query: str, **_):
        reports = pd.DataFrame([
            {"short_id": "1", "community_id": "1", "full_content": f"report {query}"}
        ])
        return reports, {"llm_calls": 0, "prompt_tokens": 0, "output_tokens": 0}


def _engine(model: _FakeModel, query_state: QueryState | None = None) -> DRIFTSearch:
    return DRIFTSearch(
        model=model,  # type: ignore[arg-type]
        context_builder=_FakeDriftContext(),  # type: ignore[arg-type]
        query_state=query_state,
    )


async def test_reused_engine_does_not_answer_from_previous_query():
    model = _FakeModel()
    engine = _engine(model)

    await engine.search(QUERIES[0])
    await engine.search(QUERIES[1])

    # the second query is primed on its own and reduced over its own answers
    assert model.primer_queries == QUERIES
    assert QUERIES[0] not in model.reduce_prompts[-1]
    assert QUERIES[1] in model.reduce_prompts[-1]


async def test_state_for_the_same_query_is_continued():
    model = _FakeModel()
    state = QueryState()
    root = DriftAction(query=QUERIES[0], answer="earlier answer")
    state.add_action(root)
    state.add_all_follow_ups(root, [f"follow-up 0 for {QUERIES[0]}"])
    engine = _engine(model, query_state=state)

    await engine.search(QUERIES[0])

    assert model.primer_queries == []
    assert engine.query_state is state
    assert "earlier answer" in model.reduce_prompts[-1]
