# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for the basic search context builder."""

from typing import Any

from graphrag.data_model.text_unit import TextUnit
from graphrag.query.structured_search.basic_search.basic_context import (
    BasicSearchContext,
)
from graphrag_llm.config import LLMProviderType, ModelConfig
from graphrag_llm.embedding import create_embedding
from graphrag_llm.tokenizer import Tokenizer
from graphrag_vectors import (
    TextEmbedder,
    VectorStore,
    VectorStoreDocument,
    VectorStoreSearchResult,
)

embedding_model = create_embedding(
    ModelConfig(
        type=LLMProviderType.MockLLM,
        model_provider="openai",
        model="text-embedding-3-small",
        mock_responses=[1.0, 1.0, 1.0],
    )
)


class WordTokenizer(Tokenizer):
    """One token per whitespace separated word."""

    def __init__(self, **kwargs: Any) -> None:
        pass

    def encode(self, text: str) -> list[int]:
        return [0] * len(text.split())

    def decode(self, tokens: list[int]) -> str:
        return ""


class RankedVectorStore(VectorStore):
    """Return the stored ids in the given order, best match first."""

    def __init__(self, ranked_ids: list[str]) -> None:
        super().__init__(index_name="mock")
        self.ranked_ids = ranked_ids

    def connect(self, **kwargs: Any) -> None:
        raise NotImplementedError

    def create_index(self) -> None:
        raise NotImplementedError

    def load_documents(self, documents: list[VectorStoreDocument]) -> None:
        raise NotImplementedError

    def insert(self, document: VectorStoreDocument) -> None:
        raise NotImplementedError

    def similarity_search_by_vector(
        self,
        query_embedding: list[float],
        k: int = 10,
        select: list[str] | None = None,
        filters: Any = None,
        include_vectors: bool = True,
    ) -> list[VectorStoreSearchResult]:
        return [
            VectorStoreSearchResult(
                document=VectorStoreDocument(id=id, vector=None),
                score=1.0 - rank / 100,
            )
            for rank, id in enumerate(self.ranked_ids[:k])
        ]

    def similarity_search_by_text(
        self,
        text: str,
        text_embedder: TextEmbedder,
        k: int = 10,
        select: list[str] | None = None,
        filters: Any = None,
        include_vectors: bool = True,
    ) -> list[VectorStoreSearchResult]:
        return self.similarity_search_by_vector(text_embedder(text), k=k)

    def search_by_id(
        self, id: str, select: list[str] | None = None, include_vectors: bool = True
    ) -> VectorStoreDocument:
        raise NotImplementedError

    def count(self) -> int:
        return len(self.ranked_ids)

    def remove(self, ids: list[str]) -> None:
        raise NotImplementedError

    def update(self, document: VectorStoreDocument) -> None:
        raise NotImplementedError


def _text_units(count: int) -> list[TextUnit]:
    return [
        TextUnit(id=f"unit-{i}", short_id=str(i), text=" ".join([f"w{i}"] * 10))
        for i in range(count)
    ]


def test_build_context_keeps_most_similar_units_when_truncating():
    # unit-4 is the best match but comes last in the text unit list.
    context_builder = BasicSearchContext(
        text_embedder=embedding_model,
        text_unit_embeddings=RankedVectorStore([
            "unit-4",
            "unit-3",
            "unit-2",
            "unit-1",
            "unit-0",
        ]),
        text_units=_text_units(5),
        tokenizer=WordTokenizer(),
    )

    # room for the header and two units only
    result = context_builder.build_context(query="question", k=5, max_context_tokens=25)

    assert result.context_records["sources"]["id"].tolist() == ["4", "3"]


def test_build_context_orders_units_by_similarity():
    context_builder = BasicSearchContext(
        text_embedder=embedding_model,
        text_unit_embeddings=RankedVectorStore(["unit-2", "unit-0", "unit-1"]),
        text_units=_text_units(5),
        tokenizer=WordTokenizer(),
    )

    result = context_builder.build_context(query="question", k=3)

    assert result.context_records["sources"]["id"].tolist() == ["2", "0", "1"]
