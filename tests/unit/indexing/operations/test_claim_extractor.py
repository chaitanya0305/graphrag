# Copyright (C) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for ClaimExtractor response handling and claim tuple parsing."""

from graphrag.index.operations.extract_covariates.claim_extractor import (
    ClaimExtractor,
)
from graphrag.prompts.index.extract_claims import EXTRACT_CLAIMS_PROMPT
from graphrag_llm.completion import create_completion
from graphrag_llm.config import LLMProviderType, ModelConfig

FIRST_RESPONSE = (
    "(COMPANY A<|>GOVERNMENT AGENCY B<|>ANTI-COMPETITIVE PRACTICES<|>TRUE"
    "<|>2022-01-10T00:00:00<|>2022-01-10T00:00:00"
    "<|>Company A was fined for bid rigging<|>quote one)\n<|COMPLETE|>"
)
GLEANING_RESPONSE = (
    "(PERSON C<|>NONE<|>CORRUPTION<|>SUSPECTED"
    "<|>2015-01-01T00:00:00<|>2015-12-30T00:00:00"
    "<|>Person C was suspected of corruption<|>quote two)\n<|COMPLETE|>"
)


def _extractor(responses: list[str], max_gleanings: int) -> ClaimExtractor:
    model = create_completion(
        ModelConfig(
            type=LLMProviderType.MockLLM,
            model_provider="openai",
            model="gpt-4o",
            mock_responses=responses,  # type: ignore
        )
    )
    return ClaimExtractor(
        model=model,
        extraction_prompt=EXTRACT_CLAIMS_PROMPT,
        max_gleanings=max_gleanings,
    )


async def _extract(extractor: ClaimExtractor) -> list[dict]:
    result = await extractor(
        texts=["some text"],
        entity_spec="organization, person",
        resolved_entities={},
        claim_description="red flags",
    )
    return result.output


async def test_claims_from_gleaning_are_kept():
    claims = await _extract(_extractor([FIRST_RESPONSE, GLEANING_RESPONSE], 1))

    assert [c["subject_id"] for c in claims] == ["COMPANY A", "PERSON C"]
    gleaned = claims[1]
    assert gleaned["object_id"] == "NONE"
    assert gleaned["type"] == "CORRUPTION"
    assert gleaned["status"] == "SUSPECTED"
    assert gleaned["description"] == "Person C was suspected of corruption"
    assert gleaned["source_text"] == "quote two"


async def test_empty_gleaning_adds_no_claims():
    claims = await _extract(_extractor([FIRST_RESPONSE, "<|COMPLETE|>"], 1))

    assert [c["subject_id"] for c in claims] == ["COMPANY A"]


async def test_response_without_claims_yields_no_claims():
    claims = await _extract(_extractor(["<|COMPLETE|>"], 0))

    assert claims == []
