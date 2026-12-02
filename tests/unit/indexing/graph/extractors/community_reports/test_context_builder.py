# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

import graphrag.data_model.schemas as schemas
import pandas as pd
from graphrag.callbacks.noop_workflow_callbacks import NoopWorkflowCallbacks
from graphrag.index.operations.summarize_communities.graph_context.context_builder import (
    build_local_context,
)
from graphrag.index.workflows.create_community_reports import (
    _prep_claims,
    _prep_edges,
    _prep_nodes,
)
from graphrag.tokenizer.get_tokenizer import get_tokenizer


def _nodes() -> pd.DataFrame:
    return _prep_nodes(
        pd.DataFrame({
            schemas.SHORT_ID: [0, 1, 2],
            schemas.TITLE: ["ALICE", "BOB", "CAROL"],
            schemas.DESCRIPTION: ["Alice", "Bob", "Carol"],
            schemas.NODE_DEGREE: [1, 2, 1],
            schemas.COMMUNITY_ID: [0, 0, 0],
            schemas.COMMUNITY_LEVEL: [0, 0, 0],
        })
    )


def _edges() -> pd.DataFrame:
    return _prep_edges(
        pd.DataFrame({
            schemas.SHORT_ID: [0, 1],
            schemas.EDGE_SOURCE: ["ALICE", "BOB"],
            schemas.EDGE_TARGET: ["BOB", "CAROL"],
            schemas.DESCRIPTION: ["Alice knows Bob", "Bob knows Carol"],
            schemas.EDGE_DEGREE: [3, 3],
        })
    )


def _claims() -> pd.DataFrame:
    return _prep_claims(
        pd.DataFrame({
            schemas.SHORT_ID: [0, 1, 2],
            schemas.CLAIM_SUBJECT: ["ALICE", "ALICE", "BOB"],
            schemas.TYPE: ["FRAUD", "BRIBERY", "THEFT"],
            schemas.CLAIM_STATUS: ["TRUE", "SUSPECTED", "FALSE"],
            schemas.DESCRIPTION: [
                "Alice committed fraud",
                "Alice paid a bribe",
                "Bob stole a car",
            ],
        })
    )


def test_build_local_context_includes_claims():
    context = build_local_context(
        _nodes(),
        _edges(),
        _claims(),
        get_tokenizer(),
        NoopWorkflowCallbacks(),
        max_context_tokens=16_000,
    )

    assert len(context) == 1
    context_string = context.iloc[0][schemas.CONTEXT_STRING]
    assert "-----Claims-----" in context_string
    assert "Alice committed fraud" in context_string
    assert "Alice paid a bribe" in context_string
    assert "Bob stole a car" in context_string
    # one context record per node, even when a node has several claims
    assert len(context.iloc[0][schemas.ALL_CONTEXT]) == 3


def test_build_local_context_without_claims():
    context = build_local_context(
        _nodes(),
        _edges(),
        None,
        get_tokenizer(),
        NoopWorkflowCallbacks(),
        max_context_tokens=16_000,
    )

    context_string = context.iloc[0][schemas.CONTEXT_STRING]
    assert "-----Claims-----" not in context_string
    assert "Alice knows Bob" in context_string
    assert "Bob knows Carol" in context_string
