# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Relationship related operations and utils for Incremental Indexing."""

import itertools

import numpy as np
import pandas as pd

from graphrag.data_model.schemas import RELATIONSHIPS_FINAL_COLUMNS
from graphrag.graphs.compute_degree import compute_degree


def _update_and_merge_relationships(
    old_relationships: pd.DataFrame, delta_relationships: pd.DataFrame
) -> pd.DataFrame:
    """Update and merge relationships.

    Parameters
    ----------
    old_relationships : pd.DataFrame
        The old relationships.
    delta_relationships : pd.DataFrame
        The delta relationships.

    Returns
    -------
    pd.DataFrame
        The updated relationships.
    """
    # Increment the human readable id in b by the max of a
    # Ensure both columns are integers
    delta_relationships["human_readable_id"] = delta_relationships[
        "human_readable_id"
    ].astype(int)
    old_relationships["human_readable_id"] = old_relationships[
        "human_readable_id"
    ].astype(int)

    # Adjust delta_relationships IDs to be greater than any in old_relationships
    initial_id = old_relationships["human_readable_id"].max() + 1
    delta_relationships["human_readable_id"] = np.arange(
        initial_id, initial_id + len(delta_relationships)
    )

    # Merge the DataFrames without copying if possible
    merged_relationships = pd.concat(
        [old_relationships, delta_relationships], ignore_index=True
    )

    # Group by title and resolve conflicts
    aggregated = (
        merged_relationships
        .groupby(["source", "target"])
        .agg({
            "id": "first",
            "human_readable_id": "first",
            "description": lambda x: list(x.astype(str)),  # Ensure str
            # Concatenate nd.array into a single list
            "text_unit_ids": lambda x: list(itertools.chain(*x.tolist())),
            "weight": "mean",
            "combined_degree": "sum",
        })
        .reset_index()
    )

    # Force the result into a DataFrame
    final_relationships: pd.DataFrame = pd.DataFrame(aggregated)

    # Recalculate the combined_degree of the relationships on the merged graph
    final_relationships["combined_degree"] = _combined_degree(
        final_relationships, _degree_map(final_relationships)
    )

    return final_relationships.loc[
        :,
        RELATIONSHIPS_FINAL_COLUMNS,
    ]


def _update_graph_degrees(
    entities: pd.DataFrame, relationships: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recompute entity degree and relationship combined_degree on the merged graph.

    Uses the same definition as a full index run (finalize_graph): a node's
    degree is its number of distinct undirected neighbors, and an edge's
    combined_degree is the sum of its endpoints' degrees.
    """
    degree_map = _degree_map(relationships)
    entities = entities.copy()
    relationships = relationships.copy()
    entities["degree"] = entities["title"].map(degree_map).fillna(0).astype(int)
    relationships["combined_degree"] = _combined_degree(relationships, degree_map)
    return entities, relationships


def _degree_map(relationships: pd.DataFrame) -> dict[str, int]:
    """Map each node title to its undirected degree."""
    if relationships.empty:
        return {}
    degree_df = compute_degree(relationships)
    return dict(zip(degree_df["title"], degree_df["degree"], strict=True))


def _combined_degree(
    relationships: pd.DataFrame, degree_map: dict[str, int]
) -> pd.Series:
    """Sum the degrees of each relationship's source and target."""
    return (
        relationships["source"].map(degree_map).fillna(0)
        + relationships["target"].map(degree_map).fillna(0)
    ).astype(int)
