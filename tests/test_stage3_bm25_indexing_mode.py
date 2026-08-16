"""
Regression tests for build_bm25_index_for_single_conv indexing modes.

This module ensures that build_bm25_index_for_single_conv correctly handles
both pooled (single BM25 across all types) and per_level (separate indices
per hypergraph node type) indexing modes.

Key test cases:
    - test_pooled_mode_produces_single_bm25: Verify single-index pooled mode
    - test_per_level_mode_produces_separate_bm25_indices: Verify multi-index per-level mode

See also:
    hypermem.main.stage3_hypergraph_index.build_bm25_index_for_single_conv: The function under test
"""

import json
import pickle

from hypermem.main.stage3_hypergraph_index import build_bm25_index_for_single_conv
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

STEMMER = PorterStemmer()
STOP_WORDS = set(stopwords.words("english"))

_HYPERGRAPH = {
    "facts": {"f1": {"content": "The user runs marathons."}},
    "episodes": {"e1": {"subject": "Marathon training", "summary": "Training update"}},
    "topics": {"t1": {"title": "Marathon training", "summary": "Ongoing training topic"}},
}


def _write_hypergraph(tmp_path):
    data_dir = tmp_path / "hypergraphs"
    data_dir.mkdir()
    (data_dir / "hypergraph_conv_0.json").write_text(json.dumps(_HYPERGRAPH))
    return data_dir


def test_pooled_mode_produces_single_bm25(tmp_path):
    """
    Verify that pooled indexing mode creates a single BM25 index across all types.

    In pooled mode, build_bm25_index_for_single_conv() should combine all hypergraph
    nodes (facts, episodes, topics) into one corpus and build a single BM25Okapi
    index. This trades type-specific ranking for simpler retrieval logic.

    Args:
        tmp_path: Temporary directory fixture from pytest, used to create test
            hypergraph and index output directories.

    Raises:
        AssertionError: If the saved index is missing the "pooled" mode flag,
            lacks a BM25 object, or has incorrect document count (should be 3).

    Example:
        >>> success, status = build_bm25_index_for_single_conv(
        ...     conv_id=0, data_dir=data_dir, bm25_save_dir=bm25_dir,
        ...     stemmer=stemmer, stop_words=stop_words, indexing_mode="pooled"
        ... )
        >>> assert success and status == "completed"
        >>> index_data = pickle.load(open(bm25_dir / "hypergraph_bm25_index_conv_0.pkl", "rb"))
        >>> assert index_data["indexing_mode"] == "pooled"
    """
    data_dir = _write_hypergraph(tmp_path)
    bm25_dir = tmp_path / "bm25_index"
    bm25_dir.mkdir()

    success, status = build_bm25_index_for_single_conv(
        conv_id=0,
        data_dir=data_dir,
        bm25_save_dir=bm25_dir,
        stemmer=STEMMER,
        stop_words=STOP_WORDS,
        skip_existing=False,
        indexing_mode="pooled",
    )
    assert success and status == "completed"

    with open(bm25_dir / "hypergraph_bm25_index_conv_0.pkl", "rb") as f:
        index_data = pickle.load(f)

    # Pooled mode stores single index under "bm25" key, all docs in flat "docs" list
    assert index_data["indexing_mode"] == "pooled"
    assert index_data["bm25"] is not None
    assert len(index_data["docs"]) == 3


def test_per_level_mode_produces_separate_bm25_indices(tmp_path):
    """
    Verify that per_level indexing mode creates separate BM25 indices per node type.

    In per_level mode, build_bm25_index_for_single_conv() should build independent
    BM25Okapi indices for facts, episodes, and topics. This enables type-specific
    ranking strategies and retrieval optimization.

    Args:
        tmp_path: Temporary directory fixture from pytest, used to create test
            hypergraph and index output directories.

    Raises:
        AssertionError: If the saved index is missing the "per_level" mode flag,
            lacks the expected type keys in bm25_by_type, or has incorrect
            document counts per type (should be 1 of each).

    Example:
        >>> success, status = build_bm25_index_for_single_conv(
        ...     conv_id=0, data_dir=data_dir, bm25_save_dir=bm25_dir,
        ...     stemmer=stemmer, stop_words=stop_words, indexing_mode="per_level"
        ... )
        >>> assert success and status == "completed"
        >>> index_data = pickle.load(open(bm25_dir / "hypergraph_bm25_index_conv_0.pkl", "rb"))
        >>> assert index_data["indexing_mode"] == "per_level"
        >>> assert "fact" in index_data["bm25_by_type"]
    """
    data_dir = _write_hypergraph(tmp_path)
    bm25_dir = tmp_path / "bm25_index"
    bm25_dir.mkdir()

    success, status = build_bm25_index_for_single_conv(
        conv_id=0,
        data_dir=data_dir,
        bm25_save_dir=bm25_dir,
        stemmer=STEMMER,
        stop_words=STOP_WORDS,
        skip_existing=False,
        indexing_mode="per_level",
    )
    assert success and status == "completed"

    with open(bm25_dir / "hypergraph_bm25_index_conv_0.pkl", "rb") as f:
        index_data = pickle.load(f)

    # Per-level mode stores separate indices under "bm25_by_type", docs under "docs_by_type"
    assert index_data["indexing_mode"] == "per_level"
    assert set(index_data["bm25_by_type"].keys()) == {"fact", "episode", "topic"}
    assert len(index_data["docs_by_type"]["topic"]) == 1
    assert len(index_data["docs_by_type"]["episode"]) == 1
    assert len(index_data["docs_by_type"]["fact"]) == 1
