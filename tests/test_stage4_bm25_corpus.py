"""
Regression tests for BM25Corpus pooled and per-level index retrieval.

This module ensures that BM25Corpus correctly wraps both pooled and per-level
BM25 indices and filters results by node type during retrieval.

Key test cases:
    - test_pooled_mode_filters_by_type: Verify pooled index with type filtering
    - test_per_level_mode_uses_separate_indices: Verify separate indices per type
    - test_empty_index_data_is_falsy: Verify boolean behavior on empty indices

See also:
    hypermem.main.stage4_hypergraph_retrieval.BM25Corpus: The class under test
"""

from hypermem.main.stage4_hypergraph_retrieval import BM25Corpus
from rank_bm25 import BM25Okapi


def _tokenized(text: str) -> list[str]:
    return text.lower().split()


def test_pooled_mode_filters_by_type():
    """
    Verify that BM25Corpus filters pooled index results by requested type.

    In pooled mode, a single BM25Okapi index contains all nodes mixed together.
    When get_scores() is called with a type filter, BM25Corpus should return
    only the results matching that type, even though they came from the same index.

    Args:
        None - creates a BM25Corpus instance with pooled mode index data.

    Raises:
        AssertionError: If get_scores() returns documents of incorrect types,
            or if the returned count does not match the filtered set.

    Example:
        >>> docs = [
        ...     {"id": "t1", "type": "topic", "data": {"id": "t1", "summary": "text"}},
        ...     {"id": "e1", "type": "episode", "data": {"id": "e1", "summary": "text"}},
        ... ]
        >>> corpus = [_tokenized(d["data"]["summary"]) for d in docs]
        >>> index_data = {"indexing_mode": "pooled", "bm25": BM25Okapi(corpus), "docs": docs}
        >>> bm25 = BM25Corpus(index_data)
        >>> results = bm25.get_scores(_tokenized("text"), "topic")
        >>> assert len(results) == 1 and results[0][0]["type"] == "topic"
    """
    docs = [
        {"id": "t1", "type": "topic", "data": {"id": "t1", "summary": "marathon topic"}},
        {"id": "e1", "type": "episode", "data": {"id": "e1", "summary": "marathon episode"}},
    ]
    corpus = [_tokenized(d["data"]["summary"]) for d in docs]
    index_data = {"indexing_mode": "pooled", "bm25": BM25Okapi(corpus), "docs": docs}

    bm25 = BM25Corpus(index_data)
    assert bool(bm25) is True

    # Pooled mode filters pooled results by matching type against docs list
    topic_results = bm25.get_scores(_tokenized("marathon"), "topic")
    assert len(topic_results) == 1
    assert topic_results[0][0]["id"] == "t1"


def test_per_level_mode_uses_separate_indices():
    """
    Verify that BM25Corpus uses separate indices per type in per-level mode.

    In per-level mode, each node type has its own BM25Okapi index. When get_scores()
    is called with a type, BM25Corpus should query only that type's index.
    Requesting a type with no documents should return an empty list.

    Args:
        None - creates a BM25Corpus instance with per-level mode index data.

    Raises:
        AssertionError: If get_scores() queries the wrong index, returns wrong
            type documents, or does not handle missing types gracefully.

    Example:
        >>> topic_docs = [{"id": "t1", "type": "topic", "data": {"id": "t1", "summary": "text"}}]
        >>> episode_docs = [{"id": "e1", "type": "episode", "data": {"id": "e1", "summary": "text"}}]
        >>> index_data = {
        ...     "indexing_mode": "per_level",
        ...     "bm25_by_type": {
        ...         "topic": BM25Okapi([_tokenized(d["data"]["summary"]) for d in topic_docs]),
        ...         "episode": BM25Okapi([_tokenized(d["data"]["summary"]) for d in episode_docs]),
        ...     },
        ...     "docs_by_type": {"topic": topic_docs, "episode": episode_docs}
        ... }
        >>> bm25 = BM25Corpus(index_data)
        >>> results = bm25.get_scores(_tokenized("text"), "fact")
        >>> assert results == []  # No fact index exists
    """
    topic_docs = [{"id": "t1", "type": "topic", "data": {"id": "t1", "summary": "marathon topic"}}]
    episode_docs = [
        {"id": "e1", "type": "episode", "data": {"id": "e1", "summary": "marathon episode"}}
    ]
    index_data = {
        "indexing_mode": "per_level",
        "bm25_by_type": {
            "topic": BM25Okapi([_tokenized(d["data"]["summary"]) for d in topic_docs]),
            "episode": BM25Okapi([_tokenized(d["data"]["summary"]) for d in episode_docs]),
        },
        "docs_by_type": {"topic": topic_docs, "episode": episode_docs},
    }

    bm25 = BM25Corpus(index_data)
    assert bool(bm25) is True

    # Per-level mode queries the index for the requested type only
    topic_results = bm25.get_scores(_tokenized("marathon"), "topic")
    assert len(topic_results) == 1
    assert topic_results[0][0]["id"] == "t1"

    # Missing type returns empty list (no index exists for "fact")
    fact_results = bm25.get_scores(_tokenized("marathon"), "fact")
    assert fact_results == []


def test_empty_index_data_is_falsy():
    """
    Verify that BM25Corpus with empty index data evaluates to False.

    An empty or uninitialized BM25Corpus should return False when converted
    to a boolean, allowing callers to detect missing or failed index loading.

    Args:
        None - creates BM25Corpus instances with empty index data.

    Raises:
        AssertionError: If an empty BM25Corpus evaluates to True instead of False.

    Example:
        >>> empty_pooled = BM25Corpus({"indexing_mode": "pooled", "bm25": None, "docs": []})
        >>> assert bool(empty_pooled) is False
        >>> empty_per_level = BM25Corpus({"indexing_mode": "per_level", "bm25_by_type": {}, "docs_by_type": {}})
        >>> assert bool(empty_per_level) is False
    """
    # Empty pooled index (no bm25 object or no docs)
    assert bool(BM25Corpus({"indexing_mode": "pooled", "bm25": None, "docs": []})) is False
    # Empty per-level index (no indices or no docs for any type)
    assert (
        bool(BM25Corpus({"indexing_mode": "per_level", "bm25_by_type": {}, "docs_by_type": {}}))
        is False
    )
