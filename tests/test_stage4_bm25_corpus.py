"""Regression tests for ADR 0004 G6: per-level BM25 indexing variant via BM25Corpus."""

from hypermem.main.stage4_hypergraph_retrieval import BM25Corpus
from rank_bm25 import BM25Okapi


def _tokenized(text: str) -> list[str]:
    return text.lower().split()


def test_pooled_mode_filters_by_type():
    docs = [
        {"id": "t1", "type": "topic", "data": {"id": "t1", "summary": "marathon topic"}},
        {"id": "e1", "type": "episode", "data": {"id": "e1", "summary": "marathon episode"}},
    ]
    corpus = [_tokenized(d["data"]["summary"]) for d in docs]
    index_data = {"indexing_mode": "pooled", "bm25": BM25Okapi(corpus), "docs": docs}

    bm25 = BM25Corpus(index_data)
    assert bool(bm25) is True

    topic_results = bm25.get_scores(_tokenized("marathon"), "topic")
    assert len(topic_results) == 1
    assert topic_results[0][0]["id"] == "t1"


def test_per_level_mode_uses_separate_indices():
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

    topic_results = bm25.get_scores(_tokenized("marathon"), "topic")
    assert len(topic_results) == 1
    assert topic_results[0][0]["id"] == "t1"

    fact_results = bm25.get_scores(_tokenized("marathon"), "fact")
    assert fact_results == []


def test_empty_index_data_is_falsy():
    assert bool(BM25Corpus({"indexing_mode": "pooled", "bm25": None, "docs": []})) is False
    assert (
        bool(BM25Corpus({"indexing_mode": "per_level", "bm25_by_type": {}, "docs_by_type": {}}))
        is False
    )
