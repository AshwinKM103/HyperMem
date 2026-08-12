"""Regression test for ADR 0004 G5: episode reranking must use the short `summary`
field, not the long `episode_description`, per paper §4.5's token-efficiency claim."""

from pathlib import Path


def test_no_rerank_call_site_uses_episode_description():
    source = (
        Path(__file__).resolve().parent.parent
        / "hypermem"
        / "main"
        / "stage4_hypergraph_retrieval.py"
    )
    text = source.read_text()
    assert 'text_field="episode_description"' not in text


def test_episode_and_topic_rerank_use_summary_field():
    source = (
        Path(__file__).resolve().parent.parent
        / "hypermem"
        / "main"
        / "stage4_hypergraph_retrieval.py"
    )
    text = source.read_text()
    assert text.count('text_field="summary"') >= 2
