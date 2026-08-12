"""Regression tests for ADR 0004 G7: config defaults matching the paper."""

from hypermem.config import ExperimentConfig


def test_retrieval_top_k_defaults_match_paper():
    assert ExperimentConfig.retrieval_config["topic_top_k"] == 10
    assert ExperimentConfig.retrieval_config["episode_top_k"] == 10
    assert ExperimentConfig.retrieval_config["fact_top_k"] == 30


def test_reranker_enabled_by_default():
    assert ExperimentConfig.use_reranker is True


def test_pooling_weight_unchanged():
    assert ExperimentConfig.node_emb_update_weight == 0.5
    assert ExperimentConfig.hyperedge_emb_aggregate_type == "sum"
