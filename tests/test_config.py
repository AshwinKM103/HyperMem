"""
Regression tests for ExperimentConfig defaults.

This module ensures that ExperimentConfig matches the paper's specifications
and maintains consistent defaults across retrieval, reranking, and pooling
configurations.

Key test cases:
    - test_retrieval_top_k_defaults_match_paper: Verify retrieval top-k values match paper
    - test_reranker_enabled_by_default: Verify reranker is enabled by default
    - test_pooling_weight_unchanged: Verify node and hyperedge pooling weights are correct

See also:
    hypermem.config.ExperimentConfig: The configuration class being tested
"""

from hypermem.config import ExperimentConfig


def test_retrieval_top_k_defaults_match_paper():
    """
    Verify that retrieval top-k defaults match paper specifications.

    The paper specifies retrieval configuration values. This test ensures
    these defaults remain unchanged across versions, catching unintended
    configuration drift.

    Raises:
        AssertionError: If any retrieval top-k value differs from expected
            (topic_top_k=15, episode_top_k=25, fact_top_k=30).

    Example:
        >>> config = ExperimentConfig()
        >>> assert config.retrieval_config["topic_top_k"] == 15
        >>> assert config.retrieval_config["episode_top_k"] == 25
        >>> assert config.retrieval_config["fact_top_k"] == 30
    """
    assert ExperimentConfig.retrieval_config["topic_top_k"] == 15
    assert ExperimentConfig.retrieval_config["episode_top_k"] == 25
    assert ExperimentConfig.retrieval_config["fact_top_k"] == 30


def test_reranker_enabled_by_default():
    """
    Verify that reranker is enabled by default.

    The reranker is critical for result quality. This test ensures
    it is enabled by default and not accidentally disabled.

    Raises:
        AssertionError: If use_reranker is False.

    Example:
        >>> config = ExperimentConfig()
        >>> assert config.use_reranker is True
    """
    assert ExperimentConfig.use_reranker is True


def test_pooling_weight_unchanged():
    """
    Verify that pooling weights maintain expected values.

    Node embedding update weight and hyperedge aggregation type are critical
    for the memory architecture. This test ensures these values are not
    accidentally modified.

    Raises:
        AssertionError: If pooling weights or aggregation type differ from
            expected values (node_emb_update_weight=0.5, aggregate_type="sum").

    Example:
        >>> config = ExperimentConfig()
        >>> assert config.node_emb_update_weight == 0.5
        >>> assert config.hyperedge_emb_aggregate_type == "sum"
    """
    assert ExperimentConfig.node_emb_update_weight == 0.5
    # Verify aggregation type for hyperedge embeddings
    assert ExperimentConfig.hyperedge_emb_aggregate_type == "sum"
