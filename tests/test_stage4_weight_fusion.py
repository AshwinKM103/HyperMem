"""
Regression tests for fuse_hyperedge_weight scoring behavior.

This module ensures that fuse_hyperedge_weight correctly handles retrieval
score fusion with hyperedge weights, respecting the config flag for enabling/
disabling fusion.

Key test cases:
    - test_fusion_disabled_by_default_passes_score_through: Verify default passthrough
    - test_fusion_disabled_explicitly_passes_score_through: Verify explicit disable
    - test_fusion_enabled_multiplies_score_by_weight: Verify fusion multiplication
    - test_fusion_with_no_config_passes_score_through: Verify safe handling of None config

See also:
    hypermem.main.stage4_hypergraph_retrieval.fuse_hyperedge_weight: The function under test
"""

from types import SimpleNamespace

from hypermem.main.stage4_hypergraph_retrieval import fuse_hyperedge_weight


def test_fusion_disabled_by_default_passes_score_through():
    """
    Verify that score passes through unchanged when fusion is not explicitly enabled.

    When a config object lacks the fuse_hyperedge_weights attribute, the function
    should treat it as disabled (default False) and return the score unchanged.
    This ensures backward compatibility with configs that predate the fusion feature.

    Args:
        None - uses a SimpleNamespace with no fuse_hyperedge_weights attribute.

    Raises:
        AssertionError: If the returned score does not equal the input score (0.8).

    Example:
        >>> config = SimpleNamespace()  # Missing fuse_hyperedge_weights
        >>> assert fuse_hyperedge_weight(0.8, 0.3, config) == 0.8
    """
    config = SimpleNamespace()  # no fuse_hyperedge_weights attr -> getattr default False
    assert fuse_hyperedge_weight(0.8, 0.3, config) == 0.8


def test_fusion_disabled_explicitly_passes_score_through():
    """
    Verify that score passes through unchanged when fusion is explicitly disabled.

    When fuse_hyperedge_weights is False, the function should return the score
    without modification, regardless of the weight value passed.

    Args:
        None - uses a SimpleNamespace with fuse_hyperedge_weights=False.

    Raises:
        AssertionError: If the returned score does not equal the input score (0.8).

    Example:
        >>> config = SimpleNamespace(fuse_hyperedge_weights=False)
        >>> assert fuse_hyperedge_weight(0.8, 0.3, config) == 0.8
    """
    config = SimpleNamespace(fuse_hyperedge_weights=False)
    assert fuse_hyperedge_weight(0.8, 0.3, config) == 0.8


def test_fusion_enabled_multiplies_score_by_weight():
    """
    Verify that score is multiplied by weight when fusion is enabled.

    When fuse_hyperedge_weights is True, the function should multiply the input
    score by the input weight and return the product. This applies the hyperedge
    weight as a scaling factor to the retrieval score.

    Args:
        None - uses a SimpleNamespace with fuse_hyperedge_weights=True.

    Raises:
        AssertionError: If the returned score does not equal score * weight (0.8 * 0.5 = 0.4).

    Example:
        >>> config = SimpleNamespace(fuse_hyperedge_weights=True)
        >>> assert fuse_hyperedge_weight(0.8, 0.5, config) == 0.4
    """
    config = SimpleNamespace(fuse_hyperedge_weights=True)
    # Fusion multiplies score by weight: 0.8 * 0.5 = 0.4
    assert fuse_hyperedge_weight(0.8, 0.5, config) == 0.4


def test_fusion_with_no_config_passes_score_through():
    """
    Verify that score passes through unchanged when config is None.

    When config is None (no configuration object provided), the function should
    treat fusion as disabled and return the score unchanged. This ensures safe
    handling of optional configuration.

    Args:
        None - passes None as the config parameter.

    Raises:
        AssertionError: If the returned score does not equal the input score (0.8).

    Example:
        >>> assert fuse_hyperedge_weight(0.8, 0.5, None) == 0.8
    """
    assert fuse_hyperedge_weight(0.8, 0.5, None) == 0.8
