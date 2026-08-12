"""Regression tests for ADR 0004 G4: hyperedge weight fusion at retrieval time."""

from types import SimpleNamespace

from hypermem.main.stage4_hypergraph_retrieval import fuse_hyperedge_weight


def test_fusion_disabled_by_default_passes_score_through():
    config = SimpleNamespace()  # no fuse_hyperedge_weights attr -> getattr default False
    assert fuse_hyperedge_weight(0.8, 0.3, config) == 0.8


def test_fusion_disabled_explicitly_passes_score_through():
    config = SimpleNamespace(fuse_hyperedge_weights=False)
    assert fuse_hyperedge_weight(0.8, 0.3, config) == 0.8


def test_fusion_enabled_multiplies_score_by_weight():
    config = SimpleNamespace(fuse_hyperedge_weights=True)
    assert fuse_hyperedge_weight(0.8, 0.5, config) == 0.4


def test_fusion_with_no_config_passes_score_through():
    assert fuse_hyperedge_weight(0.8, 0.5, None) == 0.8
