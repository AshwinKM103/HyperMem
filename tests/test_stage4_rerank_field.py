"""
Regression tests for reranking field usage in stage4_hypergraph_retrieval.

This module verifies that the reranking component uses the short summary field
rather than the long episode_description field, ensuring token efficiency in
retrieval operations.

Key test cases:
    - test_no_rerank_call_site_uses_episode_description: Verify episode_description is not used
    - test_episode_and_topic_rerank_use_summary_field: Verify summary field is used for reranking

See also:
    hypermem.main.stage4_hypergraph_retrieval: The module being tested
"""

from pathlib import Path


def test_no_rerank_call_site_uses_episode_description():
    """
    Verify that reranking call sites do not use the episode_description field.

    The stage4_hypergraph_retrieval module should never pass episode_description
    as the text_field parameter to reranking functions. Using the longer field
    would increase token usage and violate the token-efficiency requirement.

    Args:
        None - reads and inspects stage4_hypergraph_retrieval.py source code.

    Raises:
        AssertionError: If the string text_field="episode_description" is found
            anywhere in the module (indicates a reranking call using long field).

    Example:
        >>> source = Path("hypermem/main/stage4_hypergraph_retrieval.py")
        >>> text = source.read_text()
        >>> assert 'text_field="episode_description"' not in text
    """
    source = (
        Path(__file__).resolve().parent.parent
        / "hypermem"
        / "main"
        / "stage4_hypergraph_retrieval.py"
    )
    text = source.read_text()
    # Reranking must not use the long episode_description field
    assert 'text_field="episode_description"' not in text


def test_episode_and_topic_rerank_use_summary_field():
    """
    Verify that episode and topic reranking use the summary field.

    The stage4_hypergraph_retrieval module should pass summary as the text_field
    parameter when reranking episodes and topics. There should be at least two
    such call sites (one for episodes, one for topics).

    Args:
        None - reads and inspects stage4_hypergraph_retrieval.py source code.

    Raises:
        AssertionError: If the string text_field="summary" appears fewer than
            2 times in the module (indicates missing or incomplete reranking setup).

    Example:
        >>> source = Path("hypermem/main/stage4_hypergraph_retrieval.py")
        >>> text = source.read_text()
        >>> assert text.count('text_field="summary"') >= 2
    """
    source = (
        Path(__file__).resolve().parent.parent
        / "hypermem"
        / "main"
        / "stage4_hypergraph_retrieval.py"
    )
    text = source.read_text()
    # Reranking call sites for episodes and topics must use summary field
    assert text.count('text_field="summary"') >= 2
