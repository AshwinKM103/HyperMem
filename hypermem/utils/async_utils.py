"""Async concurrency helpers for HyperMem.

Provides a generic bounded-concurrency helper for the common "map an async function over a
list of items, but never run more than N at once" pattern that recurs across the pipeline
stages (index building, retrieval, evaluation).

New call sites should prefer :func:`process_with_semaphore` over hand-rolling a semaphore
closure. Existing bespoke closures in ``hypermem/main/stage3_hypergraph_index.py``,
``hypermem/main/stage4_hypergraph_retrieval.py``, and ``hypermem/main/stage6_eval.py`` are
deliberately left as-is: they interleave semaphore-bounded concurrency with per-item rich
progress-bar updates and, in one case, thread-pool dispatch, and none of that call-site
behavior has test coverage. Rewiring them to this generic helper would risk silently changing
progress-bar or ordering behavior with nothing to catch a regression; that migration should
happen alongside characterization tests for those call sites, not as part of this extraction.
"""

from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, List, TypeVar

T = TypeVar("T")
R = TypeVar("R")


async def process_with_semaphore(
    items: List[T],
    process_fn: Callable[[T], Awaitable[R]],
    max_concurrent: int = 10,
    description: str = "Processing",
) -> List[R]:
    """Process items concurrently, limiting concurrency with a semaphore.

    Args:
        items: Items to process.
        process_fn: Async callable applied to each item.
        max_concurrent: Maximum number of concurrent in-flight calls to ``process_fn``.
        description: Human-readable label for logging/diagnostics (not otherwise used).

    Returns:
        Results in the same order as ``items``, as returned by ``asyncio.gather``.
    """
    semaphore = asyncio.Semaphore(max_concurrent)

    async def bounded_process(item: T) -> R:
        async with semaphore:
            return await process_fn(item)

    tasks = [bounded_process(item) for item in items]
    return await asyncio.gather(*tasks)
