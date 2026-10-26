"""M21 — Prompt Lookup Drafter Tests.

Validates that PromptLookupDrafter accurately identifies historical n-gram patterns
and produces candidate tokens without requiring additional memory or parameters.
"""
from __future__ import annotations

import pytest

from llmrt.execution.speculative import PromptLookupDrafter


def test_ngram_exact_continuation() -> None:
    drafter = PromptLookupDrafter(ngram_min=2, ngram_max=4)

    # Sequence with a repeating pattern:
    # "the quick brown fox jumps over the lazy dog the quick brown"
    # Token IDs representing repeating phrase [10, 20, 30] followed by [40, 50, 60]
    sequence = [1, 2, 3, 10, 20, 30, 40, 50, 60, 7, 8, 9, 10, 20, 30]

    # At suffix [10, 20, 30], historical continuation was [40, 50, 60]
    drafted = drafter.draft(sequence, draft_k=3)
    assert drafted == [40, 50, 60]


def test_ngram_fallback_on_unseen_pattern() -> None:
    drafter = PromptLookupDrafter(ngram_min=2, ngram_max=4)
    # Sequence with no repeating patterns
    sequence = [100, 101, 102, 103, 104, 105]
    drafted = drafter.draft(sequence, draft_k=4)
    assert drafted == []


def test_short_sequence_handling() -> None:
    drafter = PromptLookupDrafter(ngram_min=2, ngram_max=4)
    assert drafter.draft([1], draft_k=4) == []
    assert drafter.draft([], draft_k=4) == []
