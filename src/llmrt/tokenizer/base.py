"""Tokenizer abstraction for local-llm-runtime (M6).

Defines the protocol and base interface for tokenization and detokenization.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


class TokenizerError(ValueError):
    """Raised when tokenization or detokenization fails."""
    pass


@runtime_checkable
class Tokenizer(Protocol):
    """Protocol for text tokenization and detokenization."""

    @property
    def vocab_size(self) -> int:
        """Total number of tokens in the vocabulary."""
        ...

    @property
    def bos_token_id(self) -> int | None:
        """Beginning of sequence token ID."""
        ...

    @property
    def eos_token_id(self) -> int | None:
        """End of sequence token ID."""
        ...

    @property
    def pad_token_id(self) -> int | None:
        """Padding token ID."""
        ...

    @property
    def unk_token_id(self) -> int | None:
        """Unknown token ID."""
        ...

    def encode(self, text: str, add_bos: bool = True) -> list[int]:
        """Convert text string to a list of integer token IDs."""
        ...

    def decode(self, token_ids: list[int], skip_special: bool = False) -> str:
        """Convert a list of integer token IDs back to a text string."""
        ...
