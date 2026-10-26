"""Deterministic validation tokenizer for M6 testing and validation.

NOTE: This is a deterministic synthetic validation tokenizer, NOT a production BPE tokenizer.
It provides exact token ID mapping, known vocabularies, and reversible encode/decode
for systems verification of embedding lookups, KV cache accumulation, and logits heads.
"""
from __future__ import annotations

import re
from typing import Sequence

from llmrt.tokenizer.base import Tokenizer, TokenizerError

# Default deterministic vocabulary (32 tokens)
DEFAULT_VOCAB = [
    "<bos>",     # 0
    "<eos>",     # 1
    "<pad>",     # 2
    "<unk>",     # 3
    "hello",     # 4
    "world",     # 5
    "the",       # 6
    "quick",     # 7
    "brown",     # 8
    "fox",       # 9
    "jumps",     # 10
    "over",      # 11
    "lazy",      # 12
    "dog",       # 13
    "it",        # 14
    "is",        # 15
    "sunny",     # 16
    "and",       # 17
    "warm",      # 18
    "today",     # 19
    "ai",        # 20
    "model",     # 21
    "runtime",   # 22
    "systems",   # 23
    "research",  # 24
    "fast",      # 25
    "memory",    # 26
    "cache",     # 27
    "token",     # 28
    "generation",# 29
    "test",      # 30
    "pass",      # 31
]


class DeterministicTokenizer:
    """Deterministic validation tokenizer for local-llm-runtime testing."""

    def __init__(self, vocab: Sequence[str] | None = None) -> None:
        self._vocab = list(vocab) if vocab is not None else list(DEFAULT_VOCAB)
        self._token_to_id: dict[str, int] = {t: idx for idx, t in enumerate(self._vocab)}
        self._id_to_token: dict[int, str] = {idx: t for idx, t in enumerate(self._vocab)}

        # Special tokens
        self._bos_id = self._token_to_id.get("<bos>", 0)
        self._eos_id = self._token_to_id.get("<eos>", 1)
        self._pad_id = self._token_to_id.get("<pad>", 2)
        self._unk_id = self._token_to_id.get("<unk>", 3)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @property
    def bos_token_id(self) -> int:
        return self._bos_id

    @property
    def eos_token_id(self) -> int:
        return self._eos_id

    @property
    def pad_token_id(self) -> int:
        return self._pad_id

    @property
    def unk_token_id(self) -> int:
        return self._unk_id

    def encode(self, text: str, add_bos: bool = True, allow_unk: bool = False) -> list[int]:
        """Convert whitespace/punctuation separated text to token IDs.

        Parameters
        ----------
        text : str
            Input text.
        add_bos : bool
            Prepend BOS token ID if True.
        allow_unk : bool
            If True, map unseen words to <unk>. If False, raise TokenizerError.
        """
        if not isinstance(text, str):
            raise TokenizerError(f"Expected str, got {type(text).__name__}")

        tokens: list[int] = [self._bos_id] if add_bos else []

        # Split words (alphanumeric words or special tokens <...>)
        raw_words = re.findall(r"<[^>]+>|[a-zA-Z0-9]+", text.strip())
        for w in raw_words:
            w_lower = w if w.startswith("<") and w.endswith(">") else w.lower()
            if w_lower in self._token_to_id:
                tokens.append(self._token_to_id[w_lower])
            elif allow_unk:
                tokens.append(self._unk_id)
            else:
                raise TokenizerError(f"Unknown token: '{w}'. Vocab size is {self.vocab_size}.")

        return tokens

    def decode(self, token_ids: Sequence[int], skip_special: bool = False) -> str:
        """Convert token IDs back to a space-separated string."""
        if not isinstance(token_ids, (list, tuple)):
            raise TokenizerError(f"Expected sequence of int, got {type(token_ids).__name__}")

        words: list[str] = []
        special_ids = {self._bos_id, self._eos_id, self._pad_id}

        for tid in token_ids:
            if not isinstance(tid, int):
                raise TokenizerError(f"Token ID must be int, got {type(tid).__name__}: {tid}")
            if tid < 0 or tid >= self.vocab_size:
                raise TokenizerError(f"Invalid token ID {tid}. Must be in [0, {self.vocab_size - 1}].")

            if skip_special and tid in special_ids:
                continue

            words.append(self._id_to_token[tid])

        return " ".join(words)
