"""Hugging Face / Fast BPE Tokenizer integration for local-llm-runtime.

Loads tokenizer.json and associated metadata from pretrained model directories.
Conforms to llmrt Tokenizer protocol.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

try:
    from tokenizers import Tokenizer as RustTokenizer
    _TOKENIZERS_AVAILABLE = True
except ImportError:
    _TOKENIZERS_AVAILABLE = False
    RustTokenizer = Any  # type: ignore

from llmrt.tokenizer.base import Tokenizer, TokenizerError


class HFTokenizer:
    """Production BPE Tokenizer wrapper backed by tokenizers library."""

    @classmethod
    def from_file(cls, path: str | Path, **kwargs: Any) -> HFTokenizer:
        return cls(path, **kwargs)

    @classmethod
    def from_pretrained(cls, path: str | Path, **kwargs: Any) -> HFTokenizer:
        return cls(path, **kwargs)

    def __init__(
        self,
        model_dir_or_file: str | Path,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        unk_token_id: int | None = None,
    ) -> None:
        if not _TOKENIZERS_AVAILABLE:
            raise ImportError(
                "The 'tokenizers' package is required for HFTokenizer. "
                "Install it via `pip install tokenizers`."
            )

        p = Path(model_dir_or_file)
        if p.is_dir():
            tokenizer_json = p / "tokenizer.json"
            model_dir = p
        else:
            tokenizer_json = p
            model_dir = p.parent

        if not tokenizer_json.exists():
            raise FileNotFoundError(f"tokenizer.json not found at: {tokenizer_json}")

        self._tokenizer: RustTokenizer = RustTokenizer.from_file(str(tokenizer_json))

        # Inspect tokenizer_config.json if present
        cfg_file = model_dir / "tokenizer_config.json"
        cfg_data: dict[str, Any] = {}
        if cfg_file.exists():
            try:
                with open(cfg_file, "r", encoding="utf-8") as f:
                    cfg_data = json.load(f)
            except Exception:
                pass

        # Also inspect config.json if present for fallback token IDs
        model_cfg_file = model_dir / "config.json"
        if model_cfg_file.exists():
            try:
                with open(model_cfg_file, "r", encoding="utf-8") as f:
                    mcfg = json.load(f)
                    if "bos_token_id" in mcfg and bos_token_id is None:
                        bos_token_id = mcfg["bos_token_id"]
                    if "eos_token_id" in mcfg and eos_token_id is None:
                        eos_token_id = mcfg["eos_token_id"]
            except Exception:
                pass

        # Resolve token IDs
        self._bos_token_id = self._resolve_id(
            bos_token_id, cfg_data.get("bos_token"), default=0
        )
        self._eos_token_id = self._resolve_id(
            eos_token_id, cfg_data.get("eos_token"), default=0
        )
        self._pad_token_id = self._resolve_id(
            pad_token_id, cfg_data.get("pad_token"), default=self._eos_token_id
        )
        self._unk_token_id = self._resolve_id(
            unk_token_id, cfg_data.get("unk_token"), default=self._eos_token_id
        )

    def _resolve_id(self, explicit_id: int | None, token_val: Any, default: int) -> int:
        if explicit_id is not None:
            return explicit_id
        if isinstance(token_val, int):
            return token_val
        if isinstance(token_val, str):
            tid = self._tokenizer.token_to_id(token_val)
            if tid is not None:
                return tid
        if isinstance(token_val, dict) and "content" in token_val:
            tid = self._tokenizer.token_to_id(token_val["content"])
            if tid is not None:
                return tid
        return default

    @property
    def vocab_size(self) -> int:
        """Total vocabulary size."""
        return self._tokenizer.get_vocab_size()

    @property
    def bos_token_id(self) -> int:
        return self._bos_token_id

    @property
    def eos_token_id(self) -> int:
        return self._eos_token_id

    @property
    def pad_token_id(self) -> int:
        return self._pad_token_id

    @property
    def unk_token_id(self) -> int:
        return self._unk_token_id

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        """Encode text to token IDs.

        Parameters
        ----------
        text : str
            Input prompt text.
        add_bos : bool
            If True, prepends bos_token_id. Default False to match standard HF encode.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if not text:
            return [self.bos_token_id] if add_bos else []

        enc = self._tokenizer.encode(text)
        ids = list(enc.ids)
        if add_bos:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, token_ids: Sequence[int], skip_special: bool = False) -> str:
        """Decode token IDs back to text.

        Parameters
        ----------
        token_ids : Sequence[int]
            Token IDs to decode.
        skip_special : bool
            Whether to skip special tokens.
        """
        if not token_ids:
            return ""
        for tid in token_ids:
            if not isinstance(tid, int):
                raise TypeError(f"Token ID must be int, got {type(tid).__name__}")
            if tid < 0 or tid >= self.vocab_size:
                raise TokenizerError(
                    f"Token ID {tid} out of vocabulary bounds [0, {self.vocab_size - 1}]"
                )
        return self._tokenizer.decode(list(token_ids), skip_special_tokens=skip_special)
