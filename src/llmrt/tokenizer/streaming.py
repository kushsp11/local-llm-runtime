"""Streaming detokenizer for incremental token generation without UTF-8 corruption."""
from __future__ import annotations

from typing import Any, Sequence


class StreamingDetokenizer:
    """Incrementally decodes tokens to text strings, properly buffering multi-byte UTF-8 sequences (such as emojis).

    Prevents multi-byte UTF-8 character sequences (e.g. 4-byte emojis like 😊, accents, CJK)
    from being split into isolated byte tokens that decode into Unicode replacement characters (\\ufffd).
    """

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.current_tokens: list[int] = []
        self.prev_text: str = ""

    def add_token(self, token_id: int) -> str:
        """Add a token and return any newly completed, valid UTF-8 text."""
        self.current_tokens.append(token_id)
        if not self.tokenizer or not hasattr(self.tokenizer, "decode"):
            return str(token_id)

        try:
            cur_text = self.tokenizer.decode(self.current_tokens, skip_special=True)
        except Exception:
            try:
                cur_text = self.tokenizer.decode(self.current_tokens)
            except Exception:
                return ""

        # If cur_text ends with replacement character, we are in the middle of a multi-byte sequence
        if not cur_text.endswith("\ufffd"):
            diff = cur_text[len(self.prev_text):]
            self.prev_text = cur_text
            # If a clean boundary like newline or space is reached, we can reset buffer
            if "\n" in diff or (len(self.current_tokens) > 32 and diff.endswith(" ")):
                self.current_tokens.clear()
                self.prev_text = ""
            return diff

        return ""

    def finalize(self) -> str:
        """Flush any remaining printable text at the end of generation."""
        if not self.current_tokens or not self.tokenizer or not hasattr(self.tokenizer, "decode"):
            return ""

        try:
            cur_text = self.tokenizer.decode(self.current_tokens, skip_special=True)
        except Exception:
            try:
                cur_text = self.tokenizer.decode(self.current_tokens)
            except Exception:
                return ""

        # If generation was cut off mid-character, strip trailing replacement char
        cur_text = cur_text.rstrip("\ufffd")
        diff = cur_text[len(self.prev_text):]
        self.current_tokens.clear()
        self.prev_text = ""
        return diff
