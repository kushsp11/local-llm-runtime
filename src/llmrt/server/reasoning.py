"""Reasoning and thinking token filtering for local LLM runtime.

Supports detecting, extracting, and suppressing reasoning markers from model outputs
in both synchronous and streaming modes.

Supported Marker Formats:
- Standard XML-style:
  <think>...</think> (DeepSeek R1, QwQ, Qwen2.5-Math, SmolLM)
  <thought>...</thought>
  <reasoning>...</reasoning>
  <|thought|>...</|thought|> and <|thought|>...</|/thought|>
  <|begin_of_thought|>...<|end_of_thought|>
- Bracket-style:
  [THINK]...[/THINK]
  [THOUGHT]...[/THOUGHT]
  [REASONING]...[/REASONING]
- Prompt-prefixed / unclosed opening:
  When prompt ended with an open tag (e.g. <think>), model output starting directly
  inside thought and closed with </think>.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Generator, Iterable

# Recognized pairs of (open_tag, close_tag). All matched case-insensitively.
REASONING_TAG_PAIRS: list[tuple[str, str]] = [
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<reasoning>", "</reasoning>"),
    ("<|thought|>", "<|/thought|>"),
    ("<|thought|>", "</|thought|>"),
    ("<|begin_of_thought|>", "<|end_of_thought|>"),
    ("[THINK]", "[/THINK]"),
    ("[THOUGHT]", "[/THOUGHT]"),
    ("[REASONING]", "[/REASONING]"),
]

ALL_OPEN_TAGS: list[str] = [pair[0] for pair in REASONING_TAG_PAIRS]
ALL_CLOSE_TAGS: list[str] = [pair[1] for pair in REASONING_TAG_PAIRS]
MAX_TAG_LEN: int = max(len(t) for t in ALL_OPEN_TAGS + ALL_CLOSE_TAGS)


@dataclass
class StreamChunk:
    """Represents a streaming chunk with optional reasoning payload."""
    text: str = ""
    reasoning: str | None = None


def extract_reasoning(
    text: str,
    prompt_has_open_think: bool = False,
) -> tuple[str, str | None]:
    """Extract reasoning thoughts and return (clean_answer, reasoning_text).

    If no reasoning is present, returns (text, None).
    Preserves the final answer that follows reasoning blocks.
    """
    if not text:
        return "", None

    thoughts: list[str] = []
    clean = text

    # 1. Handle prompt-prefixed reasoning (prompt ended with open think tag)
    # or output beginning directly inside a thought terminated by a close tag.
    first_close_match: tuple[int, str] | None = None
    for close_tag in ALL_CLOSE_TAGS:
        pos = clean.lower().find(close_tag.lower())
        if pos != -1:
            if first_close_match is None or pos < first_close_match[0]:
                first_close_match = (pos, close_tag)

    first_open_pos = -1
    for open_tag in ALL_OPEN_TAGS:
        p = clean.lower().find(open_tag.lower())
        if p != -1 and (first_open_pos == -1 or p < first_open_pos):
            first_open_pos = p

    # If a close tag appears BEFORE any open tag, the output started inside thoughts.
    if first_close_match is not None and (first_open_pos == -1 or first_close_match[0] < first_open_pos):
        c_pos, c_tag = first_close_match
        thought_part = clean[:c_pos].strip()
        if thought_part:
            thoughts.append(thought_part)
        clean = clean[c_pos + len(c_tag):].lstrip("\r\n ")

    # 2. Extract standard open/close tag pairs
    for open_tag, close_tag in REASONING_TAG_PAIRS:
        pattern = re.compile(
            re.escape(open_tag) + r"(.*?)" + re.escape(close_tag),
            re.DOTALL | re.IGNORECASE,
        )
        for m in pattern.finditer(clean):
            t = m.group(1).strip()
            if t:
                thoughts.append(t)
        clean = pattern.sub("", clean)

    # 3. Check for unclosed open tags (e.g. token budget exhausted while thinking)
    for open_tag in ALL_OPEN_TAGS:
        pos = clean.lower().find(open_tag.lower())
        if pos != -1:
            thought_part = clean[pos + len(open_tag):].strip()
            if thought_part:
                thoughts.append(thought_part)
            clean = clean[:pos].rstrip()
            break

    # Clean up leading whitespace if the answer began after a thinking block
    clean = clean.strip() if not clean.strip() else clean.lstrip("\r\n")

    reasoning_text = "\n\n".join(thoughts) if thoughts else None
    return clean, reasoning_text


def strip_reasoning(text: str, prompt_has_open_think: bool = False) -> str:
    """Return only the clean user-facing answer text without any reasoning tags."""
    clean, _ = extract_reasoning(text, prompt_has_open_think=prompt_has_open_think)
    return clean


class ReasoningStreamFilter:
    """Stream filter that suppresses thinking tokens and tags in real time.

    Handles incomplete and chunk-split reasoning markers without flashing
    unwanted tokens to the client.
    """

    def __init__(
        self,
        include_reasoning: bool = False,
        prompt_has_open_think: bool = False,
    ) -> None:
        self.include_reasoning = include_reasoning
        self.in_thinking = prompt_has_open_think
        self.strip_leading_whitespace = prompt_has_open_think
        self.buffer = ""
        self.extracted_thoughts: list[str] = []
        self.has_unclosed_thinking = False

    def _matches_any_prefix(self, s: str, candidates: list[str]) -> bool:
        """Return True if s is a non-empty prefix of any candidate (case-insensitive)."""
        if not s:
            return False
        s_lower = s.lower()
        return any(c.lower().startswith(s_lower) for c in candidates)

    def _find_tag(self, s: str, candidates: list[str]) -> tuple[int, str] | None:
        """Find the earliest occurrence of any candidate tag."""
        best: tuple[int, str] | None = None
        s_lower = s.lower()
        for tag in candidates:
            pos = s_lower.find(tag.lower())
            if pos != -1:
                if best is None or pos < best[0]:
                    best = (pos, tag)
        return best

    def _clean_text_chunk(self, text: str) -> str:
        """Strip initial leading newlines after exiting thought mode."""
        if not text:
            return ""
        if self.strip_leading_whitespace:
            cleaned = text.lstrip("\r\n")
            if cleaned:
                self.strip_leading_whitespace = False
            return cleaned
        return text

    def filter_chunks(
        self,
        chunks: Iterable[str],
    ) -> Generator[StreamChunk, None, None]:
        """Transform raw string chunks into filtered StreamChunks."""
        for chunk in chunks:
            if not chunk:
                continue

            self.buffer += chunk

            while self.buffer:
                if not self.in_thinking:
                    # We are in normal text mode. Look for the start of an open tag.
                    # First check if an open tag already appeared in full.
                    found_open = self._find_tag(self.buffer, ALL_OPEN_TAGS)
                    if found_open is not None:
                        pos, tag = found_open
                        prefix_text = self.buffer[:pos]
                        if prefix_text:
                            cleaned = self._clean_text_chunk(prefix_text)
                            if cleaned:
                                yield StreamChunk(text=cleaned)
                        self.in_thinking = True
                        self.buffer = self.buffer[pos + len(tag):]
                        continue

                    # Also check if an unmatched close tag appears (prompt had open tag)
                    found_close = self._find_tag(self.buffer, ALL_CLOSE_TAGS)
                    if found_close is not None:
                        pos, tag = found_close
                        thought_content = self.buffer[:pos]
                        if thought_content:
                            self.extracted_thoughts.append(thought_content)
                            if self.include_reasoning:
                                yield StreamChunk(reasoning=thought_content)
                        self.in_thinking = False
                        self.strip_leading_whitespace = True
                        self.buffer = self.buffer[pos + len(tag):].lstrip("\r\n")
                        continue

                    # Check if the tail of self.buffer could be a prefix of any open or close tag
                    possible_prefix_len = 0
                    for i in range(min(len(self.buffer), MAX_TAG_LEN), 0, -1):
                        tail = self.buffer[-i:]
                        if self._matches_any_prefix(tail, ALL_OPEN_TAGS) or self._matches_any_prefix(tail, ALL_CLOSE_TAGS):
                            possible_prefix_len = i
                            break

                    if possible_prefix_len > 0:
                        safe_text = self.buffer[:-possible_prefix_len]
                        if safe_text:
                            cleaned = self._clean_text_chunk(safe_text)
                            if cleaned:
                                yield StreamChunk(text=cleaned)
                            self.buffer = self.buffer[-possible_prefix_len:]
                        # Wait for more tokens to disambiguate the prefix
                        break
                    else:
                        cleaned = self._clean_text_chunk(self.buffer)
                        if cleaned:
                            yield StreamChunk(text=cleaned)
                        self.buffer = ""
                else:
                    # Inside thinking block. Look for any close tag.
                    found_close = self._find_tag(self.buffer, ALL_CLOSE_TAGS)
                    if found_close is not None:
                        pos, tag = found_close
                        thought_content = self.buffer[:pos]
                        if thought_content:
                            self.extracted_thoughts.append(thought_content)
                            if self.include_reasoning:
                                yield StreamChunk(reasoning=thought_content)
                        self.in_thinking = False
                        self.strip_leading_whitespace = True
                        self.buffer = self.buffer[pos + len(tag):].lstrip("\r\n")
                        continue

                    # Check if tail could be the start of a close tag (e.g. '</', '</t', etc.)
                    possible_close_prefix_len = 0
                    for i in range(min(len(self.buffer), MAX_TAG_LEN), 0, -1):
                        tail = self.buffer[-i:]
                        if self._matches_any_prefix(tail, ALL_CLOSE_TAGS):
                            possible_close_prefix_len = i
                            break

                    if possible_close_prefix_len > 0:
                        safe_thought = self.buffer[:-possible_close_prefix_len]
                        if safe_thought:
                            self.extracted_thoughts.append(safe_thought)
                            if self.include_reasoning:
                                yield StreamChunk(reasoning=safe_thought)
                            self.buffer = self.buffer[-possible_close_prefix_len:]
                        break
                    else:
                        self.extracted_thoughts.append(self.buffer)
                        if self.include_reasoning:
                            yield StreamChunk(reasoning=self.buffer)
                        self.buffer = ""

        # Flush any remaining buffer at end of stream
        if self.in_thinking:
            self.has_unclosed_thinking = True

        if self.buffer:
            if not self.in_thinking:
                cleaned = self._clean_text_chunk(self.buffer)
                if cleaned:
                    yield StreamChunk(text=cleaned)
            else:
                self.extracted_thoughts.append(self.buffer)
                if self.include_reasoning:
                    yield StreamChunk(reasoning=self.buffer)
            self.buffer = ""

    def filter_text_chunks(self, chunks: Iterable[str]) -> Generator[str, None, None]:
        """Convenience generator yielding only the clean user-facing text deltas."""
        for chunk in self.filter_chunks(chunks):
            if chunk.text:
                yield chunk.text
