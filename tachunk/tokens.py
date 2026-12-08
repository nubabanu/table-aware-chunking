# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Token counting for the size budget.

Chunkers only need two things from a tokenizer: how many tokens a text has,
and where each token sits in the text. The benchmark uses the embedding
model's own tokenizer; the unit tests use WordTokenizer, which is simple
enough to count by hand.
"""

import re
from functools import lru_cache
from typing import Any, Protocol


class Tokenizer(Protocol):
    def count(self, text: str) -> int: ...

    def offsets(self, text: str) -> list[tuple[int, int]]: ...


class WordTokenizer:
    """One token per word and one per punctuation mark."""

    pattern = re.compile(r"\w+|[^\w\s]")

    def count(self, text: str) -> int:
        return len(self.pattern.findall(text))

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for m in self.pattern.finditer(text)]


class HuggingFaceTokenizer:
    """A fast Hugging Face tokenizer, without special tokens. Counts are cached, because chunkers ask often."""

    def __init__(self, tokenizer: Any) -> None:
        if not tokenizer.is_fast:
            raise ValueError("character offsets need a fast tokenizer")
        self._tokenizer = tokenizer
        self._cached_count = lru_cache(maxsize=200_000)(self._count)

    def _count(self, text: str) -> int:
        return len(self._tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])

    def count(self, text: str) -> int:
        return self._cached_count(text)

    def offsets(self, text: str) -> list[tuple[int, int]]:
        encoded = self._tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        return [(int(span[0]), int(span[1])) for span in encoded["offset_mapping"]]
