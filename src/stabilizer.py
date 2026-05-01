from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass


_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class StabilizerState:
    committed_text: str
    partial_text: str
    newly_committed_text: str


def normalize_text(text: str) -> str:
    return _SPACE_RE.sub(" ", text.strip())


def tokenize_words(text: str) -> list[str]:
    text = normalize_text(text)
    if not text:
        return []
    return text.split(" ")


def _keys(words: list[str]) -> list[str]:
    return [word.lower() for word in words]


def _common_prefix_len(word_lists: list[list[str]]) -> int:
    if not word_lists:
        return 0
    min_len = min(len(words) for words in word_lists)
    if min_len == 0:
        return 0
    keyed = [_keys(words) for words in word_lists]
    prefix = 0
    for i in range(min_len):
        token = keyed[0][i]
        if all(words[i] == token for words in keyed[1:]):
            prefix += 1
        else:
            break
    return prefix


class LocalAgreementStabilizer:
    """Append-only local agreement stabilizer.

    Committed words are never removed or rewritten. New ASR hypotheses from an
    overlapping rolling buffer are first trimmed against the already committed
    suffix to prevent duplicate commits.
    """

    def __init__(self, agreement_n: int = 2) -> None:
        if agreement_n < 1:
            raise ValueError("agreement_n must be >= 1")
        self.agreement_n = agreement_n
        self._committed_words: list[str] = []
        self._history: deque[list[str]] = deque(maxlen=agreement_n)
        self._partial_words: list[str] = []

    @property
    def committed_text(self) -> str:
        return normalize_text(" ".join(self._committed_words))

    @property
    def partial_text(self) -> str:
        return normalize_text(" ".join(self._partial_words))

    @property
    def has_committed(self) -> bool:
        return bool(self._committed_words)

    @property
    def has_partial(self) -> bool:
        return bool(self._partial_words)

    def reset(self) -> None:
        self._committed_words.clear()
        self._history.clear()
        self._partial_words.clear()

    def flush_partial(self) -> StabilizerState:
        """Append the current partial suffix as a final endpoint commit."""

        newly_committed = list(self._partial_words)
        if newly_committed:
            self._committed_words.extend(newly_committed)
        self._partial_words = []
        self._history.clear()
        return StabilizerState(
            committed_text=self.committed_text,
            partial_text="",
            newly_committed_text=normalize_text(" ".join(newly_committed)),
        )

    def update(self, hypothesis: str) -> StabilizerState:
        words = self._remove_committed_overlap(tokenize_words(hypothesis))
        self._history.append(words)

        newly_committed: list[str] = []
        if len(self._history) >= self.agreement_n:
            prefix_len = _common_prefix_len(list(self._history))
            if prefix_len > 0:
                newly_committed = words[:prefix_len]
                self._committed_words.extend(newly_committed)
                words = words[prefix_len:]
                self._history.clear()
                self._history.append(words)

        self._partial_words = words
        return StabilizerState(
            committed_text=self.committed_text,
            partial_text=self.partial_text,
            newly_committed_text=normalize_text(" ".join(newly_committed)),
        )

    def _remove_committed_overlap(self, words: list[str]) -> list[str]:
        if not self._committed_words or not words:
            return words

        committed_keys = _keys(self._committed_words)
        word_keys = _keys(words)

        if len(word_keys) >= len(committed_keys) and word_keys[: len(committed_keys)] == committed_keys:
            return words[len(committed_keys) :]

        max_overlap = min(len(committed_keys), len(word_keys))
        for overlap in range(max_overlap, 0, -1):
            if committed_keys[-overlap:] == word_keys[:overlap]:
                return words[overlap:]
        return words
