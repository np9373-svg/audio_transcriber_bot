"""Pure result checks, ready to connect to the transcription pipeline.

Repetition detection adapts the idea from
/home/np/PycharmProjects/video/src/local_whisper/qa.py. Unlike that implementation,
it compares consecutive non-overlapping phrases, not adjacent sliding bigrams.
The confidence check is new. No model is invoked here. Only the two checks
in the current requirements are active: repetition and low avg_logprob.
Defaults are initial settings, not measured accuracy criteria. The service builds
TranscriptionCheckSettings from its environment configuration in settings.py.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class TimeRange:
    start: float
    end: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.start) and math.isfinite(self.end)
                and 0 <= self.start < self.end):
            raise ValueError("TimeRange must have finite 0 <= start < end")


@dataclass(frozen=True)
class RecognizedSpeechSegment:
    interval: TimeRange
    text: str
    avg_logprob: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.avg_logprob):
            raise ValueError("avg_logprob must be finite")


@dataclass(frozen=True)
class TranscriptionCheckSettings:
    repeat_min_count: int = 3
    repeat_max_phrase_words: int = 5
    avg_logprob_min: float = -1.0

    def __post_init__(self) -> None:
        if self.repeat_min_count < 2 or self.repeat_max_phrase_words < 1:
            raise ValueError("Invalid repetition settings")
        if not math.isfinite(self.avg_logprob_min):
            raise ValueError("avg_logprob_min must be finite")


@dataclass(frozen=True)
class SuspiciousFragment:
    interval: TimeRange
    reasons: tuple[str, ...]
    segment_index: int


def contains_repeated_words_or_phrases(text: str, settings: TranscriptionCheckSettings) -> bool:
    """Find >= min_count identical consecutive phrases of 1..max_words words.

    Ignore case and punctuation. Preserve word order; no fuzzy matching,
    stemming, cross-segment comparison, or automatic text deletion.
    """
    words = re.findall(r"[^\W_]+", text.casefold())
    for size in range(1, settings.repeat_max_phrase_words + 1):
        span = size * settings.repeat_min_count
        for start in range(len(words) - span + 1):
            phrase = words[start:start + size]
            if all(
                words[start + repeat * size:start + (repeat + 1) * size] == phrase
                for repeat in range(1, settings.repeat_min_count)
            ):
                return True
    return False


def find_suspicious_fragments(
    segments: Sequence[RecognizedSpeechSegment],
    settings: TranscriptionCheckSettings | None = None,
) -> list[SuspiciousFragment]:
    """Return suspicious intervals without modifying recognized text.

    All input times must be relative to the original recording. Materialize the model's segment
    iterator before calling; avg_logprob is required, not inferred from text.

    Empty/whitespace segments are ignored. An empty model result produces no
    segment issues; the caller must classify a result with no accepted text as
    unrecognized. This helper cannot detect silence or missing speech. Model
    errors/timeouts must be handled separately, never as an empty result.
    """
    settings = settings or TranscriptionCheckSettings()
    issues = []
    for index, segment in enumerate(segments):
        if not segment.text.strip():
            continue
        reasons = []
        if contains_repeated_words_or_phrases(segment.text, settings):
            reasons.append("TEXT_REPETITION")
        if segment.avg_logprob < settings.avg_logprob_min:
            reasons.append("LOW_AVG_LOGPROB")
        if reasons:
            issues.append(SuspiciousFragment(segment.interval, tuple(reasons), index))

    return sorted(issues, key=lambda issue: (issue.interval.start, issue.interval.end))
