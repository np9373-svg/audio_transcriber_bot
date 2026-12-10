"""Contract examples. Run: python3 -m unittest discover -s transcription/tests."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from transcription_checks import (
    TranscriptionCheckSettings,
    TimeRange,
    RecognizedSpeechSegment,
    find_suspicious_fragments,
    contains_repeated_words_or_phrases,
)


class TranscriptionChecksTests(unittest.TestCase):
    def test_single_word_repetition_ignores_case_and_punctuation(self):
        self.assertTrue(contains_repeated_words_or_phrases("Да, ДА! да.", TranscriptionCheckSettings()))

    def test_phrase_repetition_regression_from_old_project(self):
        self.assertTrue(contains_repeated_words_or_phrases(
            "нужно сделать нужно сделать нужно сделать", TranscriptionCheckSettings(),
        ))

    def test_five_word_phrase(self):
        self.assertTrue(contains_repeated_words_or_phrases(
            " ".join(["нужно отправить этот отчёт завтра"] * 3), TranscriptionCheckSettings(),
        ))

    def test_two_repetitions_do_not_cross_threshold(self):
        self.assertFalse(contains_repeated_words_or_phrases("нужно сделать нужно сделать", TranscriptionCheckSettings()))

    def test_nonconsecutive_repetitions_are_not_flagged(self):
        self.assertFalse(contains_repeated_words_or_phrases("да потом да завтра да", TranscriptionCheckSettings()))

    def test_configurable_repetition_threshold(self):
        self.assertFalse(contains_repeated_words_or_phrases("да да да", TranscriptionCheckSettings(repeat_min_count=4)))

    def test_confidence_threshold_is_strict(self):
        segments = [
            RecognizedSpeechSegment(TimeRange(0, 1), "Норма", -1.0),
            RecognizedSpeechSegment(TimeRange(1, 2), "Сомнительно", -1.01),
        ]
        issues = find_suspicious_fragments(segments)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].segment_index, 1)
        self.assertEqual(issues[0].reasons, ("LOW_AVG_LOGPROB",))

    def test_empty_model_result_has_no_segment_issues(self):
        # The response assembler must still return unrecognized for no text.
        self.assertEqual(find_suspicious_fragments([]), [])

    def test_whitespace_segments_are_ignored(self):
        segment = RecognizedSpeechSegment(TimeRange(0, 2), " \n", -1.5)
        self.assertEqual(find_suspicious_fragments([segment]), [])

    def test_normal_text_has_no_issues(self):
        segment = RecognizedSpeechSegment(TimeRange(0, 2), "Пришли отчёт завтра.", -0.5)
        self.assertEqual(find_suspicious_fragments([segment]), [])

    def test_multiple_reasons_do_not_delete_real_repetition(self):
        segment = RecognizedSpeechSegment(TimeRange(0, 3), "да да да", -1.1)
        issues = find_suspicious_fragments([segment])
        self.assertEqual(issues[0].reasons, ("TEXT_REPETITION", "LOW_AVG_LOGPROB"))
        self.assertEqual(segment.text, "да да да")

    def test_invalid_times_and_confidence_are_rejected(self):
        with self.assertRaises(ValueError):
            TimeRange(2, 1)
        with self.assertRaises(ValueError):
            RecognizedSpeechSegment(TimeRange(0, 1), "Текст", float("nan"))


if __name__ == "__main__":
    unittest.main()
