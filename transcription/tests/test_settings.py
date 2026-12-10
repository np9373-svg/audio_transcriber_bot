import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from transcription.src.settings import Settings


class SettingsTests(unittest.TestCase):
    def test_environment_controls_model_limits_and_checks(self):
        values = {
            'WHISPER_MODEL': '/models/large-v3', 'WHISPER_DEVICE': 'cpu',
            'WHISPER_COMPUTE_TYPE': 'int8', 'WHISPER_MODEL_DIR': '/models',
            'TRANSCRIPTION_TEMP_DIR': '/tmp/transcription-test',
            'MAX_FILE_BYTES': '1234', 'MAX_MULTIPART_OVERHEAD_BYTES': '2048',
            'MAX_DURATION_SECONDS': '60', 'TIMEOUT_RESERVE_SECONDS': '2',
            'REPEAT_MIN_COUNT': '4', 'REPEAT_MAX_PHRASE_WORDS': '3', 'AVG_LOGPROB_MIN': '-0.7',
        }
        with patch.dict(os.environ, values, clear=True), patch('transcription.src.settings.load_dotenv'):
            settings = Settings.from_env()
        self.assertEqual((settings.model, settings.device, settings.compute_type), ('/models/large-v3', 'cpu', 'int8'))
        self.assertEqual(settings.model_dir, '/models')
        self.assertEqual(settings.temp_dir, Path('/tmp/transcription-test'))
        self.assertEqual(settings.max_file_bytes, 1234)
        self.assertEqual(settings.max_multipart_overhead_bytes, 2048)
        self.assertEqual(settings.max_duration_seconds, 60)
        self.assertEqual(settings.timeout_reserve_seconds, 2)
        self.assertEqual(settings.checks.repeat_min_count, 4)
        self.assertEqual(settings.checks.repeat_max_phrase_words, 3)
        self.assertEqual(settings.checks.avg_logprob_min, -0.7)

    def test_invalid_configuration_fails_at_startup(self):
        for values in ({'max_file_bytes': 0}, {'max_duration_seconds': float('nan')},
                       {'timeout_reserve_seconds': -1}, {'max_multipart_overhead_bytes': -1}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Settings(**values)
