"""Environment settings; local runs also read the repository's .env."""

import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from .transcription_checks import TranscriptionCheckSettings


@dataclass(frozen=True)
class Settings:
    model: str = "large-v3"
    device: str = "cuda"
    compute_type: str = "float16"
    model_dir: str | None = None
    temp_dir: Path = field(default_factory=lambda: Path(tempfile.gettempdir()) / "audio-transcription")
    max_file_bytes: int = 20_000_000
    max_multipart_overhead_bytes: int = 65_536
    max_duration_seconds: float = 300
    timeout_reserve_seconds: float = 10
    checks: TranscriptionCheckSettings = field(default_factory=TranscriptionCheckSettings)

    def __post_init__(self):
        if self.max_file_bytes <= 0 or self.max_multipart_overhead_bytes <= 0:
            raise ValueError("Size limits must be positive")
        for value in (self.max_duration_seconds, self.timeout_reserve_seconds):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Duration and reserve must be finite and positive")

    @classmethod
    def from_env(cls):
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        return cls(
            model=os.getenv("WHISPER_MODEL", "large-v3"),
            device=os.getenv("WHISPER_DEVICE", "cuda"),
            compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "float16"),
            model_dir=os.getenv("WHISPER_MODEL_DIR") or None,
            temp_dir=Path(os.getenv("TRANSCRIPTION_TEMP_DIR", str(Path(tempfile.gettempdir()) / "audio-transcription"))),
            max_file_bytes=int(os.getenv("MAX_FILE_BYTES", "20000000")),
            max_multipart_overhead_bytes=int(os.getenv("MAX_MULTIPART_OVERHEAD_BYTES", "65536")),
            max_duration_seconds=float(os.getenv("MAX_DURATION_SECONDS", "300")),
            timeout_reserve_seconds=float(os.getenv("TIMEOUT_RESERVE_SECONDS", "10")),
            checks=TranscriptionCheckSettings(
                repeat_min_count=int(os.getenv("REPEAT_MIN_COUNT", "3")),
                repeat_max_phrase_words=int(os.getenv("REPEAT_MAX_PHRASE_WORDS", "5")),
                avg_logprob_min=float(os.getenv("AVG_LOGPROB_MIN", "-1.0")),
            ),
        )
