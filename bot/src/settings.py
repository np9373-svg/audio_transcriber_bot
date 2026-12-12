import math
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    token: str
    transcription_url: str = "http://127.0.0.1:8001"
    summarization_url: str = "http://127.0.0.1:8002"
    transcription_reserve_seconds: float = 30
    summary_timeout_seconds: float = 130
    download_timeout_seconds: float = 60
    temp_dir: Path = Path("/tmp/audio-bot")

    def __post_init__(self):
        if not self.token.strip():
            raise ValueError("TELEGRAM_BOT_TOKEN is required")
        for name in ("transcription_reserve_seconds", "summary_timeout_seconds", "download_timeout_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("transcription_url", "summarization_url"):
            value = urlsplit(getattr(self, name))
            if value.scheme not in {"http", "https"} or not value.netloc or value.query or value.fragment:
                raise ValueError(f"Invalid {name}")

    @classmethod
    def from_env(cls):
        load_dotenv(ROOT / ".env")
        return cls(
            token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
            transcription_url=os.getenv("BOT_TRANSCRIPTION_URL", "http://127.0.0.1:8001").rstrip("/"),
            summarization_url=os.getenv("BOT_SUMMARIZATION_URL", "http://127.0.0.1:8002").rstrip("/"),
            transcription_reserve_seconds=float(os.getenv("BOT_TRANSCRIPTION_RESERVE_SECONDS", "30")),
            summary_timeout_seconds=float(os.getenv("BOT_SUMMARY_TIMEOUT_SECONDS", "130")),
            download_timeout_seconds=float(os.getenv("BOT_DOWNLOAD_TIMEOUT_SECONDS", "60")),
            temp_dir=Path(os.getenv("BOT_TEMP_DIR", "/tmp/audio-bot")),
        )
