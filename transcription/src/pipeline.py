"""One decode, one model pass, checks, and assembly. Runs in the model process."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from .transcription_checks import RecognizedSpeechSegment, SuspiciousFragment, TimeRange, find_suspicious_fragments


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


@dataclass
class AudioProcessing:
    request_id: UUID
    language: str = "ru"
    file_path: Path | None = None
    file_size_bytes: int = 0
    audio_samples: Any = None
    sample_rate_hz: int | None = None
    duration_seconds: float | None = None
    segments: list | None = None
    suspicious_fragments: list[SuspiciousFragment] | None = None
    text: str | None = None
    status: str | None = None

    def clear(self):
        self.audio_samples = self.segments = self.suspicious_fragments = None
        self.file_path = None


def decode_audio(job, settings):
    import av
    import numpy as np

    try:
        with av.open(str(job.file_path)) as container:
            formats = set(container.format.name.split(","))
            audio = list(container.streams.audio)
            # Cover art is metadata, but actual video is not accepted.
            if any(not (int(stream.disposition) & 0x400) for stream in container.streams.video):
                raise ServiceError(415, "UNSUPPORTED_FORMAT", "Видео не поддерживается")
            allowed = (
                ("ogg" in formats and audio and audio[0].codec_context.name == "opus")
                or ("mp3" in formats and audio and audio[0].codec_context.name in {"mp3", "mp3float"})
                or (formats & {"mov", "mp4", "m4a", "aac"} and audio and audio[0].codec_context.name == "aac")
            )
            if not audio:
                raise ServiceError(400, "INVALID_AUDIO", "В файле нет аудиодорожки")
            if not allowed or len(audio) != 1:
                raise ServiceError(415, "UNSUPPORTED_FORMAT", "Поддерживаются OGG/Opus, MP3 и M4A/AAC")
            job.sample_rate_hz = rate = 16_000
            # A bounded, single backing array; duration is measured from decoded samples.
            samples = np.empty(int(settings.max_duration_seconds * rate) + 1, dtype=np.float32)
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=rate)
            count = 0

            def append(frames):
                nonlocal count
                for frame in frames:
                    values = frame.to_ndarray().reshape(-1)
                    end = count + len(values)
                    if end > settings.max_duration_seconds * rate:
                        raise ServiceError(422, "DURATION_EXCEEDED", f"Длительность аудио превышает {settings.max_duration_seconds:g} секунд")
                    samples[count:end] = values
                    count = end

            for frame in container.decode(audio[0]):
                frame.pts = None
                append(resampler.resample(frame))
            append(resampler.resample(None))
            if count == 0:
                raise ServiceError(400, "INVALID_AUDIO", "Не удалось декодировать аудио")
            job.audio_samples = samples[:count]
            job.duration_seconds = count / rate
    except ServiceError:
        raise
    except (av.error.FFmpegError, ValueError, EOFError) as exc:
        raise ServiceError(400, "INVALID_AUDIO", "Не удалось декодировать аудио") from exc


def recognize(job, model, settings):
    iterator = None
    try:
        iterator, _ = model.transcribe(
            job.audio_samples, language=job.language, condition_on_previous_text=False,
            vad_filter=False, word_timestamps=False,
        )
        job.segments = list(iterator)
    finally:
        if iterator is not None and hasattr(iterator, "close"):
            iterator.close()
    # Keep one wrapper per original segment, including empty ones, so indices do not shift.
    wrapped = [RecognizedSpeechSegment(TimeRange(s.start, s.end), s.text, s.avg_logprob)
               if s.text.strip() else RecognizedSpeechSegment(TimeRange(0, 1), "", 0)
               for s in job.segments]
    job.suspicious_fragments = find_suspicious_fragments(wrapped, settings.checks)
    bad = {fragment.segment_index for fragment in job.suspicious_fragments}
    parts = []
    good = 0
    for index, segment in enumerate(job.segments):
        if not segment.text.strip():
            continue
        if index in bad:
            parts.append("[неразборчивый фрагмент]")
        else:
            parts.append(segment.text.strip())
            good += 1
    job.text = " ".join(parts)
    job.status = "unrecognized" if not good else "partial" if bad else "completed"
    return {"request_id": str(job.request_id), "status": job.status, "text": job.text}
