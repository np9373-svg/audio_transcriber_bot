"""One streaming HTTP request per stage; ClientTimeout bounds the whole request."""
import asyncio
from pathlib import Path

import aiohttp

from .models import Job
from .settings import Settings


class ServiceFailure(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class Services:
    def __init__(self, session: aiohttp.ClientSession, settings: Settings):
        self.session = session
        self.settings = settings

    async def _post(self, url, job, timeout, **kwargs):
        try:
            # asyncio.timeout also bounds body decoding and custom/test transports.
            async with asyncio.timeout(timeout):
                async with self.session.post(
                    url, headers={"X-Request-ID": job.job_id},
                    timeout=aiohttp.ClientTimeout(total=timeout), allow_redirects=False, **kwargs,
                ) as response:
                    body = await response.json()
                    if not isinstance(body, dict):
                        raise ServiceFailure("INVALID_RESPONSE")
                    if not 200 <= response.status < 300:
                        error = body.get("error")
                        code = error.get("code") if isinstance(error, dict) else None
                        raise ServiceFailure(code if isinstance(code, str) else "SERVICE_ERROR")
                    if body.get("request_id") != job.job_id:
                        raise ServiceFailure("INVALID_RESPONSE")
                    return body
        except TimeoutError as exc:
            raise ServiceFailure("CLIENT_TIMEOUT") from exc
        except (aiohttp.ClientError, OSError) as exc:
            raise ServiceFailure("NETWORK_ERROR") from exc
        except (ValueError, TypeError) as exc:
            raise ServiceFailure("INVALID_RESPONSE") from exc

    async def transcribe(self, job: Job, path: Path):
        with path.open("rb") as audio:
            form = aiohttp.FormData()
            # aiohttp's IOBasePayload reads in chunks via the executor.
            form.add_field("file", audio, filename="audio.upload", content_type="application/octet-stream")
            body = await self._post(
                self.settings.transcription_url.rstrip("/") + "/v1/transcriptions", job,
                job.duration_seconds + self.settings.transcription_reserve_seconds, data=form,
            )
        if body.get("status") not in {"completed", "partial", "unrecognized"} or not isinstance(body.get("text"), str):
            raise ServiceFailure("INVALID_RESPONSE")
        return body["status"], body["text"]

    async def summarize(self, job: Job, text: str):
        body = await self._post(
            self.settings.summarization_url.rstrip("/") + "/v1/summaries", job,
            self.settings.summary_timeout_seconds, json={"text": text},
        )
        points = body.get("key_points")
        if not isinstance(points, list) or not points or any(not isinstance(p, str) or not p.strip() for p in points):
            raise ServiceFailure("INVALID_RESPONSE")
        return tuple(points)
