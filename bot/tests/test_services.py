"""Exercise real HTTP/multipart and orchestration against local service doubles; no LLM/Telegram."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import aiohttp
from aiohttp import web

from bot.src.jobs import Executor
from bot.src.models import Address, Job
from bot.src.responses import Responses
from bot.src.services import ServiceFailure, Services
from bot.src.settings import Settings


class HTTPTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "fixture.ogg"
        self.path.write_bytes(b"audio" * 40000)
        self.job = Job(str(uuid4()), "telegram-file", Address(1, 2), 10)
        self.calls = []
        self.mode = "success"
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        app = web.Application()
        app.router.add_post("/v1/transcriptions", self.transcribe)
        app.router.add_post("/v1/summaries", self.summarize)
        self.runner = web.AppRunner(app, shutdown_timeout=0.1)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = self.runner.addresses[0][1]
        url = f"http://127.0.0.1:{port}"
        self.settings = Settings("token", transcription_url=url, summarization_url=url,
                                 temp_dir=Path(self.temp.name) / "downloads", summary_timeout_seconds=0.03)
        self.session = aiohttp.ClientSession()
        self.services = Services(self.session, self.settings)

    async def asyncTearDown(self):
        self.release.set()
        await self.session.close()
        await self.runner.cleanup()

    async def transcribe(self, request):
        self.calls.append(("transcribe", request.headers.get("X-Request-ID")))
        reader = await request.multipart()
        field = await reader.next()
        self.assertEqual(field.name, "file")
        self.assertIsNotNone(field.filename)
        chunks = []
        while data := await field.read_chunk(8192):
            chunks.append(data)
        self.assertEqual(b"".join(chunks), self.path.read_bytes())
        self.assertGreater(len(chunks), 1)
        self.assertIsNone(await reader.next())
        if self.mode == "busy":
            return web.json_response({"error": {"code": "SERVICE_BUSY", "message": "secret"}}, status=503)
        if self.mode == "transcribe_timeout":
            self.entered.set()
            await self.release.wait()
        if self.mode == "transcribe_redirect":
            raise web.HTTPTemporaryRedirect("/v1/summaries")
        status = "partial" if self.mode == "provider_failure" else "completed"
        return web.json_response({"request_id": self.job.job_id, "status": status,
                                  "text": "Полный текст [неразборчивый фрагмент]"})

    async def summarize(self, request):
        self.calls.append(("summarize", request.headers.get("X-Request-ID")))
        self.summary_input = await request.json()
        if self.mode == "provider_failure":
            return web.json_response({"request_id": self.job.job_id, "error": {
                "code": "PROVIDER_UNAVAILABLE", "message": "secret provider details"}}, status=503)
        if self.mode == "summary_timeout":
            self.entered.set()
            await self.release.wait()
        if self.mode == "malformed":
            return web.Response(text="not json", content_type="application/json")
        if self.mode == "invalid_body":
            return web.json_response([])
        points = [] if self.mode == "empty_points" else ["Тезис"]
        request_id = str(uuid4()) if self.mode == "wrong_id" else self.job.job_id
        return web.json_response({"request_id": request_id, "key_points": points})

    async def test_real_multipart_contract_and_summary(self):
        status, text = await self.services.transcribe(self.job, self.path)
        self.assertEqual(status, "completed")
        self.assertEqual(await self.services.summarize(self.job, text), ("Тезис",))
        self.assertEqual(self.summary_input, {"text": text})
        self.assertEqual(self.calls, [("transcribe", self.job.job_id), ("summarize", self.job.job_id)])

    async def test_http_busy_error_code(self):
        self.mode = "busy"
        with self.assertRaises(ServiceFailure) as caught:
            await self.services.transcribe(self.job, self.path)
        self.assertEqual(caught.exception.code, "SERVICE_BUSY")
        self.assertEqual(len(self.calls), 1)

    async def test_invalid_summary_responses(self):
        for mode in ("wrong_id", "malformed", "empty_points", "invalid_body"):
            self.mode = mode
            with self.subTest(mode=mode), self.assertRaises(ServiceFailure) as caught:
                await self.services.summarize(self.job, "текст")
            self.assertEqual(caught.exception.code, "INVALID_RESPONSE")
        self.assertEqual(len(self.calls), 4)

    async def test_total_summary_timeout_no_retries(self):
        self.mode = "summary_timeout"
        with self.assertRaises(ServiceFailure) as caught:
            await self.services.summarize(self.job, "текст")
        self.assertEqual(caught.exception.code, "CLIENT_TIMEOUT")
        self.assertEqual(len(self.calls), 1)

    async def test_transcription_total_timeout_uses_duration_plus_reserve(self):
        self.mode = "transcribe_timeout"
        settings = Settings("token", transcription_url=self.settings.transcription_url,
                            transcription_reserve_seconds=0.02)
        services = Services(self.session, settings)
        job = Job(self.job.job_id, "file", self.job.address, 0.01)
        started = asyncio.get_running_loop().time()
        with self.assertRaises(ServiceFailure) as caught:
            await services.transcribe(job, self.path)
        elapsed = asyncio.get_running_loop().time() - started
        self.assertEqual(caught.exception.code, "CLIENT_TIMEOUT")
        self.assertGreaterEqual(elapsed, 0.025)
        self.assertLess(elapsed, 1)
        self.assertEqual(len(self.calls), 1)

    async def test_redirect_is_not_followed(self):
        self.mode = "transcribe_redirect"
        with self.assertRaises(ServiceFailure):
            await self.services.transcribe(self.job, self.path)
        self.assertEqual(len(self.calls), 1)

    async def test_provider_down_end_to_end_returns_partial_transcript(self):
        self.mode = "provider_failure"
        async def download(file_id, destination, **kwargs):
            destination.write(self.path.read_bytes())
        telegram = SimpleNamespace(download=AsyncMock(side_effect=download), send_message=AsyncMock())
        executor = Executor(telegram, self.services, Responses(telegram), self.settings)
        await executor.execute(self.job)
        text = "".join(c.kwargs["text"] for c in telegram.send_message.call_args_list)
        self.assertIn("Полный текст [неразборчивый фрагмент]", text)
        self.assertIn("Некоторые фрагменты", text)
        self.assertIn("получить тезисы не удалось", text)
        self.assertNotIn("secret", text)
        self.assertNotIn("Тезисы составлены", text)
        self.assertEqual(list(self.settings.temp_dir.iterdir()), [])
        self.assertEqual(self.calls, [("transcribe", self.job.job_id), ("summarize", self.job.job_id)])

    async def test_connection_failure(self):
        # Closed listener guarantees ECONNREFUSED without depending on external services.
        await self.runner.cleanup()
        with self.assertRaises(ServiceFailure) as caught:
            await self.services.summarize(self.job, "текст")
        self.assertEqual(caught.exception.code, "NETWORK_ERROR")
