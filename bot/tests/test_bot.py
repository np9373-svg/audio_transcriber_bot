import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import UUID, uuid4

from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError, TelegramRetryAfter, TelegramServerError
from aiogram.methods import SendMessage
from aiogram.types import Message, Update
from aiogram import Bot, Dispatcher

from bot.src.handlers import Handlers, create_router
from bot.src.jobs import Admission, Executor
from bot.src.models import Address, Job, Outcome
from bot.src.responses import Responses, render, split_text
from bot.src.services import ServiceFailure
from bot.src.settings import Settings

ADDRESS = Address(123, 456)


def make_job():
    return Job(str(uuid4()), "file-id", ADDRESS, 10)


def audio_message(size=100, duration=10, kind="voice"):
    media = SimpleNamespace(file_id="file-id", file_size=size, duration=duration)
    return SimpleNamespace(chat=SimpleNamespace(id=123), message_id=456,
                           voice=media if kind == "voice" else None,
                           audio=media if kind == "audio" else None)


class HandlerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.admission = Mock()
        self.responses = SimpleNamespace(send=AsyncMock())
        self.handlers = Handlers(self.admission, self.responses)

    async def test_accepts_voice_audio_and_boundaries(self):
        for kind in ("voice", "audio"):
            with self.subTest(kind=kind):
                await self.handlers.audio(audio_message(20_000_000, 300, kind))
                job = self.admission.submit.call_args.args[0]
                self.assertEqual(str(UUID(job.job_id)), job.job_id)
                self.assertEqual(job.address, ADDRESS)
                self.assertEqual(job.duration_seconds, 300)
                self.assertEqual(job.file_id, "file-id")
        self.responses.send.assert_not_awaited()

    async def test_rejects_limits_without_admission(self):
        for size, duration, reason in ((20_000_001, 10, "FILE_TOO_LARGE"),
                                       (10, 301, "DURATION_EXCEEDED"),
                                       (20_000_001, 301, "both_limits")):
            await self.handlers.audio(audio_message(size, duration))
            self.assertEqual(self.responses.send.call_args.args[1].reason, reason)
        self.admission.submit.assert_not_called()

    async def test_missing_size_is_left_to_transcription(self):
        await self.handlers.audio(audio_message(size=None))
        self.admission.submit.assert_called_once()

    async def test_busy_and_admission_error(self):
        self.admission.submit.return_value = False
        await self.handlers.audio(audio_message())
        self.assertEqual(self.responses.send.call_args.args[1].reason, "SERVICE_BUSY")
        self.admission.submit.side_effect = RuntimeError("private detail")
        await self.handlers.audio(audio_message())
        self.assertEqual(self.responses.send.call_args.args[1].reason, "INTERNAL_ERROR")

    async def test_start_and_unsupported_do_not_submit(self):
        await self.handlers.start(audio_message())
        await self.handlers.unsupported(audio_message())
        self.assertEqual([c.args[1].reason for c in self.responses.send.call_args_list], ["start", "unsupported"])
        self.admission.submit.assert_not_called()

    async def test_real_router_rejects_document_and_routes_commands(self):
        dispatcher = Dispatcher()
        dispatcher.include_router(create_router(self.admission, self.responses))
        bot = Bot("123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk")
        base = {"message_id": 456, "date": 0, "chat": {"id": 123, "type": "private"}}
        cases = [
            ({"text": "/start", "entities": [{"type": "bot_command", "offset": 0, "length": 6}]}, "start"),
            ({"document": {"file_id": "x", "file_unique_id": "y", "mime_type": "audio/ogg"}}, "unsupported"),
            ({"text": "hello"}, "unsupported"),
            ({"photo": [{"file_id": "x", "file_unique_id": "y", "width": 1, "height": 1}]}, "unsupported"),
        ]
        try:
            for i, (extra, reason) in enumerate(cases):
                update = Update(update_id=i, message=Message.model_validate(base | extra))
                await dispatcher.feed_update(bot, update)
                self.assertEqual(self.responses.send.call_args.args[1].reason, reason)
            self.admission.submit.assert_not_called()
            update = Update(update_id=10, message=Message.model_validate(base | {
                "voice": {"file_id": "x", "file_unique_id": "y", "duration": 2}}))
            await dispatcher.feed_update(bot, update)
            self.admission.submit.assert_called_once()
        finally:
            await bot.session.close()


class ExecutorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.settings = Settings("token", temp_dir=Path(self.temp.name), download_timeout_seconds=0.02)

        async def download(file_id, destination, **kwargs):
            destination.write(b"audio")

        self.bot = SimpleNamespace(download=AsyncMock(side_effect=download))
        self.services = SimpleNamespace(transcribe=AsyncMock(return_value=("completed", "Весь текст <>&")),
                                        summarize=AsyncMock(return_value=("Тезис",)))
        self.responses = SimpleNamespace(send=AsyncMock())
        self.executor = Executor(self.bot, self.services, self.responses, self.settings)
        self.job = make_job()

    def assert_clean(self):
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])

    def outcome(self):
        self.assertEqual(self.responses.send.call_args.args[0], ADDRESS)
        self.assertEqual(self.responses.send.call_args.args[2], self.job.job_id)
        return self.responses.send.call_args.args[1]

    async def test_success_and_partial_keep_exact_text(self):
        for status in ("completed", "partial"):
            self.services.transcribe.return_value = (status, "Текст [неразборчивый фрагмент]")
            await self.executor.execute(self.job)
            self.assertEqual(self.outcome().status, status)
            self.assertEqual(self.outcome().text, self.services.transcribe.return_value[1])
            self.services.summarize.assert_awaited_with(self.job, self.outcome().text)
            self.assert_clean()

    async def test_summary_failures_keep_transcription_and_partial_warning(self):
        for error in (ServiceFailure("PROVIDER_UNAVAILABLE"), ServiceFailure("CLIENT_TIMEOUT"),
                      ServiceFailure("NETWORK_ERROR"), ValueError("secret provider response")):
            for status in ("completed", "partial"):
                self.services.transcribe.return_value = (status, "Распознанный текст")
                self.services.summarize.side_effect = error
                await self.executor.execute(self.job)
                outcome = self.outcome()
                self.assertEqual(outcome.text, "Распознанный текст")
                self.assertTrue(outcome.summary_error)
                self.assertIn("получить тезисы не удалось", render(outcome))
                self.assertNotIn("Тезисы составлены", render(outcome))
                self.assertNotIn("secret", render(outcome))
                self.assertEqual("Некоторые фрагменты" in render(outcome), status == "partial")
                self.assert_clean()

    async def test_unrecognized_never_summarizes_even_markers(self):
        for text in ("", "[неразборчивый фрагмент]"):
            self.services.transcribe.return_value = ("unrecognized", text)
            await self.executor.execute(self.job)
            self.assertEqual(self.outcome().reason, "unrecognized")
            self.assert_clean()
        self.services.summarize.assert_not_awaited()

    async def test_transcription_failures_never_summarize(self):
        for code in ("SERVICE_BUSY", "MODEL_UNAVAILABLE", "CLIENT_TIMEOUT", "NETWORK_ERROR", "INVALID_RESPONSE"):
            self.services.transcribe.side_effect = ServiceFailure(code)
            await self.executor.execute(self.job)
            self.assertEqual(self.outcome().reason, code)
            self.assert_clean()
        self.services.summarize.assert_not_awaited()

    async def test_download_error_and_total_timeout(self):
        async def stalled(*args, **kwargs):
            await asyncio.Event().wait()
        for effect in (OSError("download secret"), stalled):
            self.bot.download.side_effect = effect
            await self.executor.execute(self.job)
            self.assertEqual(self.outcome().reason, "DOWNLOAD_ERROR")
            self.assert_clean()
        self.services.transcribe.assert_not_awaited()
        self.services.summarize.assert_not_awaited()

    async def test_cancellation_cleans_file_and_slot(self):
        started = asyncio.Event()
        async def stalled(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()
        self.services.transcribe.side_effect = stalled
        admission = Admission(self.executor)
        self.assertTrue(admission.submit(self.job))
        await started.wait()
        self.assertFalse(admission.submit(make_job()))
        await admission.close()
        self.assertIsNone(admission.task)
        self.assert_clean()

    async def test_delivery_failure_still_cleans_and_does_not_repeat_services(self):
        self.responses.send.return_value = False
        await self.executor.execute(self.job)
        self.services.transcribe.assert_awaited_once()
        self.services.summarize.assert_awaited_once()
        self.assert_clean()


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_atomic_slot_and_release_after_error(self):
        gate = asyncio.Event()
        async def execute(job):
            await gate.wait()
            raise RuntimeError("failure")
        admission = Admission(SimpleNamespace(execute=execute))
        job = make_job()
        self.assertTrue(admission.submit(job))
        self.assertFalse(admission.submit(job))
        task = admission.task
        gate.set()
        await task
        self.assertIsNone(admission.task)
        self.assertTrue(admission.submit(job))
        await admission.close()

    async def test_task_creation_failure_releases_slot(self):
        admission = Admission(SimpleNamespace(execute=AsyncMock()))
        with patch("bot.src.jobs.asyncio.create_task", side_effect=RuntimeError("failure")):
            with self.assertRaises(RuntimeError):
                admission.submit(make_job())
        self.assertIsNone(admission.task)
        self.assertTrue(admission.submit(make_job()))
        await admission.close()

    async def test_handlers_remain_responsive_while_job_waits(self):
        gate = asyncio.Event()
        executor = SimpleNamespace(execute=AsyncMock(side_effect=lambda job: None))
        async def execute(job):
            await gate.wait()
        executor.execute.side_effect = execute
        admission = Admission(executor)
        responses = SimpleNamespace(send=AsyncMock())
        handlers = Handlers(admission, responses)
        await handlers.audio(audio_message())
        try:
            await asyncio.wait_for(handlers.start(audio_message()), 1)
            await asyncio.wait_for(handlers.unsupported(audio_message()), 1)
            await asyncio.wait_for(handlers.audio(audio_message()), 1)
            self.assertEqual([c.args[1].reason for c in responses.send.call_args_list],
                             ["start", "unsupported", "SERVICE_BUSY"])
        finally:
            await admission.close()


class ResponseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bot = SimpleNamespace(send_message=AsyncMock())
        self.sleep = AsyncMock()
        self.responses = Responses(self.bot, self.sleep)

    async def test_split_preserves_all_content_and_unicode_budget(self):
        for text in ("я" * 10000, "😀" * 5000, "абзац\n\n" * 2000, "слово. " * 2000,
                     "<b>_[]&</b>\n" * 1200):
            parts = list(split_text(text))
            self.assertEqual("".join(parts), text)
            self.assertTrue(all(0 < len(p.encode("utf-16-le")) // 2 <= 4096 for p in parts))

    async def test_retry_after_network_and_server_errors(self):
        method = SendMessage(chat_id=123, text="test")
        for error, delay in ((TelegramNetworkError(method=method, message="secret"), 2),
                             (TelegramRetryAfter(method=method, message="secret", retry_after=5), 5),
                             (TelegramServerError(method=method, message="secret"), 2)):
            self.bot.send_message.reset_mock()
            self.sleep.reset_mock()
            self.bot.send_message.side_effect = [error, Mock()]
            self.assertTrue(await self.responses.send(ADDRESS, Outcome(reason="start")))
            self.assertEqual(self.bot.send_message.await_count, 2)
            self.sleep.assert_awaited_once_with(delay)

    async def test_retry_exhausted_stops_chunks_and_logs_metadata_only(self):
        error = TelegramNetworkError(method=SendMessage(chat_id=123, text="secret transcript"), message="secret token")
        self.bot.send_message.side_effect = [Mock(), error, error]
        with self.assertLogs("bot.src.responses", level="WARNING") as logs:
            success = await self.responses.send(ADDRESS, Outcome(text="secret transcript " * 1000), "job-123")
        self.assertFalse(success)
        self.assertEqual(self.bot.send_message.await_count, 3)
        self.assertIn("part=2", "".join(logs.output))
        self.assertIn("job_id=job-123", "".join(logs.output))
        self.assertNotIn("secret", "".join(logs.output))
        calls = self.bot.send_message.call_args_list
        self.assertEqual(calls[1].kwargs["text"], calls[2].kwargs["text"])
        self.assertNotEqual(calls[0].kwargs["text"], calls[1].kwargs["text"])

    async def test_permanent_error_is_not_retried(self):
        self.bot.send_message.side_effect = TelegramBadRequest(method=SendMessage(chat_id=123, text="x"), message="bad")
        self.assertFalse(await self.responses.send(ADDRESS, Outcome(text="a" * 10000)))
        self.bot.send_message.assert_awaited_once()
        self.sleep.assert_not_awaited()

    async def test_plain_text_and_reply_address(self):
        outcome = Outcome(status="completed", text="<b>&_😀", key_points=("первый", "второй"))
        await self.responses.send(ADDRESS, outcome)
        call = self.bot.send_message.call_args.kwargs
        self.assertEqual(call["parse_mode"], None)
        self.assertEqual(call["chat_id"], 123)
        self.assertEqual(call["reply_parameters"].message_id, 456)
        self.assertIn(outcome.text, call["text"])
        self.assertIn("• первый\n• второй", call["text"])


class SettingsTests(unittest.TestCase):
    def test_bad_values_fail_early(self):
        for kwargs in ({"token": ""}, {"summary_timeout_seconds": -1},
                       {"download_timeout_seconds": float("nan")},
                       {"transcription_url": "ftp://localhost"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Settings(**({"token": "token"} | kwargs))
