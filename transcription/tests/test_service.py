"""HTTP and process integration tests without Docker or model downloads."""

import asyncio
import io
import os
import signal
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import av
import httpx
import numpy as np

from transcription.src.main import create_app
from transcription.src.pipeline import AudioProcessing, ServiceError, decode_audio, recognize
from transcription.src.settings import Settings
from transcription.src.worker import ModelWorker


REQUEST_ID = str(uuid4())


def encoded_audio(format="mp3", codec="libmp3lame", seconds=0.1):
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format=format) as container:
        stream = container.add_stream(codec, rate=48000)
        stream.layout = "mono"
        values = np.zeros((1, int(48000 * seconds)), dtype=np.float32)
        frame = av.AudioFrame.from_ndarray(values, format="fltp", layout="mono")
        frame.sample_rate = 48000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buffer.getvalue()


def segment(text, confidence=-0.2, start=0, end=0.05):
    return SimpleNamespace(start=start, end=end, text=text, avg_logprob=confidence)


class FakeModel:
    def transcribe(self, audio, **kwargs):
        return iter([segment(" Проверочный текст. ")]), None


class HangingModel:
    def transcribe(self, audio, **kwargs):
        def segments():
            time.sleep(60)
            yield segment("Не должен вернуться")
        return segments(), None


def fake_model_factory(settings):
    return FakeModel()


def hanging_model_factory(settings):
    return HangingModel()


def failed_model_factory(settings):
    raise RuntimeError("Private model path must never be in HTTP response")


class FakeWorker:
    ready = True

    def __init__(self):
        self.calls = 0
        self.entered = asyncio.Event()
        self.release = None
        self.error = None

    async def start(self):
        pass

    async def close(self):
        pass

    async def transcribe(self, request_id, path, size):
        self.calls += 1
        self.entered.set()
        assert path.is_file() and path.stat().st_size == size
        if self.release is not None:
            await self.release.wait()
        if self.error:
            raise self.error
        return {"request_id": request_id, "status": "completed", "text": "Текст"}


class PipelineTests(unittest.TestCase):
    def test_statuses_and_original_indices(self):
        cases = [
            ([], "unrecognized", ""),
            ([segment(" ", start=0, end=0)], "unrecognized", ""),
            ([segment(" Хорошо ")], "completed", "Хорошо"),
            ([segment("да да да", -1.5)], "unrecognized", "[неразборчивый фрагмент]"),
            ([segment(" "), segment(" да да да ", -1.5), segment(" Хвост "), segment("плохо", -1.1)],
             "partial", "[неразборчивый фрагмент] Хвост [неразборчивый фрагмент]"),
        ]
        for segments, status, text in cases:
            with self.subTest(status=status, text=text):
                class Model:
                    def transcribe(self, samples, **kwargs):
                        self.kwargs = kwargs
                        return iter(segments), None
                model = Model()
                job = AudioProcessing(uuid4(), audio_samples=np.zeros(1600))
                result = recognize(job, model, Settings())
                self.assertEqual(result["status"], status)
                self.assertEqual(result["text"], text)
                self.assertEqual(job.segments, segments)
                self.assertEqual(model.kwargs, dict(language="ru", condition_on_previous_text=False,
                                                    vad_filter=False, word_timestamps=False))
                if status == "partial":
                    self.assertEqual([x.segment_index for x in job.suspicious_fragments], [1, 3])
                    self.assertEqual(job.suspicious_fragments[0].reasons, ("TEXT_REPETITION", "LOW_AVG_LOGPROB"))

    def test_iterator_exception_closes_iterator(self):
        closed = []
        class Model:
            def transcribe(self, *args, **kwargs):
                def generate():
                    try:
                        yield segment("начало")
                        raise RuntimeError("inference failed")
                    finally:
                        closed.append(True)
                return generate(), None
        with self.assertRaises(RuntimeError):
            recognize(AudioProcessing(uuid4()), Model(), Settings())
        self.assertEqual(closed, [True])

    def test_decode_formats_by_content_and_actual_duration(self):
        for format, codec in [("mp3", "libmp3lame"), ("ogg", "libopus"), ("ipod", "aac"), ("adts", "aac")]:
            with self.subTest(format=format), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "misleading.zip"
                path.write_bytes(encoded_audio(format, codec))
                job = AudioProcessing(uuid4(), file_path=path)
                decode_audio(job, Settings())
                self.assertEqual(job.sample_rate_hz, 16000)
                self.assertGreater(job.duration_seconds, 0)
                self.assertLess(job.duration_seconds, 1)
                self.assertEqual(job.audio_samples.dtype, np.float32)

    def test_invalid_unsupported_and_duration(self):
        cases = [(b"not audio", "INVALID_AUDIO", 300),
                 (encoded_audio("wav", "pcm_s16le"), "UNSUPPORTED_FORMAT", 300),
                 (encoded_audio(seconds=0.5), "DURATION_EXCEEDED", 0.1)]
        for data, code, limit in cases:
            with self.subTest(code=code), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "audio"
                path.write_bytes(data)
                with self.assertRaises(ServiceError) as error:
                    decode_audio(AudioProcessing(uuid4(), file_path=path), Settings(max_duration_seconds=limit))
                self.assertEqual(error.exception.code, code)


class HttpTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.settings = Settings(temp_dir=Path(self.folder.name))
        self.worker = FakeWorker()
        self.app = create_app(self.settings, self.worker)
        self.lifespan = self.app.router.lifespan_context(self.app)
        await self.lifespan.__aenter__()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.lifespan.__aexit__(None, None, None)
        self.folder.cleanup()

    async def post(self, **kwargs):
        kwargs.setdefault("headers", {"X-Request-ID": REQUEST_ID})
        kwargs.setdefault("files", {"file": ("audio.mp3", b"audio", "audio/mpeg")})
        return await self.client.post("/v1/transcriptions", **kwargs)

    def assert_clean(self):
        self.assertFalse(self.app.state.busy)
        self.assertEqual(list(Path(self.folder.name).iterdir()), [])

    async def test_success_and_cleanup(self):
        response = await self.post()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"request_id": REQUEST_ID, "status": "completed", "text": "Текст"})
        self.assert_clean()

    async def test_validation_contract(self):
        cases = [
            ({"headers": {}}, 422, "INVALID_REQUEST"),
            ({"headers": {"X-Request-ID": "invalid"}}, 422, "INVALID_REQUEST"),
            ({"files": {"other": ("a", b"x")}}, 422, "INVALID_REQUEST"),
            ({"files": {"file": (None, "x")}}, 422, "INVALID_REQUEST"),
            ({"files": {"file": ("a", b"")}}, 400, "EMPTY_FILE"),
            ({"data": {"language": "en"}}, 422, "UNSUPPORTED_LANGUAGE"),
            ({"files": [("file", ("a", b"x")), ("file", ("b", b"y"))]}, 422, "INVALID_REQUEST"),
            ({"files": {"language": ("a", b"ru")}}, 422, "INVALID_REQUEST"),
        ]
        for kwargs, status, code in cases:
            with self.subTest(code=code, kwargs=kwargs):
                response = await self.post(**kwargs)
                self.assertEqual(response.status_code, status, response.text)
                self.assertEqual(response.json()["error"]["code"], code)
                self.assertFalse(response.json()["error"]["retryable"])
                self.assert_clean()
        self.assertEqual(self.worker.calls, 0)

    async def test_stream_without_content_length_and_limits(self):
        app = create_app(replace(self.settings, max_file_bytes=3), self.worker)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            body = b'--abc\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n\r\n1234\r\n--abc--\r\n'
            async def chunks():
                for byte in body:
                    yield bytes([byte])
            response = await client.post("/v1/transcriptions", headers={"X-Request-ID": REQUEST_ID,
                                         "Content-Type": "multipart/form-data; boundary=abc"}, content=chunks())
            self.assertEqual(response.status_code, 413)
            self.assertEqual(response.json()["error"]["code"], "FILE_TOO_LARGE")
        self.assert_clean()

    async def test_overhead_and_truncated_form(self):
        bodies = [
            b'--abc\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n\r\ndata',
            b'x' * (self.settings.max_multipart_overhead_bytes + 1),
        ]
        for body in bodies:
            response = await self.client.post("/v1/transcriptions", headers={"X-Request-ID": REQUEST_ID,
                                              "Content-Type": "multipart/form-data; boundary=abc"}, content=body)
            self.assertEqual(response.status_code, 422, response.text)
            self.assert_clean()

    async def test_busy_does_not_consume_body_or_release_foreign_slot(self):
        self.worker.release = asyncio.Event()
        first = asyncio.create_task(self.post())
        await self.worker.entered.wait()
        read = []
        async def chunks():
            read.append(True)
            yield b"must not be consumed"
        response = await self.client.post("/v1/transcriptions", headers={"X-Request-ID": str(uuid4())}, content=chunks())
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "SERVICE_BUSY")
        self.assertEqual(response.headers["Retry-After"], "1")
        self.assertEqual(read, [])
        self.assertTrue(self.app.state.busy)
        self.worker.release.set()
        self.assertEqual((await first).status_code, 200)
        self.assert_clean()

    async def test_unavailable_and_errors_cleanup(self):
        self.worker.ready = False
        self.assertEqual((await self.post()).json()["error"]["code"], "MODEL_UNAVAILABLE")
        self.worker.ready = True
        for error, code in [(ServiceError(504, "PROCESSING_TIMEOUT", "Время"), "PROCESSING_TIMEOUT"),
                            (RuntimeError("SECRET /private/path"), "INTERNAL_ERROR")]:
            self.worker.error = error
            response = await self.post()
            self.assertEqual(response.json()["error"]["code"], code)
            self.assertTrue(response.json()["error"]["retryable"])
            self.assertNotIn("SECRET", response.text)
            self.assert_clean()

    async def test_cancelled_request_cleanup(self):
        self.worker.release = asyncio.Event()
        task = asyncio.create_task(self.post())
        await self.worker.entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assert_clean()

    async def test_startup_removes_only_owned_files(self):
        folder = Path(self.folder.name)
        (folder / "transcription-old.upload").touch()
        (folder / "keep.txt").touch()
        app = create_app(self.settings, FakeWorker())
        async with app.router.lifespan_context(app):
            self.assertEqual([p.name for p in folder.iterdir()], ["keep.txt"])


class ProcessTests(unittest.IsolatedAsyncioTestCase):
    async def test_console_interrupt_is_owned_by_http_process(self):
        worker = ModelWorker(Settings(), fake_model_factory)
        await worker.start()
        try:
            os.kill(worker.process.pid, signal.SIGINT)
            await asyncio.sleep(0.05)
            self.assertTrue(worker.process.is_alive())
            worker.connection.send(None)
            await asyncio.to_thread(worker.process.join, 2)
            self.assertEqual(worker.process.exitcode, 0)
        finally:
            await worker.close()

    async def test_reuses_model_process_and_cleans_state_after_bad_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            worker = ModelWorker(Settings(temp_dir=Path(folder)), fake_model_factory)
            await worker.start()
            try:
                self.assertTrue(worker.ready)
                pid = worker.process.pid
                path = Path(folder) / "audio"
                path.write_bytes(b"corrupt")
                with self.assertRaises(ServiceError) as error:
                    await worker.transcribe(REQUEST_ID, path, path.stat().st_size)
                self.assertEqual(error.exception.code, "INVALID_AUDIO")
                path.write_bytes(encoded_audio())
                for _ in range(2):
                    result = await worker.transcribe(REQUEST_ID, path, path.stat().st_size)
                    self.assertEqual(result["status"], "completed")
                    self.assertEqual(worker.process.pid, pid)
            finally:
                await worker.close()
            self.assertIsNone(worker.process)

    async def test_timeout_kills_inference_then_recovers(self):
        with tempfile.TemporaryDirectory() as folder:
            settings = Settings(temp_dir=Path(folder), timeout_reserve_seconds=0.05)
            worker = ModelWorker(settings, hanging_model_factory)
            await worker.start()
            old_process = worker.process
            app = create_app(settings, worker)
            path = Path(folder) / "source.mp3"
            path.write_bytes(encoded_audio())
            try:
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                    response = await client.post("/v1/transcriptions", headers={"X-Request-ID": REQUEST_ID},
                                                 files={"file": ("a.mp3", path.read_bytes())})
                self.assertEqual(response.status_code, 504, response.text)
                # Process.close() means join completed, rather than only ceasing to await.
                self.assertTrue(old_process._closed)
                self.assertFalse(app.state.busy)
                self.assertEqual(list(Path(folder).glob("transcription-*.upload")), [])
                await worker.restart_task
                self.assertTrue(worker.ready)
            finally:
                await worker.close()

    async def test_cancellation_kills_process(self):
        with tempfile.TemporaryDirectory() as folder:
            worker = ModelWorker(Settings(temp_dir=Path(folder)), hanging_model_factory)
            await worker.start()
            old_process = worker.process
            path = Path(folder) / "audio.mp3"
            path.write_bytes(encoded_audio())
            try:
                task = asyncio.create_task(worker.transcribe(REQUEST_ID, path, path.stat().st_size))
                await asyncio.sleep(0.1)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertTrue(old_process._closed)
                await worker.restart_task
            finally:
                await worker.close()

    async def test_model_load_failure_is_unavailable(self):
        worker = ModelWorker(Settings(), failed_model_factory)
        await worker.start()
        self.assertFalse(worker.ready)
        await worker.close()


if __name__ == "__main__":
    unittest.main()
