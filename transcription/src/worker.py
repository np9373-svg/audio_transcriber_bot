"""Persistent model process. Termination stops native inference as well as Python."""

import asyncio
import logging
import multiprocessing
import signal
import time
from pathlib import Path
from uuid import UUID

from .pipeline import AudioProcessing, ServiceError, decode_audio, recognize

logger = logging.getLogger(__name__)


def load_model(settings):
    from faster_whisper import WhisperModel
    return WhisperModel(settings.model, device=settings.device, compute_type=settings.compute_type,
                        download_root=settings.model_dir)


def model_process(connection, settings, model_factory=load_model):
    # Ctrl+C belongs to Uvicorn; it shuts the model down through the pipe.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        model = model_factory(settings)
    except Exception:
        logger.exception("Model initialization failed")
        connection.send(("unavailable",))
        connection.close()
        return
    connection.send(("ready",))
    try:
        while True:
            try:
                command = connection.recv()
            except EOFError:
                break
            if command is None:
                break
            request_id, path, size = command
            job = AudioProcessing(UUID(request_id), file_path=Path(path), file_size_bytes=size)
            try:
                decode_audio(job, settings)
                deadline = time.monotonic() + job.duration_seconds + settings.timeout_reserve_seconds
                connection.send(("decoded", deadline))
                result = recognize(job, model, settings)
                message = ("result", result)
            except ServiceError as exc:
                message = ("error", exc.status, exc.code, exc.message)
            except Exception:
                logger.exception("Transcription failed for %s", request_id)
                message = ("error", 500, "INTERNAL_ERROR", "Внутренняя ошибка сервиса")
            finally:
                job.clear()
            connection.send(message)
    finally:
        del model
        connection.close()


class ModelWorker:
    def __init__(self, settings, model_factory=load_model):
        self.settings = settings
        self.model_factory = model_factory
        self.process = self.connection = None
        self.ready = False
        self.restart_task = None
        self.closing = False

    async def start(self):
        self.ready = False
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=model_process, args=(child, self.settings, self.model_factory), daemon=True)
        self.process.start()
        child.close()
        try:
            message = await self.receive()
            self.ready = message[0] == "ready"
        except ServiceError:
            logger.exception("Model process failed to start")
        if not self.ready:
            await self.stop_process()

    async def receive(self, deadline=None):
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                raise ServiceError(504, "PROCESSING_TIMEOUT", "Превышено время обработки аудио")
            try:
                if self.connection.poll():
                    return self.connection.recv()
            except (EOFError, OSError) as exc:
                raise ServiceError(500, "INTERNAL_ERROR", "Процесс распознавания завершился") from exc
            if not self.process.is_alive():
                raise ServiceError(500, "INTERNAL_ERROR", "Процесс распознавания завершился")
            await asyncio.sleep(0.01)

    async def stop_process(self, graceful=False):
        self.ready = False
        if self.process is not None:
            if graceful and self.process.is_alive():
                try:
                    self.connection.send(None)
                except (OSError, EOFError):
                    pass
                await asyncio.to_thread(self.process.join, 2)
            if self.process.is_alive():
                self.process.terminate()
            await asyncio.to_thread(self.process.join, 2)
            if self.process.is_alive():
                self.process.kill()
                await asyncio.to_thread(self.process.join)
            self.process.close()
            self.process = None
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    async def reset(self):
        await self.stop_process()
        if not self.closing:
            self.restart_task = asyncio.create_task(self.start())

    async def transcribe(self, request_id, path, size):
        try:
            self.connection.send((request_id, str(path), size))
            message = await self.receive()
            if message[0] == "decoded":
                message = await self.receive(deadline=message[1])
            if message[0] == "error":
                raise ServiceError(*message[1:])
            if message[0] != "result":
                raise RuntimeError("Unexpected model process response")
            return message[1]
        except ServiceError as exc:
            if exc.status >= 500:
                await self.reset()
            raise
        except BaseException:
            await self.reset()
            raise

    async def close(self):
        self.closing = True
        if self.restart_task is not None:
            self.restart_task.cancel()
            try:
                await self.restart_task
            except asyncio.CancelledError:
                pass
        await self.stop_process(graceful=True)
