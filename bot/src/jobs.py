import asyncio
import logging
import tempfile
from pathlib import Path

from .models import Job, Outcome
from .services import ServiceFailure

logger = logging.getLogger(__name__)


class Executor:
    def __init__(self, bot, services, responses, settings):
        self.bot, self.services, self.responses, self.settings = bot, services, responses, settings

    async def execute(self, job: Job):
        path = None
        try:
            self.settings.temp_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(prefix="bot-", suffix=".audio", dir=self.settings.temp_dir,
                                             delete=False) as output:
                path = Path(output.name)
                try:
                    async with asyncio.timeout(self.settings.download_timeout_seconds):
                        await self.bot.download(job.file_id, destination=output, seek=False,
                                                timeout=self.settings.download_timeout_seconds)
                except Exception:
                    await self.responses.send(job.address, Outcome(reason="DOWNLOAD_ERROR"), job.job_id)
                    return
            try:
                status, text = await self.services.transcribe(job, path)
            except ServiceFailure as exc:
                await self.responses.send(job.address, Outcome(reason=exc.code), job.job_id)
                return
            if status == "unrecognized":
                await self.responses.send(job.address, Outcome(reason="unrecognized"), job.job_id)
                return
            try:
                points = await self.services.summarize(job, text)
                result = Outcome(status=status, text=text, key_points=points)
            except Exception as exc:
                reason = exc.code if isinstance(exc, ServiceFailure) else type(exc).__name__
                logger.warning("Summary failed job_id=%s reason=%s", job.job_id, type(exc).__name__)
                result = Outcome(status=status, text=text, summary_error=reason)
            await self.responses.send(job.address, result, job.job_id)
        except Exception as exc:
            logger.error("Job failed job_id=%s reason=%s", job.job_id, type(exc).__name__)
            await self.responses.send(job.address, Outcome(reason="INTERNAL_ERROR"), job.job_id)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)


class Admission:
    """Single event loop, no await between checking and occupying the slot."""
    def __init__(self, executor):
        self.executor = executor
        self.task = None
        self.closed = False

    def submit(self, job: Job) -> bool:
        if self.closed:
            raise RuntimeError("Admission is closed")
        if self.task is not None:
            return False
        coroutine = self._run(job)
        try:
            self.task = asyncio.create_task(coroutine, name=f"audio-{job.job_id}")
        except BaseException:
            coroutine.close()
            self.task = None
            raise
        return True

    async def _run(self, job):
        try:
            await self.executor.execute(job)
        except Exception as exc:
            logger.error("Executor failed job_id=%s reason=%s", job.job_id, type(exc).__name__)
        finally:
            self.task = None

    async def close(self):
        self.closed = True
        task = self.task
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.task = None
