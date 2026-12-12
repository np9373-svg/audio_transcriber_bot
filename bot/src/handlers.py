import logging
from uuid import uuid4

from aiogram import F, Router
from aiogram.filters import CommandStart

from .models import Address, Job, Outcome

logger = logging.getLogger(__name__)
MAX_BYTES = 20_000_000
MAX_SECONDS = 300


class Handlers:
    def __init__(self, admission, responses):
        self.admission, self.responses = admission, responses

    @staticmethod
    def address(message):
        return Address(message.chat.id, message.message_id)

    async def start(self, message):
        await self.responses.send(self.address(message), Outcome(reason="start"))

    async def unsupported(self, message):
        await self.responses.send(self.address(message), Outcome(reason="unsupported"))

    async def audio(self, message):
        audio = message.voice or message.audio
        address = self.address(message)
        too_big = audio.file_size is not None and audio.file_size > MAX_BYTES
        too_long = audio.duration > MAX_SECONDS
        if too_big or too_long:
            reason = "both_limits" if too_big and too_long else "FILE_TOO_LARGE" if too_big else "DURATION_EXCEEDED"
            await self.responses.send(address, Outcome(reason=reason))
            return
        job = Job(str(uuid4()), audio.file_id, address, audio.duration)
        try:
            accepted = self.admission.submit(job)
        except Exception as exc:
            logger.error("Admission failed job_id=%s reason=%s", job.job_id, type(exc).__name__)
            await self.responses.send(address, Outcome(reason="INTERNAL_ERROR"), job.job_id)
            return
        if not accepted:
            await self.responses.send(address, Outcome(reason="SERVICE_BUSY"), job.job_id)


def create_router(admission, responses):
    router = Router()
    handlers = Handlers(admission, responses)
    router.message.register(handlers.start, CommandStart())
    router.message.register(handlers.audio, F.voice | F.audio)
    router.message.register(handlers.unsupported)
    return router
