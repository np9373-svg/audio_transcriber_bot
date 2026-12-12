import asyncio
import logging

from aiogram.exceptions import TelegramNetworkError, TelegramRetryAfter, TelegramServerError
from aiogram.types import ReplyParameters

from .models import Address, Outcome

logger = logging.getLogger(__name__)

MESSAGES = {
    "start": "Пришлите голосовое сообщение или аудиозапись — я верну текст и краткие тезисы.\n"
             "Длительность — до 5 минут, размер — до 20 МБ.\n"
             "Аудио, отправленное как документ, пока не принимается.",
    "unsupported": "Пришлите голосовое сообщение или аудиозапись длительностью до 5 минут "
                   "и размером до 20 МБ. Файлы, отправленные как документ, пока не принимаются.",
    "FILE_TOO_LARGE": "Аудиофайл слишком большой. Максимальный размер — 20 МБ.",
    "DURATION_EXCEEDED": "Запись слишком длинная. Максимальная длительность — 5 минут.",
    "both_limits": "Запись превышает ограничения. Максимальная длительность — 5 минут, размер — 20 МБ.",
    "SERVICE_BUSY": "Сейчас обрабатывается другая запись. Пришлите аудио немного позже.",
    "MODEL_UNAVAILABLE": "Распознавание аудио временно недоступно. Попробуйте позже.",
    "EMPTY_FILE": "Не удалось прочитать аудиофайл. Попробуйте отправить другую запись.",
    "INVALID_AUDIO": "Не удалось прочитать аудиофайл. Попробуйте отправить другую запись.",
    "UNSUPPORTED_FORMAT": "Формат аудио не поддерживается. Пришлите голосовое сообщение "
                          "или аудио в формате OGG/Opus, MP3 или M4A/AAC.",
    "DOWNLOAD_ERROR": "Не удалось скачать аудио из Telegram. Попробуйте отправить его позже.",
    "unrecognized": "Не удалось получить текст.",
    "PROCESSING_TIMEOUT": "Время ожидания распознавания истекло. Попробуйте отправить запись позже.",
    "CLIENT_TIMEOUT": "Время ожидания распознавания истекло. Попробуйте отправить запись позже.",
    "NETWORK_ERROR": "Не удалось связаться с сервисом распознавания. Попробуйте позже.",
}
GENERIC_ERROR = "Не удалось обработать запись. Попробуйте позже."
PARTIAL = "Некоторые фрагменты не удалось распознать. Они отмечены в тексте как [неразборчивый фрагмент]."


def render(outcome: Outcome) -> str:
    if outcome.reason != "result":
        return MESSAGES.get(outcome.reason, GENERIC_ERROR)
    warning = ""
    if outcome.status == "partial":
        warning = PARTIAL
        if not outcome.summary_error:
            warning += " Тезисы составлены по распознанной части записи."
        warning += "\n\n"
    result = warning + "Текст записи\n" + outcome.text
    if outcome.summary_error:
        return result + "\n\nТекст записи готов, но получить тезисы не удалось."
    return result + "\n\nТезисы\n" + "\n".join("• " + point for point in outcome.key_points)


def split_text(text: str, limit: int = 4096):
    """Plain text preserves arbitrary model output. Budget conservatively in UTF-16 units."""
    while text:
        units = 0
        end = 0
        for char in text:
            size = 2 if ord(char) > 0xFFFF else 1
            if units + size > limit:
                break
            units += size
            end += 1
        if end == 0:
            raise ValueError("Message limit is too small")
        if end < len(text):
            for separator in ("\n\n", "\n", ". ", " "):
                boundary = text.rfind(separator, 0, end)
                if boundary >= end // 2:
                    end = boundary + len(separator)
                    break
        yield text[:end]
        text = text[end:]


class Responses:
    def __init__(self, bot, sleep=asyncio.sleep):
        self.bot = bot
        self.sleep = sleep

    async def send(self, address: Address, outcome: Outcome, job_id: str | None = None):
        for part, text in enumerate(split_text(render(outcome)), start=1):
            for attempt in range(2):
                try:
                    await self.bot.send_message(
                        chat_id=address.chat_id, text=text, parse_mode=None,
                        reply_parameters=ReplyParameters(message_id=address.message_id, allow_sending_without_reply=True),
                    )
                    break
                except (TelegramNetworkError, TelegramRetryAfter, TelegramServerError) as exc:
                    if attempt == 0:
                        await self.sleep(max(2, getattr(exc, "retry_after", 0)))
                        continue
                    self._failed(job_id, address, part, exc)
                    return False
                except Exception as exc:
                    self._failed(job_id, address, part, exc)
                    return False
        return True

    @staticmethod
    def _failed(job_id, address, part, exc):
        # Never log exception messages: they may contain request payloads or credentials.
        logger.warning("Delivery failed job_id=%s chat_id=%s part=%s reason=%s",
                       job_id, address.chat_id, part, type(exc).__name__)
