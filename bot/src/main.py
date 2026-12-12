"""Run from the repository root: python -m bot.src.main."""
import asyncio
import logging

import aiohttp
from aiogram import Bot, Dispatcher

from .handlers import create_router
from .jobs import Admission, Executor
from .responses import Responses
from .services import Services
from .settings import Settings


async def run(settings=None):
    settings = settings or Settings.from_env()
    # INFO-level HTTP client logs may expose Telegram tokens in request URLs.
    logging.getLogger("aiohttp").setLevel(logging.WARNING)
    logging.getLogger("aiogram").setLevel(logging.WARNING)
    async with Bot(settings.token) as bot, aiohttp.ClientSession() as session:
        responses = Responses(bot)
        admission = Admission(Executor(bot, Services(session, settings), responses, settings))
        dispatcher = Dispatcher()
        dispatcher.include_router(create_router(admission, responses))
        try:
            await dispatcher.start_polling(bot, allowed_updates=["message"], close_bot_session=False)
        finally:
            await admission.close()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        asyncio.run(run())
    except (KeyboardInterrupt, SystemExit):
        pass


if __name__ == "__main__":
    main()
