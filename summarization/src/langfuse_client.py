"""Langfuse prompt loading and best-effort observability."""
import asyncio
import logging
import re
from contextlib import contextmanager, ExitStack
from langfuse import Langfuse
from .errors import ServiceError
from .settings import load_environment

logger = logging.getLogger(__name__)


def make_langfuse():
    load_environment()
    return Langfuse(timeout=10)


async def load_prompt(client, config):
    try:
        options = {"version": config.prompt_version} if hasattr(config, "prompt_version") else {"label": config.prompt_label}
        return await asyncio.to_thread(client.get_prompt, config.prompt_name, **options,
                                       cache_ttl_seconds=0, max_retries=0, fetch_timeout_seconds=10)
    except Exception as exc:
        raise ServiceError(503, "PROMPT_UNAVAILABLE", "Промпт недоступен") from exc


def compile_messages(prompt, variables):
    try:
        raw = prompt.prompt
        contents = [raw] if isinstance(raw, str) else [m.get("content", "") for m in raw]
        required = {name for content in contents for name in re.findall(r"{{\s*(\w+)\s*}}", content)}
        if not required.issubset(variables):
            raise ValueError("Missing prompt variables")
        compiled = prompt.compile(**variables)
        if isinstance(compiled, str):
            if not compiled.strip():
                raise ValueError("Empty prompt")
            return [{"role": "user", "content": compiled}]
        if not compiled or any(m.get("role") not in {"system", "user", "assistant", "developer"}
                               or not isinstance(m.get("content"), str) or not m["content"].strip() for m in compiled):
            raise ValueError("Invalid chat prompt")
        return [{"role": m["role"], "content": m["content"]} for m in compiled]
    except Exception as exc:
        raise ServiceError(503, "PROMPT_UNAVAILABLE", "Промпт непригоден для генерации") from exc


@contextmanager
def observation(client, **kwargs):
    """Telemetry failures cannot discard a successful model response."""
    stack = ExitStack()
    span = None
    if client is not None:
        try:
            span = stack.enter_context(client.start_as_current_observation(**kwargs))
        except Exception as exc:
            logger.error("Langfuse start failed: %s", type(exc).__name__)
    try:
        yield span
    finally:
        try:
            stack.close()
        except Exception as exc:
            logger.error("Langfuse end failed: %s", type(exc).__name__)


def update(span, **kwargs):
    if span is not None:
        try:
            span.update(**kwargs)
        except Exception as exc:
            logger.error("Langfuse update failed: %s", type(exc).__name__)
