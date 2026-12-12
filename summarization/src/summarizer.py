"""One generation path shared by HTTP requests and experiments."""
import asyncio
import logging
import openai
from pydantic import ValidationError
from .errors import ServiceError
from .langfuse_client import compile_messages, load_prompt, observation, update
from .schemas import Summary
from .settings import code_version, openai_options

logger = logging.getLogger(__name__)


class Summarizer:
    def __init__(self, client, langfuse, config):
        self.client, self.langfuse, self.config = client, langfuse, config
        self.version = code_version()

    async def generate(self, text, *, prompt=None, request_id=None, mode="production"):
        async with asyncio.timeout(self.config.timeout_seconds):
            with observation(self.langfuse, name="summarization", input={"text": text},
                             version=self.version, metadata={"mode": mode, "request_id": request_id}) as span:
                try:
                    prompt = prompt if prompt is not None else await load_prompt(self.langfuse, self.config)
                    result = await self.call(prompt, self.config, {"text": text}, Summary)
                    update(span, output=result.model_dump())
                    return result
                except BaseException as exc:
                    update(span, level="ERROR", status_message=getattr(exc, "code", type(exc).__name__))
                    raise

    async def call(self, prompt, config, variables, schema):
        if self.client is None:
            # Experiment SDK owns its event loop. Keep each transport's lifetime
            # within that loop, including cancellation and exception cleanup.
            async with openai.AsyncOpenAI(**openai_options()) as client:
                return await self._call(client, prompt, config, variables, schema)
        return await self._call(self.client, prompt, config, variables, schema)

    async def _call(self, client, prompt, config, variables, schema):
        messages = compile_messages(prompt, variables)
        with observation(self.langfuse, name=config.prompt_name, as_type="generation", input=messages,
                         model=config.model, model_parameters=config.model_params, prompt=prompt,
                         metadata={"requested_model": config.model, "prompt_version": prompt.version}) as generation:
            try:
                response = await client.chat.completions.parse(
                    model=config.model, messages=messages, response_format=schema, **config.model_params)
                if not response.choices:
                    raise ValueError("No choices")
                choice = response.choices[0]
                if choice.finish_reason != "stop" or choice.message.refusal or choice.message.parsed is None:
                    raise ValueError("Refused, empty or incomplete response")
                result = schema.model_validate(choice.message.parsed.model_dump())
                usage = response.usage
                update(generation, output=result.model_dump(), model=response.model,
                       metadata={"requested_model": config.model, "actual_model": response.model,
                                 "response_id": response.id, "prompt_version": prompt.version},
                       usage_details={"input": usage.prompt_tokens, "output": usage.completion_tokens,
                                      "total": usage.total_tokens} if usage else None)
                return result
            except (ValidationError, ValueError, TypeError, AttributeError, openai.APIResponseValidationError, openai.LengthFinishReasonError, openai.ContentFilterFinishReasonError) as exc:
                error = ServiceError(502, "INVALID_MODEL_RESPONSE", "Модель вернула непригодный ответ")
                update(generation, level="ERROR", status_message=error.code)
                raise error from exc
            except openai.APITimeoutError as exc:
                update(generation, level="ERROR", status_message="PROCESSING_TIMEOUT")
                raise TimeoutError() from exc
            except openai.APIError as exc:
                update(generation, level="ERROR", status_message="PROVIDER_UNAVAILABLE")
                raise ServiceError(503, "PROVIDER_UNAVAILABLE", "Провайдер генерации недоступен") from exc
            except BaseException as exc:
                update(generation, level="ERROR", status_message=type(exc).__name__)
                raise
