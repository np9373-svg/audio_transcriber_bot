"""HTTP API and standalone launcher. python -m summarization.src.main"""
import argparse
import asyncio
import logging
from contextlib import asynccontextmanager
from uuid import UUID
from typing import Annotated
from fastapi import FastAPI, Request, Header
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import http_exception_handler
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI
from .errors import ServiceError
from .langfuse_client import make_langfuse
from .schemas import SummaryRequest, SummaryResponse, ErrorResponse, HealthResponse
from .settings import ROOT, ServiceConfig, load_config, openai_options
from .summarizer import Summarizer

logger = logging.getLogger(__name__)


def create_app(config=None, summarizer=None, config_path=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.config = config or load_config(config_path or ROOT / "configs/service.yaml", ServiceConfig)
        if summarizer is not None:
            app.state.summarizer = summarizer
            yield
            return
        client = AsyncOpenAI(**openai_options())
        langfuse = make_langfuse()
        app.state.summarizer = Summarizer(client, langfuse, app.state.config)
        try:
            yield
        finally:
            await client.close()
            try:
                await asyncio.to_thread(langfuse.shutdown)
            except Exception as exc:
                logger.error("Langfuse shutdown failed: %s", type(exc).__name__)

    app = FastAPI(title="Сервис суммаризации", version="1.0.0", lifespan=lifespan)

    def input_headers(request):
        ids = request.headers.getlist("x-request-id")
        try:
            if len(ids) != 1:
                raise ValueError()
            UUID(ids[0])
        except (ValueError, TypeError, AttributeError) as exc:
            raise ServiceError(422, "INVALID_REQUEST", "Требуется X-Request-ID в формате UUID") from exc
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
            raise ServiceError(415, "UNSUPPORTED_MEDIA_TYPE", "Ожидается application/json")
        return ids[0]

    def error_response(request, error):
        ids = request.headers.getlist("x-request-id")
        request_id = None
        try:
            if len(ids) == 1:
                UUID(ids[0])
                request_id = ids[0]
        except (ValueError, TypeError, AttributeError):
            pass
        body = ErrorResponse(request_id=request_id, error={"code": error.code, "message": error.message})
        return JSONResponse(body.model_dump(), status_code=error.status)

    def validation_error_response(request):
        # Preserve the service's error envelope instead of FastAPI's default detail array.
        try:
            input_headers(request)
        except ServiceError as error:
            return error_response(request, error)
        return error_response(request, ServiceError(422, "INVALID_REQUEST", "Неверная структура JSON-запроса"))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return validation_error_response(request)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        # FastAPI turns undecodable JSON bytes into HTTP 400 before validation.
        if request.method == "POST" and request.url.path == "/v1/summaries" and exc.status_code == 400:
            return validation_error_response(request)
        return await http_exception_handler(request, exc)

    @app.get("/health", response_model=HealthResponse, summary="Проверить работоспособность процесса")
    async def health():
        return HealthResponse(status="ok")

    @app.post(
        "/v1/summaries", response_model=SummaryResponse, summary="Сформировать тезисы по тексту",
        responses={
            415: {"model": ErrorResponse, "description": "Ожидается Content-Type: application/json"},
            422: {"model": ErrorResponse, "description": "Неверный запрос, UUID, пустой текст или превышение лимита длины"},
            503: {"model": ErrorResponse, "description": "Промпт или провайдер недоступен"},
            502: {"model": ErrorResponse, "description": "Отказ модели, незавершённый или невалидный ответ"},
            504: {"model": ErrorResponse, "description": "Превышено время генерации"},
            500: {"model": ErrorResponse, "description": "Внутренняя ошибка сервиса"},
        },
    )
    async def summarize(
        request: Request,
        data: SummaryRequest,
        x_request_id: Annotated[UUID, Header(
            alias="X-Request-ID", description="UUID задания. Один ID для транскрибации и суммаризации.",
            examples=["550e8400-e29b-41d4-a716-446655440000"],
        )],
    ):
        try:
            request_id = input_headers(request)
            if not data.text.strip():
                raise ServiceError(422, "EMPTY_TEXT", "Текст пуст")
            if len(data.text) > app.state.config.max_text_chars:
                raise ServiceError(422, "TEXT_TOO_LONG", "Превышен лимит длины текста")
            try:
                result = await app.state.summarizer.generate(data.text, request_id=request_id)
            except TimeoutError as exc:
                raise ServiceError(504, "PROCESSING_TIMEOUT", "Превышено время генерации тезисов") from exc
            return SummaryResponse(request_id=request_id, key_points=result.key_points)
        except ServiceError as exc:
            if exc.status >= 500:
                causes = []
                cause = exc
                provider_status = None
                while cause is not None and len(causes) < 6:
                    causes.append(type(cause).__name__)
                    provider_status = provider_status or getattr(cause, "status_code", None)
                    cause = cause.__cause__
                logger.warning(
                    "Request %s failed: code=%s causes=%s provider_status=%s",
                    x_request_id, exc.code, " -> ".join(causes), provider_status,
                )
            return error_response(request, exc)
        except Exception as exc:
            logger.error("Request %s failed: %s", x_request_id, type(exc).__name__)
            return error_response(request, ServiceError(500, "INTERNAL_ERROR", "Внутренняя ошибка сервиса"))

    return app


app = create_app()


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description="Сервис генерации тезисов")
    parser.add_argument("--config", default=str(ROOT / "configs/service.yaml"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()
    uvicorn.run(create_app(config_path=args.config), host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
