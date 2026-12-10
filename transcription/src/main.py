"""Run from the repository root: uvicorn transcription.src.main:app --workers 1."""

import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .pipeline import ServiceError
from .settings import Settings
from .upload import UploadParser
from .worker import ModelWorker

logger = logging.getLogger(__name__)


def create_app(settings=None, worker=None):
    settings = settings or Settings.from_env()
    worker = worker or ModelWorker(settings)

    @asynccontextmanager
    async def lifespan(app):
        settings.temp_dir.mkdir(parents=True, exist_ok=True)
        # Only service-owned files in the configured, dedicated directory.
        for path in settings.temp_dir.glob("transcription-*.upload"):
            path.unlink(missing_ok=True)
        try:
            await worker.start()
            yield
        finally:
            await worker.close()

    app = FastAPI(lifespan=lifespan)
    app.state.busy = False
    app.state.worker = worker

    @app.get("/health")
    async def health():
        return JSONResponse({"model_available": worker.ready, "busy": app.state.busy},
                            status_code=200 if worker.ready else 503)

    @app.post("/v1/transcriptions")
    async def transcribe(request: Request):
        request_id = None
        owned = False
        path = None
        try:
            try:
                headers = request.headers.getlist("x-request-id")
                if len(headers) != 1:
                    raise ValueError()
                request_id = str(UUID(headers[0]))
            except (ValueError, TypeError, AttributeError) as exc:
                raise ServiceError(422, "INVALID_REQUEST", "Требуется заголовок X-Request-ID в формате UUID") from exc
            if not worker.ready:
                raise ServiceError(503, "MODEL_UNAVAILABLE", "Модель недоступна")
            # No await between testing and acquiring: atomic within the sole event loop.
            if app.state.busy:
                raise ServiceError(503, "SERVICE_BUSY", "Сервис занят")
            app.state.busy = owned = True
            with tempfile.NamedTemporaryFile(prefix="transcription-", suffix=".upload", dir=settings.temp_dir,
                                             delete=False) as output:
                path = Path(output.name)
                upload = UploadParser(request.headers.get("content-type", ""), output, settings)
                async for chunk in request.stream():
                    upload.feed(chunk)
                upload.finish()
            return await worker.transcribe(request_id, path, upload.size)
        except ServiceError as exc:
            return JSONResponse(
                {"request_id": request_id, "error": {"code": exc.code, "message": exc.message,
                                                      "retryable": exc.status >= 500}},
                status_code=exc.status,
                headers={"Retry-After": "1"} if exc.code == "SERVICE_BUSY" else None,
            )
        except Exception:
            logger.exception("Request %s failed", request_id)
            return JSONResponse({"request_id": request_id, "error": {
                "code": "INTERNAL_ERROR", "message": "Внутренняя ошибка сервиса", "retryable": True}}, status_code=500)
        finally:
            try:
                if path is not None:
                    path.unlink(missing_ok=True)
            finally:
                if owned:
                    app.state.busy = False

    return app


app = create_app()
