"""Shared wire schemas and business validation for Structured Outputs."""
import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, StrictBool, StrictStr, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SummaryRequest(StrictModel):
    text: StrictStr = Field(
        description="Распознанный текст, включая маркеры пропусков. Лимит длины задаётся конфигурацией сервиса.",
        examples=["Анна просит Бориса прислать отчёт завтра. Борис соглашается."],
    )


class Summary(StrictModel):
    key_points: list[StrictStr]

    @field_validator("key_points")
    @classmethod
    def normalize(cls, points):
        if not points:
            raise ValueError("Empty summary")
        normalized = []
        for point in points:
            point = point.strip()
            point = re.sub(r"^(?:(?:[-*•–—]|\d+[.)])\s+)+", "", point).strip()
            if not point or re.fullmatch(r"[-*•–—]|\d+[.)]", point):
                raise ValueError("Empty key point")
            normalized.append(point)
        return normalized


class JudgeResult(StrictModel):
    score: StrictBool
    reasoning: StrictStr

    @field_validator("reasoning")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Empty reasoning")
        return value.strip()


class SummaryResponse(Summary):
    request_id: StrictStr = Field(
        description="UUID задания из заголовка X-Request-ID", json_schema_extra={"format": "uuid"},
    )


class ErrorDetail(StrictModel):
    code: StrictStr
    message: StrictStr


class ErrorResponse(StrictModel):
    request_id: StrictStr | None = Field(description="UUID задания или null при неверном/отсутствующем заголовке")
    error: ErrorDetail


class HealthResponse(StrictModel):
    status: Literal["ok"]
