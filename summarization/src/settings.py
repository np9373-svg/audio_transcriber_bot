"""Validated YAML settings; secrets are read only from the environment/.env."""
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
import yaml
from dotenv import load_dotenv
from pydantic import Field, field_validator, model_validator
from .schemas import StrictModel

ROOT = Path(__file__).resolve().parents[1]


class ModelConfig(StrictModel):
    prompt_name: str = Field(min_length=1)
    model: str = Field(min_length=1)
    model_params: dict[str, Any]

    @field_validator("prompt_name", "model")
    @classmethod
    def nonblank(cls, value):
        if not value.strip() or value != value.strip():
            raise ValueError("Expected a nonblank identifier without outer whitespace")
        return value

    @field_validator("model_params")
    @classmethod
    def safe_params(cls, params):
        reserved = {"model", "messages", "response_format", "stream", "tools", "tool_choice", "n", "extra_body", "extra_headers", "extra_query"}
        if reserved.intersection(params):
            raise ValueError("model_params overrides reserved generation arguments")
        return params


class ServiceConfig(ModelConfig):
    prompt_label: Literal["production"]
    max_text_chars: int = Field(default=50_000, gt=0)
    timeout_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)


class ParticipantConfig(ModelConfig):
    prompt_version: int = Field(gt=0)


class JudgeConfig(ParticipantConfig):
    score_name: str = Field(min_length=1)


class ExperimentConfig(StrictModel):
    run_name: str = Field(min_length=1)
    dataset_name: str = Field(min_length=1)
    dataset_version: str
    summarizer: ParticipantConfig
    completeness: JudgeConfig
    factual_accuracy: JudgeConfig
    timeout_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)

    @field_validator("dataset_version")
    @classmethod
    def pinned_snapshot(cls, value):
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            raise ValueError("Dataset snapshot must include a timezone")
        return value

    @model_validator(mode="after")
    def nonempty_names(self):
        if not self.run_name.strip() or not self.dataset_name.strip():
            raise ValueError("Empty run/dataset name")
        return self


def load_config(path, schema):
    with Path(path).open(encoding="utf-8") as source:
        return schema.model_validate(yaml.safe_load(source))


def load_environment():
    load_dotenv(ROOT.parent / ".env")


def openai_options():
    load_environment()
    key = os.getenv("OPENAI_API_KEY") or os.getenv("openai_api_key")
    if not key or not key.strip():
        raise ValueError("OPENAI_API_KEY or openai_api_key is required")
    base = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE_URL") or os.getenv("openai_api_base_url")
    return {"api_key": key.strip(), "base_url": base or None, "max_retries": 0}


def code_version():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return os.getenv("CODE_VERSION", "uncommitted")
