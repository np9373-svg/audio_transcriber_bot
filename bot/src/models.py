from dataclasses import dataclass


@dataclass(frozen=True)
class Address:
    chat_id: int
    message_id: int


@dataclass(frozen=True)
class Job:
    job_id: str
    file_id: str
    address: Address
    duration_seconds: float


@dataclass(frozen=True)
class Outcome:
    reason: str = "result"
    status: str | None = None
    text: str = ""
    key_points: tuple[str, ...] = ()
    summary_error: str | None = None
