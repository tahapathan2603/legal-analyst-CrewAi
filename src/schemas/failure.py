"""What a run reports when it stops early. Written by code, never by a model.

A failed research run ends with one of these in the Flow state: what stopped it,
where, what was tried, and what was already done and kept. Error text is redacted
(API keys, Groq organisation ids) before it is stored.
"""

from typing import Literal

from pydantic import BaseModel, Field

FailureKind = Literal[
    "quota_exhausted",    # a daily limit: retrying today cannot work
    "rate_limited",       # a per-minute limit that outlasted the retries
    "request_too_large",  # HTTP 413
    "server_error",       # HTTP 5xx
    "timeout",
    "network",
    "invalid_output",     # the model's answer could not be read
    "findings_rejected",  # no finding survived the integrity checks
    "limit_reached",      # this run's own cap on calls or waiting (circuit breaker)
    "other",
]


class CallRecord(BaseModel):
    """One request to the model, successful or not."""

    step: str
    # "repeated": answered, but CrewAI asked again by itself (an empty answer, or one its guardrail refused)
    outcome: Literal["ok", "repeated"] | FailureKind
    reused: bool = Field(default=False, description="Not sent: the saved answer to an identical request was used.")
    spaced_seconds: float = Field(default=0, description="Wait before sending, to stay within the per-minute allowance.")
    status_code: int | None = None
    waited_seconds: float = Field(default=0, description="Wait before the next try, if there was one.")
    error: str | None = None


class FailureReport(BaseModel):
    kind: FailureKind
    step: str = Field(description="The Flow step that stopped.")
    explanation: str = Field(description="What happened, in plain words.")
    original_error: str = Field(description="The provider's or program's own message, redacted.")
    can_retry_later: bool
    retry_after_seconds: float | None = None
    calls: list[CallRecord] = Field(default_factory=list)
    completed_steps: list[str] = Field(default_factory=list)
    evidence_retrieved: list[str] = Field(default_factory=list, description="Sections already retrieved and kept.")
