"""LLM failures: tell them apart, retry only what can work, always stop.

Every model request goes through LLMCallBudget.run(). Two other layers retry by
themselves and are switched off, so that this is the only place a failed request is
repeated and every repeat is recorded: the OpenAI client (max_retries=0 in
src/config/llm.py) and CrewAI's own 429 loop (_without_crewai_retries).

CrewAI also asks again by itself after an EMPTY answer (without the required form, and then
once more to get the form) and after an answer its guardrail refuses. That cannot be
switched off, but every request leaves through src/config/llm_requests.py, which tells the
run about it: such requests are recorded as "repeated" and count towards MAX_CALLS.

    quota (per day)     never retried; 402, no credit, likewise
    429 (per minute)    waits as long as the server asks, at most twice
    413 too large       the SAME request again, at most twice. Nothing is cut:
                        Phase 8 measured that Groq adds the length of one of our
                        recent answers to the prompt, and that this varies between
                        servers, so an identical request can pass. (Inferred from
                        our logs; Groq does not document it.)
    5xx, timeout, net   short backoff, at most twice
    anything else       not retried

Circuit breaker: a run may make MAX_CALLS requests and wait MAX_WAIT_SECONDS in
total, whatever the reasons. There is no unbounded loop here. Saved answers that are
used again cost nothing, so they do not count.
"""

import re
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import NamedTuple, TypeVar

import httpx

from src.config.llm_requests import RequestLimitReached, current_run, save_answers
from src.config.settings import configured_keys
from src.schemas.failure import CallRecord, FailureKind

T = TypeVar("T")

MAX_CALLS = 8
MAX_WAIT_SECONDS = 180.0
MAX_RETRIES_PER_CALL = 2
QUOTA_WAIT_SECONDS = 120.0  # asked to wait longer than this: treat it as a quota
TOO_LARGE_WAITS = (5.0, 15.0)
BACKOFF_WAITS = (2.0, 8.0)

RETRYABLE: frozenset[str] = frozenset({"rate_limited", "request_too_large", "server_error", "timeout", "network"})

EXPLANATIONS: dict[str, str] = {
    "quota_exhausted": "The model provider's daily allowance or the account's credit is used up. Retrying now cannot work.",
    "rate_limited": "The model provider's per-minute limit was still in force after the allowed retries.",
    "request_too_large": "The model provider refused the request as too large. No statutory text was removed to make it fit.",
    "server_error": "The model provider had an internal error on every try.",
    "timeout": "The model provider did not answer in time.",
    "network": "The model provider could not be reached.",
    "invalid_output": "The model's answer could not be read as the required structure.",
    "findings_rejected": "No finding passed the integrity checks, so nothing is reported as a finding.",
    "limit_reached": "This run reached its own limit on model requests or waiting time.",
    "other": "The model request failed with an error that retrying would not fix.",
}

sleep = time.sleep  # replaced in tests


def redact(text: str) -> str:
    for key in configured_keys():  # SambaNova's keys have no prefix to recognise them by
        text = text.replace(key, "[key removed]")
    text = re.sub(r"\b(?:gsk|sk)[_-][A-Za-z0-9_-]{6,}", "[key removed]", text)
    text = re.sub(r"\borg_[A-Za-z0-9]+", "[organisation removed]", text)
    return re.sub(r"(?i)\bbearer\s+\S+", "Bearer [removed]", text)


def error_chain(error: BaseException) -> list[BaseException]:
    """The error and what caused it, each once. CrewAI 1.15.52 runs `raise e from e`,
    which makes an error its own cause: following causes without this check never ends
    (Phase 8: q09 ran for over three hours)."""
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and not any(current is seen for seen in chain):
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


class LLMFailure(NamedTuple):
    kind: FailureKind
    status_code: int | None
    retry_after: float | None
    message: str  # redacted


_DURATION = re.compile(r"try again in\s+(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?(?:([\d.]+)ms)?", re.IGNORECASE)
_PER_DAY = re.compile(r"\bper day\b|\((?:TPD|RPD)\)|\binsufficient_quota\b", re.IGNORECASE)


def _retry_after(errors: list[BaseException], text: str) -> float | None:
    for e in errors:
        value = (getattr(getattr(e, "response", None), "headers", None) or {}).get("retry-after")
        try:
            if value is not None and float(value) >= 0:
                return float(value)
        except (TypeError, ValueError):
            pass
    if (m := _DURATION.search(text)) and any(m.groups()):
        h, mins, s, ms = (float(g) if g else 0.0 for g in m.groups())
        return h * 3600 + mins * 60 + s + ms / 1000
    return None


def _day_used_up(errors: list[BaseException]) -> bool:
    """SambaNova reports its daily limit in a header, not in the message."""
    for e in errors:
        headers = getattr(getattr(e, "response", None), "headers", None) or {}
        if str(headers.get("x-ratelimit-remaining-requests-day", "")).strip() == "0":
            return True
    return False


def classify_llm_error(error: BaseException) -> LLMFailure:
    chain = error_chain(error)
    text = " | ".join(dict.fromkeys(str(e) for e in chain))
    status = next((e.status_code for e in chain if isinstance(getattr(e, "status_code", None), int)), None)
    if status is None and (m := re.search(r"\bError code:\s*(\d{3})\b", text)):
        status = int(m[1])
    names = {c.__name__ for e in chain for c in type(e).__mro__}
    wait = _retry_after(chain, text)

    kind: FailureKind
    if RequestLimitReached.__name__ in names:  # ours, wrapped by the OpenAI client as a connection error
        kind = "limit_reached"
    elif status == 413 or "request too large" in text.lower():
        kind = "request_too_large"
    elif status == 402:  # no credit (OpenRouter, SambaNova)
        kind = "quota_exhausted"
    elif status == 429 or "RateLimitError" in names:
        daily = bool(_PER_DAY.search(text)) or _day_used_up(chain) or (wait or 0) > QUOTA_WAIT_SECONDS
        kind = "quota_exhausted" if daily else "rate_limited"
    elif status is not None and status >= 500:
        kind = "server_error"
    elif names & {"APITimeoutError", "TimeoutError", "TimeoutException"} or status == 408:
        kind = "timeout"
    elif names & {"APIConnectionError", "ConnectionError"} or any(isinstance(e, httpx.TransportError) for e in chain):
        kind = "network"
    elif "ValidationError" in names or "JSONDecodeError" in names or "json_validate_failed" in text \
            or re.search(r"guardrail validation|failed guardrail", text, re.IGNORECASE):
        kind = "invalid_output"
    else:
        kind = "other"
    return LLMFailure(kind, status, wait, redact(str(error))[:600])


@contextmanager
def _without_crewai_retries():
    """CrewAI 1.15.52 repeats every 429 up to three times, a used-up daily quota
    included (crewai/llms/retry.py), and has no setting for it. While its own flag for
    "a retry loop is already running" is set, it makes the call once; here one is. The
    flag is private: if a later version drops it, this does nothing and
    tests/test_llm_failures.py::test_the_real_client_stops_cleanly fails."""
    try:
        from crewai.llms.retry import _active_llm_rate_limit_retry as flag
    except ImportError:
        yield
        return
    token = flag.set(True)
    try:
        yield
    finally:
        flag.reset(token)


def explain(failure: LLMFailure) -> str:
    """What happened, and from when it is worth trying again, if the provider said so."""
    text = EXPLANATIONS[failure.kind]
    if failure.kind == "quota_exhausted" and failure.retry_after:
        text += f" The provider says to try again from about {datetime.now() + timedelta(seconds=failure.retry_after):%H:%M on %d %B}."
    return text


class LLMStopped(RuntimeError):
    """A model request failed and will not be tried again in this run."""

    def __init__(self, failure: LLMFailure, calls: list[CallRecord]):
        super().__init__(f"{explain(failure)} ({failure.message})")
        self.failure = failure
        self.calls = calls


class LLMCallBudget:
    """The requests one run may make, and the record of those it made. Share one
    between the steps of a run, so the limits hold for the run as a whole."""

    def __init__(self, max_calls: int = MAX_CALLS, max_wait: float = MAX_WAIT_SECONDS, count_refused: bool = True):
        """`count_refused` False: requests refused by the per-minute limit do not use up max_calls. They cost no
        tokens, and there is still an end to them: MAX_RETRIES_PER_CALL for each request, and max_wait."""
        self.max_calls, self.max_wait, self.count_refused = max_calls, max_wait, count_refused
        self.waited = 0.0
        self.calls: list[CallRecord] = []
        self._new_try()

    # --- Told by the door (src/config/llm_requests.py) while a request is under way ---

    def _new_try(self) -> None:
        self._sent, self._reused, self._spaced = 0, 0, 0.0
        self._answers: dict[str, dict] = {}

    def before_request(self) -> None:
        if self.used + self._sent >= self.max_calls:
            raise RequestLimitReached(f"{self.used + self._sent} requests were made")
        self._sent += 1

    def answered(self, key: str, body: dict) -> None:
        self._answers[key] = body  # saved only if the whole step works

    def reused_answer(self) -> None:
        self._reused += 1

    def pause(self, seconds: float) -> None:
        if self.waited + seconds <= self.max_wait:  # else try at once: being refused costs no tokens
            self.waited += seconds
            self._spaced += seconds
            sleep(seconds)

    # --- The record ---

    @property
    def sent(self) -> int:
        """Requests really sent."""
        return sum(not c.reused for c in self.calls)

    @property
    def used(self) -> int:
        """Of max_calls."""
        return sum(not c.reused and (self.count_refused or c.outcome != "rate_limited") for c in self.calls)

    @property
    def reused(self) -> int:
        """Answers taken from the saved ones."""
        return sum(c.reused for c in self.calls)

    def _record(self, step: str, outcome: str, **more) -> CallRecord:
        """One record per request. CrewAI's own repeats come before the last one."""
        # A scripted model in the tests does not use the door: one record, as it was asked once.
        last_reused = self._reused > 0 and self._sent == 0
        self.calls += [CallRecord(step=step, outcome="repeated") for _ in range(self._sent - 1)]
        self.calls += [CallRecord(step=step, outcome="ok", reused=True) for _ in range(self._reused - last_reused)]
        self.calls.append(CallRecord(step=step, outcome=outcome, reused=last_reused, spaced_seconds=round(self._spaced, 1), **more))
        return self.calls[-1]

    def _stop(self, failure: LLMFailure, cause: BaseException | None) -> LLMStopped:
        stopped = LLMStopped(failure, self.calls)
        stopped.__cause__ = cause
        return stopped

    def run(self, step: str, request: Callable[[], T], passes: Callable[[BaseException], bool] = lambda e: False) -> T:
        """Send a request, retrying as the module docstring says. `passes` marks
        exceptions that are not request failures (raised to the caller at once)."""
        for attempt in range(MAX_RETRIES_PER_CALL + 1):
            if self.used >= self.max_calls:
                last = next((c.error for c in reversed(self.calls) if c.error), "no error")
                raise self._stop(LLMFailure("limit_reached", None, None,
                                            f"{self.used} requests were made; last error: {last}"), None)
            self._new_try()
            token = current_run.set(self)
            try:
                with _without_crewai_retries():
                    result = request()
            except Exception as error:
                if passes(error):
                    self._record(step, "ok")
                    raise
                failure = classify_llm_error(error)
                record = self._record(step, failure.kind, status_code=failure.status_code, error=failure.message)
                if failure.kind not in RETRYABLE or attempt == MAX_RETRIES_PER_CALL:
                    raise self._stop(failure, error)
                if failure.kind == "rate_limited" and failure.retry_after is not None:
                    wait = failure.retry_after + 1.0
                else:
                    wait = (TOO_LARGE_WAITS if failure.kind == "request_too_large" else BACKOFF_WAITS)[attempt]
                if self.waited + wait > self.max_wait or self.used >= self.max_calls:
                    raise self._stop(failure, error)
                record.waited_seconds = wait
                self.waited += wait
                sleep(wait)
            else:
                self._record(step, "ok")
                save_answers(self._answers)
                return result
            finally:
                current_run.reset(token)
        raise AssertionError("unreachable: the last attempt returns or raises")
