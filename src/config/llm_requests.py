"""The one door every model request leaves by (Phase 10.6).

CrewAI decides when to ask, and sometimes asks again without telling us. What it cannot do is
send anything without its HTTP client, and that client is ModelClient. So here, and only here:

  reuse   an identical request answered before gets the saved answer: no tokens, no waiting
  space   wait until the provider's per-minute allowance has room, instead of being refused
  count   every request that is really sent, CrewAI's own repeats included

Which requests belong to a run is known from the LLMCallBudget that is running
(src/config/llm_errors.py). A request outside one, such as the smoke test, is always sent.

Saved answers
  * The file name is a hash of the address and the whole request: model, settings, prompt and
    form. If any of them changes, for example because an Act's text did, nothing matches.
  * Only answers that turned out to be usable are kept (LLMCallBudget.run succeeded). A broken
    answer would otherwise come back every time.
  * Neither the request nor its headers are stored, so no API key is. The answers can repeat
    what the user asked: they stay in .cache/, which git ignores.
  * LLM_CACHE in .env or the environment: on (default), fresh (ask again, save the new answer)
    or off. `python -m scripts.saved_answers` lists them, with --clear it deletes them.
"""

import hashlib
import json
import os
import time
from collections.abc import Callable
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

import httpx
from openai import DefaultHttpxClient

ANSWERS_DIR = Path(__file__).resolve().parents[2] / ".cache" / "model_answers"
MAX_AGE = timedelta(days=30)  # a provider can change a model without changing its name

# Groq counts a request as its prompt plus an extra that varies from 0 to about 3,300 tokens: 3,816
# and then 6,322 for the same request, 20 seconds apart. A refusal costs no tokens, so we do not
# wait for the worst case. On the saved runs, 500 waits as long in total as being refused did, with
# half the refusals; 3,300 avoids nearly all of them but waits half as long again
# (evaluation_runs/phase10_requests/replay_spacing.py).
CHARS_PER_TOKEN = 4.3
EXTRA_TOKENS = 500


class RequestLimitReached(RuntimeError):
    """This run may not send another request. Raised before it is sent."""


class Run(Protocol):
    """What the door needs from an LLMCallBudget."""

    def before_request(self) -> None: ...
    def answered(self, key: str, body: dict) -> None: ...
    def reused_answer(self) -> None: ...
    def pause(self, seconds: float) -> None: ...


current_run: ContextVar[Run | None] = ContextVar("current_run", default=None)


# --- Saved answers ---------------------------------------------------------------------

def mode() -> str:
    value = os.getenv("LLM_CACHE", "").strip().lower() or "on"
    if value not in ("on", "fresh", "off"):
        raise ValueError("LLM_CACHE must be on, fresh or off.")
    return value


def answer_key(url: str, content: bytes) -> str:
    try:
        content = json.dumps(json.loads(content), sort_keys=True).encode()
    except ValueError:
        pass
    return hashlib.sha256(url.encode() + b"\n" + content).hexdigest()


def usable(body: object) -> bool:
    """A finished answer with text in it. Not one that was cut off."""
    try:
        choice = body["choices"][0]
        return choice["finish_reason"] == "stop" and bool((choice["message"]["content"] or "").strip())
    except (KeyError, IndexError, TypeError):
        return False


class SavedAnswers:
    def __init__(self, folder: Path | None = None, max_age: timedelta = MAX_AGE):
        self.folder, self.max_age = folder or ANSWERS_DIR, max_age

    def get(self, key: str) -> dict | None:
        try:
            saved = json.loads((self.folder / f"{key}.json").read_text())
            recent = datetime.now(UTC) - datetime.fromisoformat(saved["saved_at"]) < self.max_age
            return saved["answer"] if recent and usable(saved["answer"]) else None
        except (OSError, ValueError, KeyError, TypeError):
            return None  # none, or unreadable: ask

    def put(self, key: str, answer: dict) -> None:
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            part = self.folder / f"{key}.{os.getpid()}.part"
            part.write_text(json.dumps({"saved_at": datetime.now(UTC).isoformat(), "answer": answer}, ensure_ascii=False))
            part.replace(self.folder / f"{key}.json")  # never half a file
        except OSError:
            pass  # saving is a convenience: the run goes on without it

    def files(self) -> list[Path]:
        return sorted(self.folder.glob("*.json")) if self.folder.is_dir() else []


# --- Spacing -----------------------------------------------------------------------------

class Pace:
    """What the provider last said about its per-minute token allowance. Providers that do not
    send these headers are never waited for."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self.limit = self.left = self.at = None

    def note(self, headers: httpx.Headers) -> None:
        try:
            limit, left = float(headers["x-ratelimit-limit-tokens"]), float(headers["x-ratelimit-remaining-tokens"])
        except (KeyError, ValueError):
            return
        if limit > 0:
            self.limit, self.left, self.at = limit, left, self.clock()

    def wait_for(self, chars: int) -> float:
        """Seconds until a request of this size should fit. The allowance refills evenly."""
        if self.limit is None:
            return 0.0
        need = min(chars / CHARS_PER_TOKEN + EXTRA_TOKENS, self.limit)
        per_second = self.limit / 60
        left = min(self.limit, self.left + (self.clock() - self.at) * per_second)
        return max(0.0, (need - left) / per_second)


pace = Pace()  # one allowance for the whole program


# --- The door ------------------------------------------------------------------------------

class ModelClient(DefaultHttpxClient):
    """The OpenAI client's own HTTP client, with the three steps before and after sending."""

    def __init__(self, answers: SavedAnswers | None = None, **options):
        super().__init__(**options)
        self.answers = answers or SavedAnswers()

    def send(self, request: httpx.Request, **options) -> httpx.Response:
        run = current_run.get()
        if run is None or options.get("stream"):
            return super().send(request, **options)
        saving, key = mode(), answer_key(str(request.url), request.content)
        if saving == "on" and (answer := self.answers.get(key)) is not None:
            run.reused_answer()
            return httpx.Response(200, json=answer, request=request)

        if (seconds := pace.wait_for(len(request.content))) > 0:
            run.pause(seconds)
        run.before_request()
        response = super().send(request, **options)
        pace.note(response.headers)
        if saving != "off" and response.status_code == 200:
            try:
                body = response.json()
            except ValueError:
                body = None
            if usable(body):
                run.answered(key, body)
        return response


def save_answers(answers: dict[str, dict]) -> None:
    for key, body in answers.items():
        SavedAnswers().put(key, body)
