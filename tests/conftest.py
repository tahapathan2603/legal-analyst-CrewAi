"""Shared test fixtures. Tests here never call Groq, India Code or anything else."""

import copy
import json
import os
import socket
from pathlib import Path

os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"  # read when crewai is imported, so before any test module

import pytest

from src.config.llm_requests import Pace

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def plan_data() -> dict:
    """A valid ResearchPlan as a plain dict; each test gets its own copy to mutate."""
    data = json.loads((FIXTURES / "research_plan_flat_delay.json").read_text())
    return copy.deepcopy(data)


@pytest.fixture(autouse=True)
def waits(monkeypatch) -> list[float]:
    """No test really waits between retries; the waits asked for are recorded here."""
    asked: list[float] = []
    monkeypatch.setattr("src.config.llm_errors.sleep", asked.append)
    return asked


@pytest.fixture(autouse=True)
def no_saved_answers(monkeypatch, tmp_path):
    """Tests neither read nor write the real saved answers, and start without a known pace."""
    monkeypatch.setenv("LLM_CACHE", "off")
    monkeypatch.setattr("src.config.llm_requests.ANSWERS_DIR", tmp_path / "model_answers")
    monkeypatch.setattr("src.config.llm_requests.pace", Pace())


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """A test that tries to look up a host fails, even if the code under test copes
    with the error (discovery does, so a forgotten mock would otherwise go unnoticed)."""
    asked: list[str] = []

    def refuse(host, *args, **kwargs):
        asked.append(str(host))
        raise socket.gaierror("no network in tests")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield
    assert asked == [], f"this test tried to reach {sorted(set(asked))}"
