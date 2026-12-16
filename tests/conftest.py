"""Shared test fixtures. Tests here never call Groq."""

import copy
import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def plan_data() -> dict:
    """A valid ResearchPlan as a plain dict; each test gets its own copy to mutate."""
    data = json.loads((FIXTURES / "research_plan_flat_delay.json").read_text())
    return copy.deepcopy(data)
