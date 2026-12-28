"""The two command-line scripts, run whole with a scripted model and a mock India Code."""

import sys

import httpx
import openai
import pytest

import scripts.run_legal_research_flow as flow_script
import scripts.run_legal_researcher as steps_script
from src.config.llm_requests import mode
from tests.test_flow_discovery import RERA_IC, happy_replies, india_code, offline_discover, rera_plan  # noqa: F401
from tests.test_india_code_index import FakeIndex
from tests.test_legal_research_flow import FlowLLM
from tests.test_missing_facts import VAGUE, vague_plan  # noqa: F401
from tests.test_legal_researcher import s74_plan  # noqa: F401
from tests.test_retrieval_queue import tool

SCRIPTS = [flow_script, steps_script]


@pytest.fixture
def run(monkeypatch, capsys):
    """Run a script's main() with these arguments; returns (exit code, output, llm)."""
    def go(script, replies, *arguments):
        llm = FlowLLM(replies)
        if script is flow_script:
            real = flow_script.LegalResearchFlow
            monkeypatch.setattr(script, "LegalResearchFlow", lambda **kw: real(
                llm=llm, statute_tool=tool(), discover=offline_discover(), index=FakeIndex(), suppress_flow_events=True, **kw))
        else:
            for name in ("create_query_analyst", "create_legal_researcher"):
                real_agent = getattr(steps_script, name)
                monkeypatch.setattr(script, name, lambda make=real_agent, **kw: make(llm=llm, **kw))
            real_discover = steps_script.discover_for_plan
            monkeypatch.setattr(script, "discover_for_plan", lambda plan, index: real_discover(plan, offline_discover(), index=index))
            monkeypatch.setattr(script, "StatuteRetrievalTool", tool)
            monkeypatch.setattr(script, "IndiaCodeIndex", FakeIndex)
            monkeypatch.setattr(script, "ActStore", lambda: None)
        monkeypatch.setattr(sys, "argv", ["script", *arguments])
        code = script.main()
        return code, capsys.readouterr().out, llm
    return go


@pytest.mark.parametrize("script", SCRIPTS)
def test_a_complete_run_prints_findings_sources_and_the_checks_limits(script, run, rera_plan):  # noqa: F811
    code, out, _ = run(script, happy_replies(rera_plan), rera_plan.original_query)
    assert code == 0
    assert "FINDING : On delay the promoter must return" in out and f"({RERA_IC}, s. 18, " in out
    assert "footnote: ^1. Subs. by Act 6 of 1899" in out
    assert "CHECKS BY CODE:" in out and "not whether the law is read correctly" in out


@pytest.mark.parametrize("script", SCRIPTS)
def test_too_few_facts_prints_the_questions(script, run, vague_plan):  # noqa: F811
    code, out, llm = run(script, [vague_plan], VAGUE)
    assert code == 2 and "MORE FACTS NEEDED" in out and "? What exactly happened?" in out and "--proceed-anyway" in out
    assert len(llm.prompts) == 1


@pytest.mark.parametrize("script", SCRIPTS)
def test_added_facts_reach_the_model(script, run, rera_plan):  # noqa: F811
    _, _, llm = run(script, happy_replies(rera_plan), "A builder is late.", "--facts", "The flat is in Pune.")
    assert "The flat is in Pune." in llm.prompts[0]


@pytest.mark.parametrize("script", SCRIPTS)
def test_a_failed_request_prints_a_report_not_a_traceback(script, run):
    def refuse(prompt):
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        raise openai.RateLimitError("Rate limit reached in organization org_abc123 on tokens per day (TPD)",
                                    response=httpx.Response(429, request=request), body=None)
    code, out, _ = run(script, [refuse], "A builder is late.")
    assert code == 1 and "FAILED" in out and "org_abc123" not in out


@pytest.mark.parametrize("script", SCRIPTS)
def test_fresh_asks_the_model_again(script, run, vague_plan):  # noqa: F811
    assert mode() == "off"  # as the tests set it
    _, out, _ = run(script, [vague_plan], VAGUE, "--fresh")
    assert mode() == "fresh" and "MORE FACTS NEEDED" in out
