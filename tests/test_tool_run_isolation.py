"""Regression tests: one StatuteRetrievalTool instance reused across research runs.

The tool keeps per-run state on the instance (recorded `results` and CrewAI's
`current_usage_count`). Each research run must start from a clean slate, so a
second run never sees the first run's results or inherits its spent lookups.
Offline: scripted model, mocked India Code.
"""

import httpx

from src.agents.legal_researcher import MAX_RETRIEVALS, create_legal_researcher
from src.flows.legal_research_flow import LegalResearchFlow
from src.tasks.legal_research import run_legal_research
from src.tools.statute_retrieval_tool import StatuteRetrievalTool
from tests.test_legal_researcher import (
    ICA,
    ScriptedLLM,
    fake_fetch,
    final,
    findings_dict,
    provision,
    q2_unanswered,
    report,
    s74_plan,  # noqa: F401  (pytest fixture)
    tool_call,
    with_lead_section,
)
from tests.test_statute_retrieval import ACT_SEARCH, EMPTY_SEARCH, SECTION_SEARCH, mock_client

S74_TEXT = "When a contract has been broken"
USAGE_LIMIT = "reached its usage limit"


def routed_client() -> httpx.Client:
    """Mocked India Code that serves s.74 and reports any s.9999 search as empty."""

    def handler(request: httpx.Request) -> httpx.Response:
        query = request.url.params.get("query", "")
        if "collection:ACT" in query:
            return httpx.Response(200, json=ACT_SEARCH)
        return httpx.Response(200, json=EMPTY_SEARCH if "9999" in query else SECTION_SEARCH)

    return httpx.Client(transport=httpx.MockTransport(handler))


def not_found_findings() -> dict:
    data = findings_dict(
        q1_status="unanswered", q1_findings=[],
        provisions=[provision(section="9999", status="section_not_found", url=None, title=None)],
    )
    data["question_results"][1] = q2_unanswered()
    return data


def test_reused_agent_second_run_has_only_its_own_results(s74_plan):
    """Run 1 retrieves s.74; run 2 (same agent, same tool) looks up s.9999 only."""
    llm = ScriptedLLM([
        tool_call("74"), report(), final(findings_dict()),                                   # run 1
        tool_call("9999"), report("9999", "section_not_found"), final(not_found_findings()),  # run 2
    ])
    tool = StatuteRetrievalTool(http_client=routed_client())
    agent = create_legal_researcher(llm=llm, tool=tool)

    first = run_legal_research(agent, s74_plan, fetch=fake_fetch)
    assert [r.requested_section for r in tool.results] == ["74"]
    assert tool.current_usage_count == 1

    second_plan = with_lead_section(s74_plan, "9999")
    second = run_legal_research(agent, second_plan, fetch=fake_fetch)
    assert [r.requested_section for r in tool.results] == ["9999"]   # run 1's result is gone
    assert tool.current_usage_count == 1                              # counted per run
    run2_task2_prompt = llm.prompts[-1]
    assert S74_TEXT not in run2_task2_prompt                          # no s.74 text leaks into run 2
    assert [p.section for p in second.findings.provisions] == ["9999"]
    assert first.findings.provisions[0].section == "74"               # run 1's result is unchanged


def test_flows_sharing_one_tool_keep_separate_lookup_counts(s74_plan):
    """The Flow's injected statute_tool is reused by every researcher it builds."""
    tool = StatuteRetrievalTool(http_client=mock_client())
    counts = []
    for _ in range(2):
        llm = ScriptedLLM([s74_plan, tool_call("74"), report(), final(findings_dict())])
        flow = LegalResearchFlow(llm=llm, statute_tool=tool, fetch=fake_fetch, suppress_flow_events=True)
        flow.kickoff(inputs={"query": s74_plan.original_query})
        assert flow.state.status == "completed"
        counts.append(flow.state.statute_lookups)
        assert len(tool.results) == 1
    assert counts == [1, 1]


def distinct_calls(n: int) -> list[str]:
    """n tool calls for different sections (CrewAI skips an identical repeat call)."""
    return [tool_call(str(74 + i)) for i in range(n)]


def test_lookup_limit_still_applies_within_a_run(s74_plan):
    calls = distinct_calls(MAX_RETRIEVALS + 1)
    llm = ScriptedLLM([*calls, report(), final(findings_dict())])
    tool = StatuteRetrievalTool(http_client=mock_client())
    agent = create_legal_researcher(llm=llm, tool=tool)

    run_legal_research(agent, s74_plan, fetch=fake_fetch)
    assert tool.current_usage_count == MAX_RETRIEVALS
    assert len(tool.results) == MAX_RETRIEVALS                         # the extra call never ran
    assert USAGE_LIMIT in llm.prompts[MAX_RETRIEVALS + 1]              # and the model was told so


def test_spent_limit_does_not_carry_into_the_next_run(s74_plan):
    """Run 1 uses every lookup; run 2 on the same tool can still retrieve."""
    run1 = distinct_calls(MAX_RETRIEVALS) + [report(), final(findings_dict())]
    run2 = [tool_call("74"), report(), final(findings_dict())]
    llm = ScriptedLLM(run1 + run2)
    tool = StatuteRetrievalTool(http_client=mock_client())
    agent = create_legal_researcher(llm=llm, tool=tool)

    run_legal_research(agent, s74_plan, fetch=fake_fetch)
    assert tool.current_usage_count == MAX_RETRIEVALS

    before = len(llm.prompts)
    second = run_legal_research(agent, s74_plan, fetch=fake_fetch)
    assert tool.current_usage_count == 1
    assert USAGE_LIMIT not in llm.prompts[before + 1]                  # the lookup ran
    assert S74_TEXT in llm.prompts[before + 1]
    assert second.findings.provisions[0].retrieval_status == "retrieved"


def test_start_run_clears_results_and_usage():
    tool = StatuteRetrievalTool(http_client=mock_client())
    tool.max_usage_count = MAX_RETRIEVALS
    tool.run(act_name=ICA, section="74")
    assert len(tool.results) == 1 and tool.current_usage_count == 1
    tool.start_run()
    assert tool.results == [] and tool.current_usage_count == 0
    assert tool.max_usage_count == MAX_RETRIEVALS                      # the limit itself is kept
