"""Offline tests for the Legal Researcher. No Groq, no India Code.

Two kinds of test:
  * Unit tests of the plan -> inputs hand-off and the evidence guardrail.
  * End-to-end runs of the real CrewAI agent/task loop, where a ScriptedLLM
    plays the model and India Code is replaced by mocked HTTP. Task 1: the
    model "decides" to call statute_retrieval, CrewAI runs our existing
    StatuteRetrievalTool and feeds the result back, and the model writes brief
    notes. Task 2: code builds the retrieved material from the tool's recorded
    results, there are no tools, and the model returns the findings JSON.
"""

import json

import httpx
import pytest
from crewai.llms.base_llm import BaseLLM
from pydantic import ValidationError

from src.agents.legal_researcher import AGENT_TEXT_LIMIT, MAX_RETRIEVALS, StatuteView, create_legal_researcher
from src.guardrails.research_findings import find_evidence_problems
from src.schemas.research_findings import ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.schemas.statute import StatuteRetrievalResult
from src.tasks.legal_research import (
    TEXT_BUDGET_CHARS,
    allocate_text_budget,
    build_retrieved_material,
    create_findings_task,
    create_retrieval_task,
    cut_text,
    is_request_too_large,
    research_inputs_from_plan,
    run_legal_research,
)
from src.tools.india_code import retrieve_statute
from src.tools.statute_retrieval_tool import StatuteRetrievalTool
from tests.test_statute_retrieval import EMPTY_SEARCH, S74_UUID, mock_client

ICA = "Indian Contract Act, 1872"
S74_URL = f"https://indiacode.gov.in/server/api/core/items/{S74_UUID}"
S74_EXCERPT = (
    "the party complaining of the breach is entitled, whether or not actual damage "
    "or loss is proved to have been caused thereby, to receive from the party who "
    "has broken the contract reasonable compensation"
)


# --- Fixtures and helpers ----------------------------------------------------

@pytest.fixture
def s74_plan(plan_data) -> ResearchPlan:
    """A valid plan for the s.74 query: one statute question, one case-law question."""
    plan_data.update(
        original_query="Explain reasonable compensation under Section 74 of the Indian Contract Act, 1872.",
        provision_leads=[{
            "act": ICA, "section": "74", "origin": "mentioned_by_user",
            "verification_status": "unverified", "confidence": "high", "reason": "Named by the user.",
        }],
        research_questions=[
            {"question_id": "Q1", "question": "What does the text of section 74 provide?",
             "related_issue_ids": ["I1"], "priority": "high", "source_types": ["statute"]},
            {"question_id": "Q2", "question": "How have courts interpreted reasonable compensation?",
             "related_issue_ids": ["I2"], "priority": "medium", "source_types": ["case_law"]},
        ],
    )
    return ResearchPlan.model_validate(plan_data)


def with_lead_section(plan: ResearchPlan, section: str | None) -> ResearchPlan:
    """The same plan, but its single lead points at another section (or none)."""
    lead = plan.provision_leads[0].model_copy(update={"section": section})
    return plan.model_copy(update={"provision_leads": [lead]})


def fake_fetch(act: str, section: str) -> StatuteRetrievalResult:
    """Ground truth for the guardrail, served from the same mocked India Code."""
    if section == "74":
        return retrieve_statute(act, section, client=mock_client())
    if section == "9999":
        return retrieve_statute(act, section, client=mock_client(section=EMPTY_SEARCH))
    return retrieve_statute(act, section, client=mock_client(status=503))


def provision(section="74", status="retrieved", url=S74_URL, title="Compensation for breach of contract where penalty stipulated for.",
              text_complete=None):
    return {"act_name": ICA, "section": section, "from_plan": True, "retrieval_status": status,
            "text_complete": status == "retrieved" if text_complete is None else text_complete,
            "verification_status": "unverified", "source_url": url, "section_title": title,
            "note": "test"}


def q2_unanswered():
    return {"question_id": "Q2", "question": "How have courts interpreted reasonable compensation?",
            "related_issue_ids": ["I2"], "status": "unanswered", "findings": [],
            "unanswered_reason": "Needs case law; no judgment retrieval tool is available."}


def findings_dict(q1_status="answered", excerpt=S74_EXCERPT, provisions=None, q1_findings=None):
    if q1_findings is None:
        q1_findings = [{"statement": "Compensation is capped at the named sum.",
                        "act_name": ICA, "section": "74", "supporting_excerpt": excerpt}]
    return {
        "original_query": "Explain reasonable compensation under Section 74 of the Indian Contract Act, 1872.",
        "question_results": [
            {"question_id": "Q1", "question": "What does the text of section 74 provide?",
             "related_issue_ids": ["I1"], "status": q1_status, "findings": q1_findings,
             "unanswered_reason": None if q1_status == "answered" else "Section not retrieved."},
            q2_unanswered(),
        ],
        "provisions": provisions if provisions is not None else [provision()],
        "limitations": ["Retrieved text is not legally verified."],
    }


def problems_for(data: dict, plan: ResearchPlan) -> list[str]:
    return find_evidence_problems(ResearchFindings.model_validate(data), plan, fake_fetch)


class ScriptedLLM(BaseLLM):
    """Stands in for the model: returns pre-written replies in order
    (an Exception reply is raised instead, like a failed API call).

    supports_function_calling() is False, so CrewAI uses its text protocol
    (Action / Action Input / Final Answer), which a script can produce.
    """

    def __init__(self, replies: list[str]):
        super().__init__(model="scripted-test-llm")
        self._replies = list(replies)
        self.prompts: list[str] = []
        self.calls: list[dict] = []  # what CrewAI passed on each call

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, response_model=None):
        text = messages if isinstance(messages, str) else "\n".join(str(m.get("content")) for m in messages)
        self.prompts.append(text)
        self.calls.append({"task": getattr(from_task, "name", None), "tools": tools,
                           "response_model": response_model})
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def supports_function_calling(self) -> bool:
        return False


def tool_call(section: str) -> str:
    return (
        "Thought: I need the official text.\nAction: statute_retrieval\n"
        f'Action Input: {{"act_name": "{ICA}", "section": "{section}"}}'
    )


def final(data: dict) -> str:
    return "Thought: I have what I need.\nFinal Answer: " + json.dumps(data)


def report(section="74", status="retrieved") -> str:
    """Task 1's final answer: brief notes (code passes the real text on)."""
    return (
        "Thought: Retrieval done.\nFinal Answer: RETRIEVAL NOTES\n"
        f"- {ICA}, s. {section}: looked up, {status}."
    )


def run_researcher(plan, replies, client):
    llm = ScriptedLLM(replies)
    tool = StatuteRetrievalTool(http_client=client)
    agent = create_legal_researcher(llm=llm, tool=tool)
    run = run_legal_research(agent, plan, fetch=fake_fetch)
    return run, llm, tool, agent


# --- Receiving the plan ---------------------------------------------------------

def test_plan_is_passed_as_selected_fields(plan_data):
    plan = ResearchPlan.model_validate(plan_data)  # Pune RERA plan from Phase 3
    inputs = research_inputs_from_plan(plan)
    assert set(inputs) == {"original_query", "jurisdiction", "legal_issues", "research_questions", "provision_leads"}
    assert "Q1" in inputs["research_questions"] and "Q2" in inputs["research_questions"]
    assert "I1" in inputs["legal_issues"] and "I2" in inputs["legal_issues"]
    assert "facts_provided" not in json.dumps(inputs)  # unneeded fields are not passed


def test_statutory_leads_identified_and_marked_unverified(plan_data):
    plan_data["provision_leads"][1]["section"] = None
    leads = research_inputs_from_plan(ResearchPlan.model_validate(plan_data))["provision_leads"]
    assert "act_name: Real Estate (Regulation and Development) Act, 2016 | section: 18" in leads
    assert "act_name: Indian Contract Act, 1872 | section: none given" in leads
    assert leads.count("UNVERIFIED") == 2


def test_questions_ordered_by_priority(plan_data):
    plan_data["research_questions"][0]["priority"] = "low"
    questions = research_inputs_from_plan(ResearchPlan.model_validate(plan_data))["research_questions"]
    assert questions.index("Q2") < questions.index("Q1")


def test_both_tasks_contain_the_plan(s74_plan):
    agent = create_legal_researcher(llm=ScriptedLLM([]), tool=StatuteRetrievalTool(http_client=mock_client()))
    for task in (create_retrieval_task(agent, s74_plan), create_findings_task(agent, s74_plan, [], fetch=fake_fetch)):
        assert "What does the text of section 74 provide?" in task.description
        assert "{research_questions}" not in task.description  # interpolated


def test_retrieval_task_has_tool_but_no_schema(s74_plan):
    """No output_pydantic means CrewAI adds no JSON-schema instruction while tools are on."""
    agent = create_legal_researcher(llm=ScriptedLLM([]), tool=StatuteRetrievalTool(http_client=mock_client()))
    task = create_retrieval_task(agent, s74_plan)
    assert task.output_pydantic is None and task.guardrail is None
    assert [t.name for t in task.tools] == ["statute_retrieval"]


def test_findings_task_has_schema_but_no_tools(s74_plan):
    agent = create_legal_researcher(llm=ScriptedLLM([]), tool=StatuteRetrievalTool(http_client=mock_client()))
    task = create_findings_task(agent, s74_plan, [], fetch=fake_fetch)
    assert task.output_pydantic is ResearchFindings and task.guardrail is not None
    assert task.response_model is ResearchFindings  # schema sent once, as response_format
    assert task.tools == []
    assert len(agent.tools) == 1  # the agent itself keeps its tool


def test_researcher_uses_the_existing_tool_with_a_cap():
    agent = create_legal_researcher(llm=ScriptedLLM([]))
    assert len(agent.tools) == 1 and isinstance(agent.tools[0], StatuteRetrievalTool)
    assert agent.tools[0].max_usage_count == MAX_RETRIEVALS
    assert agent.tools[0].result_schema is StatuteView
    assert agent.allow_delegation is False


def test_injected_tool_gets_the_same_view_and_cap():
    tool = StatuteRetrievalTool(http_client=mock_client())
    create_legal_researcher(llm=ScriptedLLM([]), tool=tool)
    assert tool.result_schema is StatuteView and tool.max_usage_count == MAX_RETRIEVALS


def test_agent_sees_compact_output_but_code_gets_full_result():
    tool = StatuteRetrievalTool(http_client=mock_client())
    create_legal_researcher(llm=ScriptedLLM([]), tool=tool)
    full = tool.run(act_name=ICA, section="74")
    seen = json.loads(tool.format_output_for_agent(full))
    assert full.act_id and full.web_url and full.limitations          # code keeps everything
    assert "act_id" not in seen and "limitations" not in seen        # agent gets the essentials
    assert seen["source_url"] == S74_URL and seen["verification_status"] == "unverified"


def test_long_text_is_truncated_with_an_explicit_marker():
    long_text = "A" * (AGENT_TEXT_LIMIT + 500)
    view = StatuteView(retrieval_status="retrieved", verification_status="unverified", message="m", text=long_text)
    assert view.text.startswith("A" * AGENT_TEXT_LIMIT)
    assert "[TRUNCATED: 500 more characters not shown" in view.text
    assert StatuteView(retrieval_status="retrieved", verification_status="unverified", message="m", text="short").text == "short"


# --- End to end: real agent loop, scripted model, mocked India Code ------------

def test_successful_retrieval_end_to_end(s74_plan):
    run, llm, tool, agent = run_researcher(
        s74_plan, [tool_call("74"), report(), final(findings_dict())], mock_client()
    )
    findings = run.findings
    assert isinstance(findings, ResearchFindings)
    assert tool.current_usage_count == 1                              # the tool really ran
    assert "When a contract has been broken" in llm.prompts[1]        # and its text reached the model
    assert "RETRIEVAL NOTES" in run.retrieval.raw                     # task 1 returned its notes
    assert [r.retrieval_status for r in tool.results] == ["retrieved"]  # and the tool recorded the result
    p = findings.provisions[0]
    assert (p.retrieval_status, p.source_url, p.verification_status) == ("retrieved", S74_URL, "unverified")
    assert findings.question_results[1].status == "unanswered"        # case-law question
    assert run.findings_task.retry_count == 0


def test_findings_task_gets_real_tool_results_built_by_code(s74_plan):
    run, llm, tool, agent = run_researcher(
        s74_plan, [tool_call("74"), report(), final(findings_dict())], mock_client()
    )
    task2_prompt = llm.prompts[2]
    assert "RETRIEVED PROVISIONS (exact tool results)" in task2_prompt
    assert "When a contract has been broken" in task2_prompt and S74_URL in task2_prompt
    assert "RETRIEVAL NOTES" in task2_prompt                          # task 1 notes, as context only
    assert "This is the context you're working with" not in task2_prompt  # in the description instead


def test_no_request_carries_both_tools_and_a_schema(s74_plan):
    """The failure being fixed: tools + JSON schema in one request (Groq 'JSON' tool call)."""
    run, llm, tool, agent = run_researcher(
        s74_plan, [tool_call("74"), report(), final(findings_dict())], mock_client()
    )
    task1 = [c for c in llm.calls if c["task"] == "legal_retrieval"]
    task2 = [c for c in llm.calls if c["task"] == "legal_findings"]
    assert len(task1) == 2 and len(task2) == 1
    assert all(c["response_model"] is None for c in task1)           # tools, no schema
    assert all(not c["tools"] for c in task2)                        # schema, no tools
    assert task2[0]["response_model"] is ResearchFindings
    assert "You ONLY have access to the following tools" in llm.prompts[0]      # task 1 lists the tool
    assert "You ONLY have access to the following tools" not in llm.prompts[2]  # task 2 lists none
    for prompt in (llm.prompts[0], llm.prompts[2]):
        assert "Format your final answer according to the following OpenAPI schema" not in prompt


def test_agent_tools_are_restored_after_the_run(s74_plan):
    run, llm, tool, agent = run_researcher(
        s74_plan, [tool_call("74"), report(), final(findings_dict())], mock_client()
    )
    assert agent.tools == [tool]


def test_section_not_found_end_to_end(s74_plan):
    data = findings_dict(
        q1_status="unanswered", q1_findings=[],
        provisions=[provision(section="9999", status="section_not_found", url=None, title=None)],
    )
    run, llm, tool, agent = run_researcher(
        with_lead_section(s74_plan, "9999"),
        [tool_call("9999"), report("9999", "section_not_found"), final(data)],
        mock_client(section=EMPTY_SEARCH),
    )
    assert "section_not_found" in llm.prompts[1]
    assert run.findings.provisions[0].retrieval_status == "section_not_found"
    assert run.findings.question_results[0].findings == []
    assert run.findings_task.retry_count == 0


def test_source_unavailable_end_to_end(s74_plan):
    data = findings_dict(
        q1_status="unanswered", q1_findings=[],
        provisions=[provision(section="75", status="source_unavailable", url=None, title=None)],
    )
    run, llm, tool, agent = run_researcher(
        with_lead_section(s74_plan, "75"),
        [tool_call("75"), report("75", "source_unavailable"), final(data)],
        mock_client(status=503),
    )
    assert "source_unavailable" in llm.prompts[1]
    assert run.findings.provisions[0].source_url is None
    assert run.findings_task.retry_count == 0


def test_invented_text_is_rejected_and_corrected_end_to_end(s74_plan):
    invented = findings_dict(excerpt="Penalty clauses are always void in India and courts ignore them.")
    run, llm, tool, agent = run_researcher(
        s74_plan, [tool_call("74"), report(), final(invented), final(findings_dict())], mock_client()
    )
    assert run.findings_task.retry_count == 1                         # guardrail sent task 2 back once
    assert tool.current_usage_count == 1                              # the retry did not re-run task 1
    assert "does not appear in the retrieved text" in llm.prompts[-1]  # with specific feedback
    assert run.findings.question_results[0].findings[0].supporting_excerpt == S74_EXCERPT


def test_misreported_metadata_is_caught_in_task_2(s74_plan):
    """Task 2 is shown the real URL; if it still reports a wrong one, the guardrail catches it."""
    wrong = findings_dict(provisions=[provision(url="https://example.com/s74")])
    run, llm, tool, agent = run_researcher(
        s74_plan,
        [tool_call("74"), report(), final(wrong), final(findings_dict())],
        mock_client(),
    )
    assert run.findings_task.retry_count == 1
    assert "source_url must be copied exactly" in llm.prompts[-1]
    assert run.findings.provisions[0].source_url == S74_URL


# --- Guardrail rules (unit) ---------------------------------------------------

def test_valid_findings_pass(s74_plan):
    assert problems_for(findings_dict(), s74_plan) == []


def test_claiming_retrieval_that_failed_is_flagged(s74_plan):
    data = findings_dict(provisions=[provision(section="9999")])
    data["question_results"][0]["findings"] = []
    data["question_results"][0]["status"] = "unanswered"
    data["question_results"][0]["unanswered_reason"] = "x"
    plan = with_lead_section(s74_plan, "9999")
    assert any("tool returns 'section_not_found'" in p for p in problems_for(data, plan))


def test_altered_source_url_is_flagged(s74_plan):
    data = findings_dict(provisions=[provision(url="https://example.com/s74")])
    assert any("source_url must be copied exactly" in p for p in problems_for(data, s74_plan))


def test_finding_citing_unretrieved_section_is_flagged(s74_plan):
    data = findings_dict()
    data["question_results"][0]["findings"][0]["section"] = "73"
    assert any("not in provisions as looked up" in p for p in problems_for(data, s74_plan))


def test_missing_question_is_flagged(s74_plan):
    data = findings_dict()
    data["question_results"].pop()
    assert any("Missing results for research questions ['Q2']" in p for p in problems_for(data, s74_plan))


def test_answered_without_findings_is_flagged(s74_plan):
    data = findings_dict(q1_findings=[])
    assert any("has no findings" in p for p in problems_for(data, s74_plan))


def test_unanswered_without_reason_is_flagged(s74_plan):
    data = findings_dict()
    data["question_results"][1]["unanswered_reason"] = None
    assert any("unanswered_reason is required" in p for p in problems_for(data, s74_plan))


def test_not_attempted_lead_needs_no_lookup(s74_plan):
    data = findings_dict()
    data["provisions"].append(provision(section="73", status="not_attempted", url=None, title=None))
    assert problems_for(data, s74_plan) == []


def test_findings_cannot_claim_verification():
    data = findings_dict()
    data["provisions"][0]["verification_status"] = "verified"
    with pytest.raises(ValidationError, match="verification_status"):
        ResearchFindings.model_validate(data)


def test_guardrail_reads_raw_json_and_explains_schema_errors(s74_plan):
    """If the answer arrives as text, output.pydantic is None at guardrail time."""
    from crewai.tasks.task_output import TaskOutput
    from src.guardrails.research_findings import make_findings_guardrail

    guardrail = make_findings_guardrail(s74_plan, fetch=fake_fetch)
    ok, findings = guardrail(TaskOutput(description="t", raw="Final:\n" + json.dumps(findings_dict()), agent="t"))
    assert ok is True and isinstance(findings, ResearchFindings)

    broken = findings_dict()
    del broken["limitations"]
    ok, feedback = guardrail(TaskOutput(description="t", raw=json.dumps(broken), agent="t"))
    assert ok is False and "limitations" in feedback


def test_findings_schema_has_no_anyof_with_enum_or_const():
    """Groq's structured-output validator mishandles anyOf[enum, const] (live run 4:
    it rejected "retrieved" with "value must be 'not_attempted'"). The only anyOf
    allowed in the schema we send is the nullable string, which Groq handles."""
    from openai.lib._pydantic import to_strict_json_schema

    def anyofs(node):
        if isinstance(node, dict):
            if "anyOf" in node:
                yield node["anyOf"]
            for value in node.values():
                yield from anyofs(value)
        elif isinstance(node, list):
            for value in node:
                yield from anyofs(value)

    schema = to_strict_json_schema(ResearchFindings)
    for branches in anyofs(schema):
        assert sorted(b.get("type") for b in branches) == ["null", "string"], branches
    status = schema["$defs"]["ProvisionResult"]["properties"]["retrieval_status"]
    assert "retrieved" in status["enum"] and "not_attempted" in status["enum"]
