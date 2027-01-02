"""Offline tests for the Legal Researcher. No Groq, no India Code.

Two kinds of test:
  * Unit tests of the plan -> inputs hand-off and the evidence guardrail.
  * End-to-end runs: code reads the plan's sections from recorded India Code
    text (tests/acts.py), then the real CrewAI findings task runs with a
    ScriptedLLM playing the model, which has no tools.
"""

import json
import re

import pytest
from crewai.llms.base_llm import BaseLLM
from pydantic import ValidationError

from src.agents.legal_researcher import create_legal_researcher
from src.guardrails.research_findings import RecordedLookup, find_evidence_problems, lookup_key
from src.schemas.research_findings import ResearcherAnswer, ResearchFindings, ResearchFindingsDraft
from src.schemas.research_plan import ResearchPlan
from src.schemas.statute import StatuteRetrievalResult
from src.tasks.meaning_check import MeaningAnswer, MeaningAnswers
from src.tasks.legal_research import create_findings_task, research_inputs_from_plan, run_legal_research
from src.tasks.section_picker import QuestionPicks, SectionPicks
from tests.acts import ACTS, ICA, ICA_ID, S74_EXCERPT, S74_URL, Store, read_sections
from tests.helpers import scripted_answer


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


def with_lead_section(plan: ResearchPlan, section: str) -> ResearchPlan:
    """The same plan, but the user names another section."""
    lead = plan.provision_leads[0].model_copy(update={"section": section})
    return plan.model_copy(update={"provision_leads": [lead], "original_query": plan.original_query.replace("74", section)})


def fake_fetch(act: str, section: str) -> StatuteRetrievalResult:
    """What a lookup gave: s. 74 with its recorded text, s. 9999 does not exist, India Code was down for any other."""
    asked = {"requested_act": act, "requested_section": section, "source_identified": section in ("74", "9999"), "message": ""}
    if section != "74":
        return StatuteRetrievalResult(**asked, retrieval_status="section_not_found" if section == "9999" else "source_unavailable")
    s74 = next(s for s in ACTS[ICA_ID] if s.number == "74")
    return StatuteRetrievalResult(**asked, retrieval_status="retrieved", act_name=f"The {ICA}", section_number="74", section_title=s74.title,
                                  text=s74.text, footnotes=s74.footnotes, source_url=s74.source_url)


def provision(section="74", status="retrieved", url=S74_URL, title="Compensation for breach of contract where penalty stipulated for.",
              text_complete=None):
    return {"act_name": ICA, "section": section, "retrieval_status": status,
            "text_complete": status == "retrieved" if text_complete is None else text_complete,
            "verification_status": "unverified", "source_url": url, "section_title": title}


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


def recorded(data: dict, fetch=fake_fetch, complete: bool | None = None) -> list[RecordedLookup]:
    """Evidence as if code had looked up every provision `data` reports, with its
    whole text searchable (text_complete as reported unless `complete` is given)."""
    lookups = []
    for p in data["provisions"]:
        if p["retrieval_status"] != "not_attempted":
            result = fetch(p["act_name"], p["section"])
            lookups.append(RecordedLookup(frozenset({lookup_key(p["act_name"], p["section"])}), result,
                                          result.text or "", p["text_complete"] if complete is None else complete))
    return lookups


def problems_for(data: dict, plan: ResearchPlan) -> list[str]:
    return find_evidence_problems(ResearchFindingsDraft.model_validate(data), plan, recorded(data))


class ScriptedLLM(BaseLLM):
    """Stands in for the model: returns pre-written replies in order
    (an Exception reply is raised instead, like a failed API call).

    supports_function_calling() is False, so CrewAI uses its text protocol
    (Action / Action Input / Final Answer), which a script can produce.

    When it is asked to choose sections, it chooses those numbered `read` from the
    list it is shown, outside the queue of replies. read=None: its choice is a reply.

    Asked whether statements mean what their source says, it says yes, also outside the queue,
    except for those that contain a text in `differs` {text: (verdict, problem)}. differs=None: a reply.
    """

    def __init__(self, replies: list[str], read=(), differs=()):
        super().__init__(model="scripted-test-llm")
        self._read = read
        self.pick_prompts: list[str] = []
        self._differs = differs if differs is None else dict(differs)
        self.meaning_prompts: list[str] = []
        self._replies = list(replies)
        self.prompts: list[str] = []
        self.calls: list[dict] = []  # what CrewAI passed on each call

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, response_model=None):
        text = messages if isinstance(messages, str) else "\n".join(str(m.get("content")) for m in messages)
        if response_model is SectionPicks and self._read is not None:
            self.pick_prompts.append(text)
            ids = [i for n in self._read for i in re.findall(rf"^(A\d+-{n}) ", text, re.MULTILINE)]
            first = re.search(r"^(Q\d+): ", text, re.MULTILINE).group(1)
            return SectionPicks(picks=[QuestionPicks(question_id=first, core=ids, supporting=[])])
        if response_model is MeaningAnswers and self._differs is not None:
            self.meaning_prompts.append(text)
            answers = []
            for key, statement in re.findall(r"^\[(S\d+)\] (.*)$", text, re.MULTILINE):
                verdict, problem = next((v for words, v in self._differs.items() if words in statement), ("same", None))
                answers.append(MeaningAnswer(statement=key, source_says="...", verdict=verdict, problem=problem))
            return MeaningAnswers(items=answers)
        self.prompts.append(text)
        self.calls.append({"task": getattr(from_task, "name", None), "tools": tools,
                           "response_model": response_model})
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply(text) if callable(reply) else reply

    def supports_function_calling(self) -> bool:
        return False


final = scripted_answer


def run_researcher(plan, replies, store=None):
    """The section the user named is read; the scripted model only writes findings."""
    llm = ScriptedLLM(replies)
    retrieval = read_sections(plan, store=store)
    return run_legal_research(create_legal_researcher(llm=llm), plan, retrieval), llm, retrieval


# --- Receiving the plan ---------------------------------------------------------

def test_plan_is_passed_as_selected_fields(plan_data):
    plan = ResearchPlan.model_validate(plan_data)  # Pune RERA plan from Phase 3
    inputs = research_inputs_from_plan(plan)
    assert set(inputs) == {"original_query", "research_questions"}  # what the model answers; the rest is code's
    assert "Q1" in inputs["research_questions"] and "Q2" in inputs["research_questions"]


def test_questions_ordered_by_priority(plan_data):
    plan_data["research_questions"][0]["priority"] = "low"
    questions = research_inputs_from_plan(ResearchPlan.model_validate(plan_data))["research_questions"]
    assert questions.index("Q2") < questions.index("Q1")


def test_findings_task_contains_the_plan(s74_plan):
    agent = create_legal_researcher(llm=ScriptedLLM([]))
    task = create_findings_task(agent, s74_plan, read_sections(s74_plan))
    assert "What does the text of section 74 provide?" in task.description
    assert "{research_questions}" not in task.description  # interpolated


def test_researcher_has_no_tools():
    """Retrieval is code's job now; the researcher only analyses evidence."""
    agent = create_legal_researcher(llm=ScriptedLLM([]))
    assert agent.tools == [] and agent.allow_delegation is False


def test_findings_task_has_schema_but_no_tools(s74_plan):
    agent = create_legal_researcher(llm=ScriptedLLM([]))
    task = create_findings_task(agent, s74_plan, read_sections(s74_plan))
    assert task.output_pydantic is ResearcherAnswer and task.guardrail is not None
    assert task.response_model is ResearcherAnswer  # schema sent once, as response_format
    assert task.guardrail_max_retries == 0  # retries are run by run_legal_research, not CrewAI
    assert task.tools == []


# --- End to end: real agent loop, scripted model, mocked India Code ------------

def test_successful_retrieval_end_to_end(s74_plan):
    run, llm, retrieval = run_researcher(s74_plan, [final(findings_dict())])
    findings = run.findings
    assert isinstance(findings, ResearchFindings)
    assert "When a contract has been broken" in llm.prompts[0]        # the text reached the model
    assert [(o.lookup.section, o.lookup.origin) for o in retrieval.outcomes] == [("74", "user_explicit")]
    p = findings.provisions[0]
    assert (p.retrieval_status, p.source_url, p.verification_status) == ("retrieved", S74_URL, "unverified")
    assert findings.question_results[1].status == "unanswered"        # case-law question
    assert run.findings_task.retry_count == 0


def test_findings_task_gets_the_text_that_was_read(s74_plan):
    run, llm, retrieval = run_researcher(s74_plan, [final(findings_dict())])
    task2_prompt = llm.prompts[0]
    assert "RETRIEVED TEXT:\nSECTION 1: Indian Contract Act, 1872, s. 74 (" in task2_prompt
    assert "[E1] ^1[When a contract has been broken" in task2_prompt
    assert S74_URL not in task2_prompt                                # the report gets it from the record
    assert run.findings.question_results[0].findings[0].source_url == S74_URL


def test_the_model_only_writes_findings(s74_plan):
    """One LLM request: the findings task, with a schema and no tools."""
    run, llm, retrieval = run_researcher(s74_plan, [final(findings_dict())])
    assert [c["task"] for c in llm.calls] == ["legal_findings"]
    assert not llm.calls[0]["tools"]
    assert llm.calls[0]["response_model"] is ResearcherAnswer
    assert "You ONLY have access to the following tools" not in llm.prompts[0]
    assert "Format your final answer according to the following OpenAPI schema" not in llm.prompts[0]


def test_section_not_found_end_to_end(s74_plan):
    data = findings_dict(
        q1_status="unanswered", q1_findings=[],
        provisions=[provision(section="9999", status="section_not_found", url=None, title=None)],
    )
    run, llm, retrieval = run_researcher(
        with_lead_section(s74_plan, "9999"), [final(data)])
    assert "s. 9999: section_not_found" in llm.prompts[0]
    assert run.findings.provisions[0].retrieval_status == "section_not_found"
    assert run.findings.question_results[0].findings == []
    assert run.findings_task.retry_count == 0


def test_an_act_that_cannot_be_read_end_to_end(s74_plan):
    data = findings_dict(q1_status="unanswered", q1_findings=[], provisions=[])
    run, llm, retrieval = run_researcher(
        s74_plan, [final(data)], Store({}))
    assert f"- {ICA}, s. 74" in llm.prompts[0].split("NOT RETRIEVED")[1]
    s74, act = run.findings.provisions
    assert (s74.section, s74.retrieval_status, s74.source_url, s74.origin) == ("74", "not_attempted", None, "user_explicit")
    assert "could not be read" in s74.note and "India Code did not answer" in act.note


def test_a_finding_without_real_evidence_is_refused_and_corrected_end_to_end(s74_plan):
    invented = findings_dict(excerpt="Penalty clauses are always void in India and courts ignore them.")
    run, llm, retrieval = run_researcher(
        s74_plan, [final(invented), final(findings_dict())])
    assert [a.outcome for a in run.diagnostics] == ["rejected", "accepted"]  # sent back once
    assert "E999 is not the id of any passage shown" in llm.prompts[-1]  # with specific feedback
    assert "Previous result" not in llm.prompts[-1]                    # not resending the answer
    assert S74_EXCERPT in run.findings.question_results[0].findings[0].supporting_excerpt


def test_amendment_footnotes_are_in_the_report_but_not_the_prompt(s74_plan):
    """Quotes keep India Code's "^1" markers, so the report must say what they refer to."""
    run, llm, retrieval = run_researcher(s74_plan, [final(findings_dict())])
    [p] = run.findings.provisions
    assert p.footnotes == retrieval.results[0].footnotes and len(p.footnotes) == 4
    assert p.footnotes[0] == "^1. Subs. by Act 6 of 1899, s. 4, for the first paragraph of s. 74."
    assert not any(f in llm.prompts[0] for f in p.footnotes)


def test_the_model_cannot_misreport_a_url_or_status(s74_plan):
    """Whatever it is asked to believe, the record is inserted by code."""
    wrong = findings_dict(provisions=[provision(url="https://example.com/s74", status="section_not_found")])
    run, llm, retrieval = run_researcher(s74_plan, [final(wrong)])
    p = run.findings.provisions[0]
    assert (p.source_url, p.retrieval_status) == (S74_URL, "retrieved")
    assert not {"source_url", "retrieval_status", "supporting_excerpt"} & set(json.dumps(ResearcherAnswer.model_json_schema()).split('"'))


def test_a_second_run_with_the_same_agent_sees_only_its_own_text(s74_plan):
    agent = create_legal_researcher(llm=(llm := ScriptedLLM([final(findings_dict()), final(findings_dict(
        q1_status="unanswered", q1_findings=[], provisions=[]))])))
    other = with_lead_section(s74_plan, "73")
    first = run_legal_research(agent, s74_plan, read_sections(s74_plan))
    second = run_legal_research(agent, other, read_sections(other))
    assert S74_EXCERPT in llm.prompts[0] and S74_EXCERPT not in llm.prompts[1]
    assert [[p.section for p in r.findings.provisions] for r in (first, second)] == [["74"], ["73"]]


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


def test_guardrail_reads_raw_json_and_explains_schema_errors():
    """If the answer arrives as text, output.pydantic is None at guardrail time."""
    from crewai.tasks.task_output import TaskOutput
    from src.guardrails.research_findings import make_findings_guardrail

    checks = []
    guardrail = make_findings_guardrail(lambda *check: checks.append(check))
    good = {"question_results": [{"question_id": "Q1", "status": "unanswered", "findings": [], "gap_type": "needs_case_law", "gap": "x"}]}
    ok, answer = guardrail(TaskOutput(description="t", raw="Final:\n" + json.dumps(good), agent="t"))
    assert ok is True and isinstance(answer, ResearcherAnswer)
    del good["question_results"][0]["gap_type"]
    ok, feedback = guardrail(TaskOutput(description="t", raw=json.dumps(good), agent="t"))
    assert ok is False and "gap_type" in feedback
    assert [c[2] is None for c in checks] == [True, False]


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

    schema = to_strict_json_schema(ResearcherAnswer)  # the schema actually sent to Groq
    for branches in anyofs(schema):
        assert sorted(b.get("type") for b in branches) == ["null", "string"], branches
    assert "from_plan" not in json.dumps(schema)  # provenance is set by code, not the model
