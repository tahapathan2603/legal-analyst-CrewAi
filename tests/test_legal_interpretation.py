"""Phase 5 offline: a made-up contract, India Code's recorded text, and answers written by hand.

Tested is the program: no sentence about the law without a passage, no law or court decision from the
model's memory, no answer where the research failed, and nothing left out without saying so. Whether
a real model reads the law well is measured live (docs/phase-5-legal-interpretation.md).
"""

import json

import pytest

import scripts.interpret_contract as script
from src.agents.legal_interpreter import ANSWER_RESERVE, create_legal_interpreter
from src.flows.legal_interpretation_flow import LegalInterpretationFlow, interpret_contract
from src.interpretation.checks import asserts_verdict, laws_named, refusal
from src.interpretation.interpret import NO_LAW, build_material, legal_sources
from src.interpretation.issues import accept_issues, contract_facts, issue_batches, issue_problems, research_query
from src.schemas.contract_analysis import ContractAnalysis, ContractFinding, ProvisionAnalysis
from src.schemas.legal_interpretation import ContractIssue, IssueAnswer, LegalFinding, LegalInterpretationReport, LegalSource
from src.schemas.research_findings import ResearchFindings
from src.tasks.document_understanding import request_tokens
from src.tasks.legal_interpretation import find_issues_task, interpret_task
from tests.acts import RERA, S18_EXCERPT, S18_URL, FakeIndex, Store, rera_findings
from tests.helpers import scripted_answer
from tests.test_document_understanding import DAY_USED_UP, refused
from tests.test_legal_researcher import ScriptedLLM

LATE = "If the Promoter hands over the flat late, the Buyer may not ask for the money back."
CLAUSES = {  # id: (number, heading, text)
    "P0002": ("1", "PRICE", "The Buyer must pay Rs. 50,00,000 to Sample Homes Private Limited."),
    "P0003": ("2", "DELAY", LATE),
    "P0004": ("3", "DISPUTES", "Disputes must be decided by the courts at Pune."),
}


def contract(**changes) -> ContractAnalysis:
    provisions = [ProvisionAnalysis(provision_ids=[i], number=n, heading=h, original_text=f"{n}. {t}", explanation=t, finding_ids=[f"F{i}"],
                                    categories=["governing_law"] if h == "DISPUTES" else []) for i, (n, h, t) in CLAUSES.items()]
    findings = [ContractFinding(finding_id=f"F{i}", provision_id=i, number=n, kind="duty", party="Buyer", sentence=t, source_block_ids=["b0001"]) for i, (n, h, t) in CLAUSES.items()]
    return ContractAnalysis(**{"document_id": "d1", "file_name": "flat.pdf", "document_type": "agreement for sale of a flat", "status": "complete",
                               "parties": {"Promoter": "Sample Homes Private Limited"}, "findings": findings, "provisions": provisions} | changes)


def issue(clauses=("P0003",), name="No refund for delay", question="Under Indian law, can a promoter exclude a refund if a flat is late?", reason="A statute may give the buyer a right to a refund."):
    return {"clauses": list(clauses), "issue": name, "question": question, "reason": reason}


def found(*issues) -> str:
    return json.dumps({"issues": list(issues)})


def point(text, *sources):
    return {"text": text, "sources": list(sources or ("L1",))}


def meaning(**changes) -> str:
    return json.dumps({
        "legal_position": [point("If possession is late, the promoter must return the amount with interest.")],
        "applies": "The Act may apply, because this is a sale of a flat by a promoter.",
        "analysis": [point("The clause takes away the refund that the passage gives.")],
        "implications": [point("The buyer may still be able to ask for the money back.")],
        "missing_facts": [{"fact": "Whether the project is registered", "why": "The Act may not cover small projects."}]} | changes)


@pytest.fixture
def run(rera_plan):
    """The whole flow with the real Legal Research Flow inside it. `research`: its two replies for each issue."""
    def go(*after, issues=(issue(),), research=None, analysis=None, differs=(), **more):
        research = [rera_plan, scripted_answer(rera_findings())] if research is None else research
        llm = ScriptedLLM([found(*issues), *research, *after], read=("19", "18"), differs=differs)
        return interpret_contract(analysis or contract(), llm=llm, store=Store(), index=FakeIndex(), **more), llm
    return go


# --- The whole way ----------------------------------------------------------------------------------------------------

def test_from_the_clause_to_the_law_and_back(run):
    report, llm = run(meaning())
    f, = report.findings
    assert report.status == "complete" and f.status == "interpreted"
    assert (f.issue.provision_ids, f.issue.numbers, f.clause_text) == (["P0003"], ["2"], f"2. {LATE}")
    source = next(s for s in f.sources if s.source_id == "L1")
    assert S18_EXCERPT in source.text and source.url == S18_URL and f.applicable_law == [f"{RERA}, s. 18"]
    assert f.legal_position[0].meaning == "compared" and f.analysis[0].source_ids == ["L1"] and f.missing_facts
    assert isinstance(f.research, ResearchFindings) and any("Court decisions were not searched" in limit for limit in report.limitations)
    assert S18_EXCERPT in llm.prompts[-1] and LATE in llm.prompts[-1]  # the interpreter sees both
    assert S18_EXCERPT in llm.meaning_prompts[0]  # and so does the second reading


def test_the_research_engine_is_asked_with_the_contract_in_mind(run):
    report, llm = run(meaning())
    query = llm.prompts[1]
    for words in ("can a promoter exclude a refund", LATE, "agreement for sale of a flat", "Jurisdiction: India", "the courts at Pune"):
        assert words in query
    assert [c["task"] for c in llm.calls] == ["find_issues", "legal_query_analysis", "legal_findings", "interpret_clause"]


def test_names_of_the_parties_do_not_go_into_the_query():
    i = ContractIssue(issue_id="I1", provision_ids=["P0002"], issue="x", question="May it?", reason="x")
    query = research_query(i, contract(), None)
    assert "Sample Homes" not in query and "the Promoter" in query


def test_what_the_research_left_open_is_passed_on(run):
    report, _ = run(meaning())
    assert any(limit.startswith("Not answered by the law that was found") for limit in report.findings[0].limitations)


def test_what_the_research_could_not_read_is_passed_on(run, rera_plan):
    from tests.acts import ACTS, RERA_ID
    llm = ScriptedLLM([found(issue()), rera_plan, scripted_answer(rera_findings()), meaning()], read=("19", "18"))
    report = interpret_contract(contract(), llm=llm, store=Store({RERA_ID: ACTS[RERA_ID]}), index=FakeIndex())
    limits = report.findings[0].limitations
    assert any("Indian Contract Act, 1872 was not read" in limit for limit in limits) and not any("user's request" in limit for limit in limits)


# --- Which clauses -----------------------------------------------------------------------------------------------------

def test_ordinary_clauses_cost_no_research(run):
    report, llm = run(issues=(), research=())
    assert report.status == "nothing_to_examine" and report.findings == [] and len(llm.prompts) == 1


@pytest.mark.parametrize("change, problem", [
    ({"clauses": ["P0999"]}, "names no clause"), ({"question": "Is this void under section 27 of the Indian Contract Act, 1872?"}, "names Indian Contract Act"),
    ({"reason": "The clause is void."}, "already answers"), ({"reason": "The clause may be void."}, None), ({}, None)])
def test_an_issue_is_a_question_and_no_answer(change, problem):
    problems = issue_problems(IssueAnswer(**issue() | change), contract().provisions)
    assert (problems == []) if problem is None else problem in problems[0]


def test_an_act_from_memory_never_reaches_the_research_as_if_the_user_named_it():
    bad = IssueAnswer(**issue(question="Is it void under section 27 of the Indian Contract Act, 1872?", reason="It is void."))
    (i,), dropped = accept_issues([[bad]], contract())
    assert "Indian Contract Act" not in i.question and LATE in i.question and "void" not in i.reason and dropped == 0


def test_an_act_that_the_clause_names_may_be_asked_about():
    a = contract()
    a.provisions[1].original_text += " Section 18 of the Real Estate (Regulation and Development) Act, 2016 is excluded."
    q = "Can section 18 of the Real Estate (Regulation and Development) Act, 2016 be excluded?"
    assert accept_issues([[IssueAnswer(**issue(question=q))]], a)[0][0].question == q


def test_issues_of_several_requests_are_taken_in_turns_and_repeats_are_joined():
    a = [IssueAnswer(**issue(name=n, question=q, clauses=c)) for n, q, c in (("A", "a?", ["P0002"]), ("B", "b?", ["P0003"]))]
    b = [IssueAnswer(**issue(name=n, question=q, clauses=c)) for n, q, c in (("C", "c?", ["P0004"]), ("A", "a?", ["P0003"]))]
    issues, _ = accept_issues([a, b], contract())
    assert [(i.issue_id, i.issue) for i in issues] == [("I1", "A"), ("I2", "C"), ("I3", "B")] and issues[0].provision_ids == ["P0002", "P0003"]


def test_a_clause_the_user_asks_about_is_examined_even_if_it_looks_ordinary(run):
    report, llm = run(meaning(), issues=(), requested=["P0002"])
    assert report.findings[0].issue.provision_ids == ["P0002"] and report.issues[0].requested
    assert "[P0003]" not in llm.prompts[0] and "The user asks about these clauses" in llm.prompts[0]


def test_more_issues_than_allowed_are_named(run):
    report, _ = run(meaning(), issues=(issue(), issue(["P0004"], "Courts at Pune", "May the parties choose the court?")), max_issues=1)
    assert len(report.findings) == 1 and "most important" in report.not_examined["I2"] and report.status == "partial"


# --- What is refused -------------------------------------------------------------------------------------------------------

SOURCE = [LegalSource(source_id="L1", act_name="Indian Contract Act, 1872", section="27", text="Every agreement by which any one is restrained from exercising a lawful profession is to that extent void.")]
SHOWN = "Indian Contract Act, 1872, s. 27 Every agreement ... is to that extent void. The employee shall not work for a competitor for 24 months. We were told of the Payment of Wages Act, 1936."


@pytest.mark.parametrize("text, reason", [
    ("Section 27 makes such an agreement void to that extent.", None),
    ("The clause may be void to the extent that it restrains the employee for 24 months.", None),
    ("The clause is void.", "passes judgement"), ("This term is perfectly valid.", "passes judgement"),
    ("The Specific Relief Act, 1963 may help.", "Specific Relief Act"), ("Section 74 may limit the sum.", "section 74"), ("It may fall under the IPC.", "IPC"),
    ("In Sharma v. Golikari the restraint might have been allowed.", "court decisions"), ("Courts have generally refused this.", "court decisions"),
    ("The Supreme Court may see it differently.", "court decisions"), ("A court may order payment.", None),
    ("The restraint may last only 12 months.", "12"), ("", "empty")])
def test_a_sentence_about_the_law_stays_within_what_was_found(text, reason):
    why = refusal(text, SOURCE, SHOWN, conclusion="Section 27 makes" not in text)
    assert (why is None) if reason is None else reason in why


def test_a_sentence_without_a_passage_is_refused():
    assert "no passage" in refusal("The employee may be free to work.", [], SHOWN, conclusion=True)


@pytest.mark.parametrize("text, verdict", [("It is void.", True), ("Is it void?", False), ("It may be void.", False), ("It needs a valid reason and a legal notice.", False),
                                           ("It is legally binding.", True), ("It may hurt. It violates the Act.", True)])
def test_verdicts(text, verdict):
    assert asserts_verdict(text) is verdict


@pytest.mark.parametrize("text, named", [
    ("Under the Indian Contract Act, this Act applies", []), ("the Indian Contract Act and the Arbitration and Conciliation Act, 1996", ["Arbitration and Conciliation Act, 1996"]),
    ("Labour Contract Act", ["Labour Contract Act"]), ("Under the Code of Civil Procedure", ["Code of Civil Procedure"]), ("article 21", ["article 21"])])
def test_laws_from_memory_are_seen(text, named):
    assert laws_named(text, SHOWN) == named


def test_refused_sentences_are_kept_apart_with_the_reason(run):
    bad = meaning(analysis=[point("The clause is void.")], implications=[point("The buyer may sue under the Consumer Protection Act, 2019.")])
    report, llm = run(bad, bad)
    f, = report.findings
    assert f.analysis == [] and f.implications == [] and f.legal_position and len(f.withheld) == 2
    assert "passes judgement" in llm.prompts[-1]  # it was asked once more, with the reason


def test_a_passage_id_that_does_not_exist_is_no_source(run):
    bad = meaning(analysis=[point("The clause may go too far.", "L99")])
    report, _ = run(bad, bad)
    assert report.findings[0].analysis == [] and "no passage" in report.findings[0].withheld[0].reason


def test_without_a_statement_of_the_law_there_is_no_analysis(run):
    bad = meaning(legal_position=[point("The Supreme Court has said that refunds are due.")])
    report, _ = run(bad, bad)
    f, = report.findings
    assert f.status == "not_interpreted" and f.analysis == [] and f.applicability is None and report.status == "partial"


def test_a_misread_statement_of_the_law_takes_its_conclusions_with_it(run):
    report, _ = run(meaning(), differs={"the promoter must return": ("different", "only if the buyer withdraws")})
    f, = report.findings
    assert f.status == "not_interpreted" and f.legal_position == [] and f.analysis == [] and "only if the buyer withdraws" in f.withheld[0].reason


def test_law_that_does_not_bear_on_the_clause_gives_no_position(run):
    report, _ = run(meaning(legal_position=[], analysis=[], implications=[]))
    assert report.findings[0].status == "no_law_found" and NO_LAW in report.findings[0].limitations


def test_a_report_cannot_name_a_source_it_does_not_have(run):
    data = run(meaning())[0].model_dump()
    data["findings"][0]["analysis"][0]["source_ids"] = ["L42"]
    with pytest.raises(ValueError, match="L42"):
        LegalInterpretationReport.model_validate(data)


# --- What fails ---------------------------------------------------------------------------------------------------------------

def test_failed_research_gives_no_legal_position_and_ends_the_run(run):
    report, llm = run(issues=(issue(), issue(["P0004"], "Courts", "May they?")), research=[refused(429, DAY_USED_UP)])
    f, = report.findings
    assert f.status == "research_failed" and f.legal_position == [] and "daily allowance" in f.limitations[0]
    assert "daily allowance" in report.not_examined["I2"] and len(llm.prompts) == 2  # the interpreter was not asked to fill the gap


def test_research_without_a_finding_says_so_and_asks_no_interpreter(run, rera_plan):
    nothing = rera_findings()
    for q in nothing["question_results"]:
        q.update(findings=[], status="unanswered", unanswered_reason="Not in the text.")
    report, llm = run(research=[rera_plan, scripted_answer(nothing)])
    assert report.findings[0].status == "no_law_found" and NO_LAW in report.findings[0].limitations
    assert [c["task"] for c in llm.calls][-1] == "legal_findings"


def test_a_failed_interpretation_keeps_the_law_that_was_found(run):
    report, _ = run(refused(429, DAY_USED_UP))
    f, = report.findings
    assert f.status == "not_interpreted" and f.sources and f.legal_position == [] and "not related to the clause" in f.limitations[-1]


def test_a_failure_at_the_start_is_no_all_clear():
    llm = ScriptedLLM([refused(429, DAY_USED_UP)])
    report = interpret_contract(contract(), llm=llm, store=Store(), index=FakeIndex())
    assert report.status == "not_possible" and "were not looked through" in report.limitations[0]


def test_clauses_phase_4_could_not_read_are_mentioned(run):
    report, _ = run(issues=(), research=(), analysis=contract(not_analysed={"P0009": "Not read"}))
    assert "1 clauses have no result from Phase 4" in report.limitations[0]


def test_doubts_of_phase_4_travel_along(run):
    a = contract()
    a.provisions[1].warnings = ["The clause is not clear."]
    assert "Reading clause 2: The clause is not clear." in run(meaning(), analysis=a)[0].findings[0].limitations


# --- Size --------------------------------------------------------------------------------------------------------------------

def test_every_request_fits_the_free_tier():
    agent = create_legal_interpreter(llm=ScriptedLLM([]))
    a = contract()
    many = [a.provisions[1].model_copy(update={"explanation": "The Buyer must pay what is due. " * 12}) for _ in range(60)]
    from src.interpretation.issues import clause_line
    for batch in issue_batches(many):
        assert request_tokens(find_issues_task(agent, "\n".join(map(clause_line, batch)), "x" * 60, "y" * 100, True, "z" * 1500), agent) + ANSWER_RESERVE <= 8000
    q = {"question_id": "Q1", "question": "q", "related_issue_ids": [], "status": "answered", "unanswered_reason": None,
         "findings": [{"statement": "s " * 100, "act_name": "Some Act, 1900", "section": str(n), "supporting_excerpt": f"{n} " + "the words of the law " * 40} for n in range(30)]}
    research = ResearchFindings(original_query="q", question_results=[q], provisions=[], limitations=[])
    i = ContractIssue(issue_id="I1", provision_ids=["P0003"], issue="x", question="q " * 100, reason="x")
    m = build_material(i, "clause " * 2000, "plain " * 500, contract_facts(a, None), research)
    assert request_tokens(interpret_task(agent, m.text, "x" * 60, "z" * 1500), agent) + ANSWER_RESERVE <= 8000
    assert m.sources and any("too long to examine" in limit for limit in m.limitations) and any("only its beginning" in limit for limit in m.limitations)


def test_every_passage_is_listed_once():
    f = {"statement": "s", "act_name": "Some Act, 1900", "section": "5", "supporting_excerpt": "The words."}
    q = {"question_id": "Q1", "question": "q", "related_issue_ids": [], "status": "answered", "unanswered_reason": None, "findings": [f, f | {"statement": "t"}]}
    assert [s.source_id for s in legal_sources(ResearchFindings(original_query="q", question_results=[q], provisions=[], limitations=[]))] == ["L1"]


# --- The command --------------------------------------------------------------------------------------------------------------

def test_the_command(tmp_path, monkeypatch, capsys, run):
    saved = tmp_path / "analysis.json"
    saved.write_text(contract().model_dump_json())
    monkeypatch.setattr("sys.argv", ["x", str(saved), "--dry-run"])
    assert script.main() == 0 and "20,000 tokens" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["x", str(saved), "--clause", "77"])
    assert script.main() == 1 and "No such clause" in capsys.readouterr().out
    report, _ = run(meaning())
    monkeypatch.setattr(script, "interpret_contract", lambda *a, **k: report)
    monkeypatch.setattr("sys.argv", ["x", str(saved), "--json", str(tmp_path / "out.json")])
    assert script.main() == 0
    shown = capsys.readouterr().out
    assert "What the law says\n    - If possession is late" in shown and "WHAT THIS DOES NOT COVER" in shown and S18_URL in shown
    assert LegalInterpretationReport.model_validate_json((tmp_path / "out.json").read_text()) == report


def test_the_steps_of_the_flow():
    assert {"find_issues", "anything_to_ask", "research_and_interpret", "second_reading", "write_report"} <= set(dir(LegalInterpretationFlow))
    assert LegalFinding.model_fields["research"].annotation == ResearchFindings | None
