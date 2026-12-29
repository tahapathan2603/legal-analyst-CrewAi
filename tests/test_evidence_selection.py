"""Evidence intelligence, offline: statutory structure, evidence selection,
the evidence package Task 2 is given, the reasoning guardrails, and the
regression against the saved Phase 8 Stage 3 run (RERA s.19).

Real statutory text comes from recorded India Code responses
(tests/fixtures/india_code/*.json, tests/fixtures/phase8_stage3_state.json);
made-up sections use invented wording. No Groq, no network.
"""

import json
from pathlib import Path

import pytest

from src.agents.legal_researcher import create_legal_researcher
from src.guardrails.absence_claims import absence_claims
from src.guardrails.research_findings import (
    contradiction,
    RecordedLookup,
    find_evidence_problems,
    lookup_key,
)
from src.schemas.research_findings import ResearchFindings, ResearchFindingsDraft
from src.schemas.research_plan import ResearchPlan
from src.schemas.statute import StatuteRetrievalResult
from src.tasks.evidence_selection import (
    MIN_USEFUL_CHARS,
    UNMATCHED_FLOOR_CHARS,
    allocate_evidence_budget,
    allocate_text_budget,
    cut_text,
    definition_terms,
    prepare_evidence,
    relevant_chars,
    select_evidence,
)
from src.tasks.legal_research import (
    PROMPT_TOKEN_LIMIT,
    TEXT_BUDGET_CHARS,
    build_retrieved_material,
    create_findings_task,
    estimate_request_tokens,
    evidence_refs,
    recorded_evidence,
)
from src.tasks.statute_structure import classify_line, compact_labels, parse_section, parse_units
from tests.acts import saved_retrieval
from tests.test_legal_researcher import ScriptedLLM

FIXTURES = Path(__file__).parent / "fixtures"
STAGE3 = json.loads((FIXTURES / "phase8_stage3_state.json").read_text())
PUNE = json.loads((FIXTURES / "india_code" / "pune_flat_results.json").read_text())


def pune_text(section: str) -> str:
    return next(r["text"] for r in PUNE if r["requested_section"] == section)


def stage3_text(section: str) -> str:
    return next(o["result"]["text"] for o in STAGE3["retrieval"]["outcomes"] if o["result"]["requested_section"] == section)


# Made-up statutory wording (no real Act), structured as India Code presents sections.
MADE_UP = "\n".join([
    "(1) A licensed operator shall display the tariff card at every counter.",
    "(2) The operator shall keep a register of complaints in the prescribed form.",
    "(3) The operator shall answer a written complaint within thirty days.",
    "(4) Where the operator fails to answer within the period in sub-section (3), the customer may claim a "
    "rebate of the fee paid together with interest at such rate as may be prescribed:",
    "Provided that no rebate is payable where the complaint was withdrawn.",
    "(5) The operator shall publish an annual summary of complaints.",
    "(6) The operator shall train its staff in the handling of complaints.",
])

WITH_CLAUSES = "\n".join([
    "(1) The customer is entitled to a rebate where the operator,—",
    "(a) fails to display the tariff card;",
    "(b) overcharges for a service;",
    "(c) fails to answer a complaint within thirty days;",
    "(d) closes a counter without notice;",
    "(e) refuses a refund of an unused fee;",
    "(f) loses a deposited article,",
    "and the rebate shall carry interest at such rate as may be prescribed:",
    "Provided that no rebate is payable where the customer caused the failure.",
    "(2) The operator shall pay the rebate within sixty days.",
])


# --- A. Statutory structure ---------------------------------------------------------

def test_section_without_subsections_is_one_operative_block():
    structure = parse_section(pune_text("5"))  # Limitation Act s.5: one paragraph plus explanation
    assert structure.reliable
    assert [b.kind for b in structure.blocks] == ["body"]
    assert structure.blocks[0].text == pune_text("5").strip("\n")


def test_numbered_subsections_become_blocks_in_order():
    structure = parse_section(stage3_text("19"))
    assert [b.label for b in structure.blocks] == [f"sub-section ({n})" for n in range(1, 12)]
    assert all(b.operative for b in structure.blocks)


def test_nested_clauses_closing_words_and_proviso_stay_with_their_subsection():
    structure = parse_section(pune_text("18"))  # RERA s.18
    first = structure.blocks[0]
    assert first.label == "sub-section (1)"
    assert [c.label for c in first.children] == ["clause (a) of sub-section (1)", "clause (b) of sub-section (1)"]
    tail = [u.text for u in first.tail]
    assert tail[0].startswith("he shall be liable on demand")  # the words closing the list
    assert tail[1].startswith("Provided that where an allottee does not intend to withdraw")
    assert "\n".join(b.text for b in structure.blocks) == pune_text("18").strip("\n")


def test_provisos_belong_to_the_subsection_they_qualify():
    structure = parse_section(stage3_text("20"))  # RERA s.20: four provisos to (1)
    assert len(structure.blocks) == 2
    assert sum(u.kind == "proviso" for u in structure.blocks[0].units) == 4
    assert structure.blocks[1].label == "sub-section (2)"


def test_explanations_and_exceptions_stay_in_the_operative_text_and_illustrations_are_separate():
    structure = parse_section(pune_text("74"))  # ICA s.74
    body, *illustrations = structure.blocks
    assert body.kind == "body" and "Exception.--" in body.text and body.text.count("Explanation.--") == 2
    assert [b.label for b in illustrations] == [f"Illustration ({c})" for c in "abcdefg"]
    assert not any(b.operative for b in illustrations)
    assert illustrations[0].text.startswith("Illustrations\n(a)")  # the heading travels with the first one


def test_roman_subclauses_are_told_from_lettered_clauses():
    text = "\n".join([
        "(1) The Commission shall have jurisdiction—",
        "(a) to entertain—",
        "(i) complaints where the value exceeds the limit;",
        "Provided that the Government may raise the limit.",
        "(ii) appeals against orders of a lower body;",
        "(b) to call for records.",
    ])
    kinds = [(u.marker, u.kind) for u in parse_units(text)]
    assert ("(i)", "subclause") in kinds and ("(ii)", "subclause") in kinds and ("(b)", "clause") in kinds
    definitions = "\n".join(["(g) \"government\" means—", "(i) the Union;", "(ii) a State;", "(h) \"house\" means a house;",
                             "(i) \"insurer\" means an insurer;", "(j) \"judge\" means a judge;"])
    kinds = [(u.marker, u.kind) for u in parse_units(definitions)]
    assert kinds.count(("(i)", "subclause")) == 1 and kinds.count(("(i)", "clause")) == 1


def test_inline_section_heading_before_the_first_subsection_is_understood():
    assert classify_line("^1[29A.Time limit for arbitral award.--^2[(1) The award shall be made") == ("subsection", "(1)")
    assert classify_line("^4 [(d) A gives B a bond") == ("clause", "(d)")


def test_state_amendments_are_a_separate_non_operative_block():
    text = pune_text("5") + "\nSTATE AMENDMENT\nUttar Pradesh.--\nAmendment of section 5.--In section 5, after (a) insert (b)."
    structure = parse_section(text)
    assert [b.kind for b in structure.blocks] == ["body", "state_amendments"]
    assert "(a) insert" in structure.blocks[1].text  # markers inside an amendment do not start clauses


def test_irregular_numbering_is_reported_not_invented():
    structure = parse_section("(2) Second comes first.\n(5) Then fifth.")
    assert not structure.reliable and len(structure.blocks) == 1
    assert parse_section("(1) One.\n(1A) One A.\n(2) Two.").reliable  # inserted sub-sections are fine
    assert parse_section("").blocks == [] and parse_section("\n\n").blocks == []


@pytest.mark.parametrize("text", [r["text"] for r in PUNE if r["text"]] +
                         [o["result"]["text"] for o in STAGE3["retrieval"]["outcomes"] if o["result"]["text"]])
def test_blocks_are_verbatim_slices_that_cover_the_whole_section(text):
    structure = parse_section(text)
    assert "\n".join(b.text for b in structure.blocks) == text.strip("\n")
    for block in structure.blocks:
        assert block.text in text
        for group in block.children:
            assert group.text in block.text


def test_compact_labels():
    labels = [f"sub-section ({n})" for n in (1, 2, 3, 5, 8)] + ["Illustration (a)", "Illustration (b)", "the operative text"]
    assert compact_labels(labels) == "sub-sections (1)-(3), (5), (8); Illustrations (a), (b); the operative text"
    assert compact_labels(["clause (c) of sub-section (2)", "clause (d) of sub-section (2)"]) == "clauses (c), (d) of sub-section (2)"


# --- B. Evidence selection ----------------------------------------------------------

def test_relevant_material_near_the_end_is_shown():
    chosen = select_evidence(MADE_UP, ["rebate", "interest"], limit=300)
    assert "(4) Where the operator fails to answer" in chosen.shown_text and "Provided that no rebate" in chosen.shown_text
    assert "sub-section (4)" in chosen.included and not chosen.complete
    assert chosen.rendered.startswith("[not shown: sub-sections (1)-(3)]")
    assert "sub-section (1)" in chosen.omitted and "sub-section (6)" in chosen.omitted


def test_relevant_material_in_the_middle_is_shown_with_gaps_marked():
    chosen = select_evidence(MADE_UP, ["thirty"], limit=100)
    assert chosen.included == ["sub-section (3)"]
    assert chosen.rendered == "[not shown: sub-sections (1), (2)]\n" + MADE_UP.split("\n")[2] + "\n[not shown: sub-sections (4)-(6)]"
    assert "[not shown" not in chosen.shown_text  # markers are never statutory text


def test_several_relevant_subsections_keep_document_order_and_separate_runs():
    chosen = select_evidence(MADE_UP, ["register", "annual"], limit=170)
    assert chosen.included == ["sub-section (2)", "sub-section (5)"]
    assert chosen.shown_text.index("(2) The operator") < chosen.shown_text.index("(5) The operator")
    assert len(chosen.runs) == 2 and all("[not shown" not in run for run in chosen.runs)


def test_the_whole_section_is_shown_when_it_fits():
    chosen = select_evidence(MADE_UP, ["rebate"], limit=len(MADE_UP))
    assert chosen.complete and chosen.shown_text == MADE_UP and chosen.omitted == [] and chosen.runs == (MADE_UP,)


def test_nothing_matching_shows_the_section_from_the_start():
    chosen = select_evidence(MADE_UP, ["elephant"], limit=160)
    assert chosen.included == ["sub-section (1)", "sub-section (2)"]
    assert chosen.reason.startswith("no part matched")


def test_a_relevant_subsection_too_long_for_its_share_is_shown_by_clauses_with_its_opening_and_closing_words():
    chosen = select_evidence(WITH_CLAUSES, ["refund", "complaint"], limit=330)
    assert "(1) The customer is entitled to a rebate where the operator" in chosen.shown_text  # chapeau
    assert "and the rebate shall carry interest" in chosen.shown_text  # closing words
    assert "Provided that no rebate is payable" in chosen.shown_text  # the condition that qualifies it
    assert "(e) refuses a refund" in chosen.shown_text and "(c) fails to answer a complaint" in chosen.shown_text
    assert "(a) fails to display" not in chosen.shown_text
    assert "clause (a) of sub-section (1)" in chosen.omitted and "sub-section (2)" in chosen.omitted
    assert "the opening and closing words of sub-section (1)" in chosen.included
    assert "[not shown: clause (a) of sub-section (1)]" in chosen.rendered or "[not shown: clauses (a), (b) of sub-section (1)]" in chosen.rendered


def test_opening_words_of_a_definitions_style_section_are_always_included():
    text = "In this Act, unless the context otherwise requires,—\n" + "\n".join(
        f"({c}) \"{c * 3}\" means the thing called {c * 3};" for c in "abcdefgh") + "\n(i) \"refund\" means money returned."
    chosen = select_evidence(text, ["refund"], limit=160)
    assert chosen.shown_text.startswith("In this Act, unless the context otherwise requires")
    assert "(i) \"refund\"" in chosen.shown_text and "(c) \"ccc\"" not in chosen.shown_text
    assert chosen.omitted == ["8 other definitions"] and 'the definition of "refund"' in chosen.included


def _definitions(*terms: str) -> str:
    return "In this Code, unless the context otherwise requires,—\n" + "\n".join(
        f'({chr(97 + i)}) "{t}" means the first thing;\n(i) with a part; and\n(ii) another part' for i, t in enumerate(terms))


def test_a_list_of_definitions_is_split_by_term_and_covers_the_text_exactly():
    text = _definitions("appropriate Government", "employee", "employer", "wages", "worker") + "\n(2) Other words have the meaning in that Act."
    structure = parse_section(text)
    assert [b.term for b in structure.blocks] == ["", "appropriate Government", "employee", "employer", "wages", "worker", ""]
    assert "\n".join(b.text for b in structure.blocks) == text
    assert structure.blocks[5].text.endswith("(ii) another part") and structure.blocks[-1].label == "sub-section (2)"
    assert not any(b.kind == "definition" for b in parse_section(_definitions("a one", "b two", "c three", "d four")).blocks)  # short: shown whole


def test_quoted_words_later_in_a_section_are_not_a_list_of_definitions():
    items = "\n".join(f'({c}) "bank {c}" as defined in that Act;' for c in "abcdef")
    explained = "Every such agreement is void.\nException 1.—This does not apply to a bank.\nExplanation.—In this Exception,—\n" + items
    examples = "The effect is as follows.\nIllustrations\n" + "\n".join(f'({c}) "Pay {c}{c}."' for c in "abcdef")
    for text in (explained, examples):
        assert not any(b.kind == "definition" for b in parse_section(text).blocks), text


def test_which_definitions_matter_is_decided_by_the_questions_first():
    text = _definitions("dispute", "employer", "retrenchment", "wages", "worker", "settlement")
    asked = "Is a workman entitled to notice before retrenchment under the Industrial Dispute Act? Can the workman go to court?"
    assert definition_terms(text, asked, "The employer shall pay wages. The employer shall give notice.") == ["worker", "retrenchment", "employer"]
    assert definition_terms(text, "What is a lease?", "") == []
    assert definition_terms("(1) An ordinary section.\n(2) About a worker.", asked, "") == []


def test_spare_room_is_not_filled_with_definitions_nobody_asked_about():
    text = _definitions("dispute", "employer", "retrenchment", "wages", "worker", "settlement")
    chosen = select_evidence(text, ["worker"], limit=len(text) - 50)
    assert 'the definition of "worker"' in chosen.included and chosen.omitted == ["5 other definitions"]
    assert '"wages"' not in chosen.rendered and "[not shown: other definitions]" in chosen.rendered


def test_the_wanted_definition_fits_even_when_many_sections_share_the_room():
    others = [("The buyer may ask for a refund. " * 60, ["refund"], None)] * 11
    filler = [f"other thing {i}" for i in range(20)]
    text = _definitions(*filler) + '\n(z) "worker" means ' + "any person employed for hire or reward " * 40
    shown = prepare_evidence([(text, ["worker"], None), *others], budget=8000)
    assert "for hire or reward " in shown[0].shown_text and 'the definition of "worker"' in shown[0].included
    assert "other thing" not in shown[0].shown_text and shown[0].omitted == ["20 other definitions"]
    assert sum(e.shown_chars for e in shown) <= 8000 and all(e.shown_chars for e in shown)


def test_illustrations_come_after_the_operative_text_and_in_order():
    s73 = pune_text("73")
    chosen = select_evidence(s73, ["compensation", "breach", "saltpetre", "ship"], limit=1100)
    assert chosen.included == ["the operative text"] and "Illustration (a)" in chosen.omitted
    bigger = select_evidence(s73, ["ship"], limit=2000)  # "ship" is in (b), (g), (r), not (a)
    assert bigger.included[:2] == ["the operative text", "Illustration (a)"]  # not the ones that match "ship"
    shown = [label for label in bigger.included if label.startswith("Illustration")]
    assert shown == sorted(shown)  # document order; an example too long for what is left is skipped, not reordered


def test_unknown_structure_falls_back_to_the_start_and_says_so():
    chosen = select_evidence("(3) Odd start.\n(7) Odder.\n" + "x" * 500, ["odd"], limit=100)
    assert not chosen.structure_known and chosen.cut and not chosen.complete
    assert "numbering was not understood" in chosen.reason and "first" in chosen.reason
    assert chosen.shown_text == cut_text("(3) Odd start.\n(7) Odder.\n" + "x" * 500, 100)[0]


def test_too_small_a_share_still_shows_the_start_of_the_most_relevant_block():
    chosen = select_evidence(MADE_UP, ["rebate"], limit=MIN_USEFUL_CHARS + 20)
    assert chosen.cut == ["sub-section (4)"] and chosen.shown_text.startswith("(4) Where the operator")


def test_question_ids_are_linked_through_matched_terms():
    chosen = select_evidence(MADE_UP, ["rebate", "register"], limit=700,
                             question_words={"Q1": ["rebate", "fee"], "Q2": ["register", "complaint"], "Q3": ["licence"]})
    assert chosen.question_ids == ["Q1", "Q2"]


def test_budget_allocation_serves_relevant_material_first_then_the_rest():
    # three sections: a long irrelevant one, a long relevant one, a short one
    wanted = [UNMATCHED_FLOOR_CHARS, 2000, 300]
    totals = [5000, 4000, 300]
    allocation = allocate_evidence_budget(wanted, totals, 4000)
    assert allocation[2] == 300 and allocation[1] >= 2000 and sum(allocation) <= 4000
    assert allocation[1] > allocation[0]  # the relevant section gets more than the irrelevant one
    assert allocate_text_budget([9541, 3140, 584], 6000)[2] == 584  # unchanged helper


def test_relevant_chars_counts_matching_operative_blocks_or_a_floor():
    assert relevant_chars(MADE_UP, ["rebate"]) == len(parse_section(MADE_UP).blocks[3].text) + 1
    assert relevant_chars(MADE_UP, ["elephant"]) == min(len(MADE_UP), UNMATCHED_FLOOR_CHARS)


def test_prepare_evidence_keeps_within_the_budget_and_uses_what_others_leave():
    sections = [(MADE_UP, ["rebate"], None), (WITH_CLAUSES, ["refund"], None), (pune_text("5"), [], None)]
    budget = 1500
    chosen = prepare_evidence(sections, budget)
    assert sum(e.shown_chars for e in chosen) <= budget
    assert chosen[2].complete  # the short section is shown whole
    assert "(4) Where the operator" in chosen[0].shown_text and "(e) refuses a refund" in chosen[1].shown_text
    assert budget - sum(e.shown_chars for e in chosen) < 200  # little of the budget is wasted


STAGE3_BUDGET = 6000  # the budget of the saved run: tight enough that s. 19 is shown in part


# --- The evidence package Task 2 is given ------------------------------------------------

@pytest.fixture
def stage3():
    plan = ResearchPlan.model_validate(STAGE3["plan"])
    return plan, saved_retrieval(STAGE3["retrieval"])


def test_task_2_sees_what_was_shown_and_what_was_not(stage3):
    plan, run = stage3
    material = build_retrieved_material(plan, run, STAGE3_BUDGET)
    s19 = next(b for b in material.split("\n\n") if ", s. 19 (" in b)
    assert "PARTLY SHOWN; not shown: sub-sections (2), (5), (6), (8)-(11)" in s19
    assert "[not shown: sub-sections (8)-(11)]" in s19
    s32 = next(b for b in material.split("\n\n") if ", s. 32 (" in b)
    assert "| shown whole" in s32 and "not shown" not in s32


def test_recorded_evidence_carries_runs_units_and_questions(stage3):
    plan, run = stage3
    evidence = {l.result.requested_section: l for l in recorded_evidence(plan, run.results, STAGE3_BUDGET)}
    s19 = evidence["19"]
    assert len(s19.runs) == 3 and "\n".join(s19.runs) == s19.shown_text
    assert s19.shown_units == ("sub-section (1)", "sub-section (3)", "sub-section (4)", "sub-section (7)")
    assert s19.omitted[0] == "sub-section (2)" and len(s19.omitted) == 7
    assert s19.question_ids == {"Q3", "Q4", "Q5", "Q6"}
    assert evidence["32"].text_complete and evidence["32"].omitted == ()


def test_diagnostics_record_coverage_without_statutory_text(stage3):
    plan, run = stage3
    refs = {r.section: r for r in evidence_refs(plan, run.results, STAGE3_BUDGET)}
    assert refs["19"].total_chars == 3216 and refs["19"].shown_chars < 3216 and not refs["19"].text_complete
    assert refs["19"].omitted_units[0] == "sub-section (2)" and refs["19"].structure_known is True
    assert "sub-section (4)" in refs["19"].shown_units and refs["19"].question_ids == ["Q3", "Q4", "Q5", "Q6"]
    dumped = json.dumps([r.model_dump() for r in refs.values()])
    assert "The allottee shall be entitled" not in dumped  # identifiers and names only


# --- C. Reasoning guardrails ------------------------------------------------------------

def partial_lookup(act, section, text, runs, omitted, question_ids=(), complete=False, url="https://indiacode.gov.in/x"):
    result = StatuteRetrievalResult(requested_act=act, requested_section=section, retrieval_status="retrieved",
                                    source_identified=True, message="ok", act_name=act, section_number=section,
                                    section_title="Title", text=text, source_url=url)
    return RecordedLookup(frozenset({lookup_key(act, section)}), result, "\n".join(runs), complete,
                          shown_runs=tuple(runs), shown_units=(), omitted=tuple(omitted), question_ids=frozenset(question_ids))


ACT = "Made-up Operators Act, 2001"
RUN_A = "\n".join(MADE_UP.split("\n")[3:5])  # (4) and its proviso
RUN_B = MADE_UP.split("\n")[6]  # (6)


def plan_for(plan_data, questions):
    plan_data["provision_leads"] = [{"act": ACT, "section": "9", "origin": "analyst_suggestion",
                                     "verification_status": "unverified", "confidence": "medium", "reason": "Rebates."}]
    plan_data["research_questions"] = [
        {"question_id": qid, "question": q, "related_issue_ids": ["I1"], "priority": "high", "source_types": ["statute"]}
        for qid, q in questions]
    return ResearchPlan.model_validate(plan_data)


def findings(statement, excerpt, status="answered", reason=None, complete=False):
    data = {
        "original_query": "q",
        "question_results": [{"question_id": "Q1", "question": "Rebate?", "related_issue_ids": ["I1"], "status": status,
                              "findings": [] if status == "unanswered" else
                              [{"statement": statement, "act_name": ACT, "section": "9", "supporting_excerpt": excerpt}],
                              "unanswered_reason": reason}],
        "provisions": [{"act_name": ACT, "section": "9", "retrieval_status": "retrieved", "text_complete": complete,
                        "verification_status": "unverified", "source_url": "https://indiacode.gov.in/x", "section_title": "Title"}],
        "limitations": ["Not legally verified."],
    }
    return ResearchFindingsDraft.model_validate(data)


@pytest.fixture
def rebate_plan(plan_data):
    return plan_for(plan_data, [("Q1", "Is a rebate with interest available for an unanswered complaint?")])


def evidence_partial(question_ids=("Q1",)):
    return [partial_lookup(ACT, "9", MADE_UP, [RUN_A, RUN_B], ["sub-sections (1)-(3)", "sub-section (5)"], question_ids)]


def test_supported_positive_conclusion_from_a_shown_run_passes(rebate_plan):
    draft = findings("A rebate with interest is available when the complaint goes unanswered.",
                     "the customer may claim a rebate of the fee paid together with interest")
    assert find_evidence_problems(draft, rebate_plan, evidence_partial()) == []


def test_a_quote_across_a_gap_is_rejected(rebate_plan):
    joined = "Provided that no rebate is payable where the complaint was withdrawn. (6) The operator shall train its staff"
    draft = findings("Staff must be trained.", joined)
    problems = find_evidence_problems(draft, rebate_plan, evidence_partial())
    assert any("does not appear in the retrieved text" in p and "[not shown: ...]" in p for p in problems)


def test_an_absence_claim_contradicted_by_an_unseen_part_is_rejected(rebate_plan):
    """Sub-section (2), not shown, is about a register."""
    draft = findings("Section 9 does not mention any register of complaints.",
                     "the customer may claim a rebate of the fee paid together with interest")
    problems = find_evidence_problems(draft, rebate_plan, evidence_partial())
    assert len(problems) == 1
    assert "says a provision lacks something" in problems[0] and '"register"' in problems[0]
    assert "Do not conclude that the provision lacks it" in problems[0]


def test_an_absence_claim_nothing_contradicts_is_kept(rebate_plan):
    """No part of the section, seen or unseen, speaks of a mode of payment. (The review
    adds a warning naming the unseen parts: tests/test_findings_review.py.)"""
    draft = findings("Section 9 does not specify the mode of payment of the rebate.",
                     "the customer may claim a rebate of the fee paid together with interest")
    assert find_evidence_problems(draft, rebate_plan, evidence_partial()) == []


def test_the_same_absence_claim_about_a_complete_section_is_allowed(rebate_plan):
    complete = [partial_lookup(ACT, "9", MADE_UP, [MADE_UP], [], ("Q1",), complete=True)]
    draft = findings("Section 9 does not provide any time limit for paying the rebate.",
                     "the customer may claim a rebate of the fee paid together with interest", complete=True)
    assert find_evidence_problems(draft, rebate_plan, complete) == []


def test_a_qualified_absence_claim_about_a_partial_section_is_allowed(rebate_plan):
    draft = findings("The parts of section 9 shown do not state a time limit for paying the rebate; sub-sections (1)-(3) "
                     "and (5) were not shown.", "the customer may claim a rebate of the fee paid together with interest")
    assert find_evidence_problems(draft, rebate_plan, evidence_partial()) == []


def test_unanswered_reason_cannot_deny_what_an_unseen_part_says(rebate_plan):
    draft = findings(None, None, status="unanswered", reason="No retrieved provision addresses a register of complaints.")
    problems = find_evidence_problems(draft, rebate_plan, evidence_partial())
    assert len(problems) == 1 and problems[0].startswith("Q1 unanswered_reason says a provision lacks something")
    qualified = findings(None, None, status="unanswered",
                         reason="The parts shown do not mention a register; sub-sections (1)-(3) and (5) were not shown.")
    assert find_evidence_problems(qualified, rebate_plan, evidence_partial()) == []


def test_absence_claims_about_other_questions_sections_are_not_blocked(rebate_plan):
    """A partial section linked to another question does not restrict this one."""
    draft = findings(None, None, status="unanswered", reason="Section 4 does not address a register of complaints.")
    assert find_evidence_problems(draft, rebate_plan, evidence_partial(question_ids=("Q7",))) == []
    # Without any question links at all (older evidence records), every partial section counts.
    assert len(find_evidence_problems(draft, rebate_plan, evidence_partial(question_ids=()))) == 1


def test_statements_about_retrieval_and_missing_evidence_are_not_absence_claims():
    for text in ("No provision of the Consumer Protection Act was retrieved, so its remedies cannot be identified.",
                 "The prescribed rate is set by rules, which were not retrieved.",
                 "Needs case law; no judgment retrieval tool is available.",
                 "Compensation is not payable for remote or indirect loss."):
        assert absence_claims(text) == [], text
    for text in ("The retrieved provisions do not contain any clause on refund.",
                 "No retrieved provision addresses the statutory interest rate.",
                 "Section 18 is silent on the time limit.",
                 "The interest rate is not stated in the retrieved provision."):
        assert absence_claims(text) != [], text


def test_reporting_two_sections_that_point_different_ways_is_legitimate_analysis(plan_data):
    plan = plan_for(plan_data, [("Q1", "Is a rebate with interest available for an unanswered complaint?")])
    other = "Made-up Tariffs Act, 2003"
    other_text = "(1) No rebate shall be payable under any other law in respect of a tariff dispute."
    evidence = evidence_partial() + [partial_lookup(other, "4", other_text, [other_text], [], ("Q1",), complete=True)]
    data = findings("A rebate with interest is available when the complaint goes unanswered.",
                    "the customer may claim a rebate of the fee paid together with interest").model_dump()
    data["question_results"][0]["findings"].append({
        "statement": "The Tariffs Act, however, bars rebates in tariff disputes, so the two provisions must be reconciled.",
        "act_name": other, "section": "4", "supporting_excerpt": other_text})
    data["question_results"][0]["status"], data["question_results"][0]["unanswered_reason"] = "partially_answered", (
        "Which provision prevails needs case law, which was not retrieved.")
    data["provisions"].append({"act_name": other, "section": "4", "retrieval_status": "retrieved", "text_complete": True,
                               "verification_status": "unverified", "source_url": "https://indiacode.gov.in/x",
                               "section_title": "Title"})
    plan = plan.model_copy(update={"provision_leads": plan.provision_leads + [plan.provision_leads[0].model_copy(
        update={"act": other, "section": "4"})]})
    assert find_evidence_problems(ResearchFindingsDraft.model_validate(data), plan, evidence) == []


# --- D. Regression: the saved Phase 8 Stage 3 run -----------------------------------------

def test_rera_s19_refund_subsection_now_reaches_task_2(stage3):
    """Before: the first 951 of 3,216 characters, ending before sub-section (4).
    Now: the sub-sections matching the plan, (4) among them."""
    plan, run = stage3
    s19 = next(r for r in run.results if r.requested_section == "19")
    previous_limit = dict(zip([r.requested_section for r in run.results],
                              allocate_text_budget([len(r.text) for r in run.results], STAGE3_BUDGET)))["19"]
    previously_shown, _ = cut_text(s19.text, previous_limit)
    assert len(previously_shown) == 951 and "(4) The allottee shall be entitled to claim the refund" not in previously_shown

    evidence = {l.result.requested_section: l for l in recorded_evidence(plan, run.results, STAGE3_BUDGET)}
    now = evidence["19"]
    assert "(4) The allottee shall be entitled to claim the refund of amount paid along with interest" in now.shown_text
    assert "sub-section (4)" in now.shown_units and not now.text_complete
    assert "sub-section (2)" in now.omitted and "sub-section (11)" in now.omitted
    assert sum(len(l.shown_text) for l in evidence.values()) <= STAGE3_BUDGET


def test_the_saved_quotes_are_still_in_the_text_shown(stage3):
    plan, run = stage3
    evidence = {l.result.requested_section: l for l in recorded_evidence(plan, run.results, STAGE3_BUDGET)}
    quotes = [(f["section"], f["supporting_excerpt"]) for q in STAGE3["findings"]["question_results"] for f in q["findings"]]
    assert len(quotes) == 3
    for section, quote in quotes:
        assert any(quote in run_text for run_text in evidence[section].runs), section


def test_the_saved_wrong_absence_claim_is_rejected(stage3):
    """The live run said the retrieved provisions contained no refund clause while
    s.19(4) was unseen. Against the text that run was shown, the claim is refused."""
    plan, run = stage3
    s19 = next(r for r in run.results if r.requested_section == "19")
    shown, _ = cut_text(s19.text, 951)
    then = [RecordedLookup(frozenset({lookup_key(s19.requested_act, "19")}), s19, shown, False, question_ids=frozenset({"Q3"}))]
    claim = next(q["unanswered_reason"] for q in STAGE3["findings"]["question_results"] if q["question_id"] == "Q3")
    assert "do not contain any clause on refund" in claim
    found = contradiction(claim, then)
    assert '"refund"' in found and "(4) The allottee shall be entitled to claim the refund" in found


def test_the_new_request_still_fits_the_token_limit(stage3):
    plan, run = stage3
    agent = create_legal_researcher(llm=ScriptedLLM([]))
    task = create_findings_task(agent, plan, run, TEXT_BUDGET_CHARS)
    assert estimate_request_tokens(task, agent) <= PROMPT_TOKEN_LIMIT


@pytest.mark.usefixtures("nothing_added")
def test_the_flow_records_coverage_in_findings_and_diagnostics(rera_plan, monkeypatch):
    from tests.acts import make_flow, rera_findings
    from tests.helpers import scripted_answer
    monkeypatch.setattr("src.tasks.legal_research.TEXT_BUDGET_CHARS", STAGE3_BUDGET)
    flow, llm = make_flow([rera_plan, scripted_answer(rera_findings())])
    flow.kickoff(inputs={"query": rera_plan.original_query})
    state = flow.state
    assert state.status == "completed"
    by_section = {p.section: p for p in state.findings.provisions}
    assert by_section["19"].coverage == "partial" and by_section["19"].omitted_units
    assert by_section["18"].coverage == "complete" and by_section["18"].omitted_units == []
    refs = {r.section: r for r in state.findings_diagnostics[0].evidence}
    assert refs["19"].omitted_units == by_section["19"].omitted_units and refs["19"].shown_chars < refs["19"].total_chars
    assert "PARTLY SHOWN; not shown: " in llm.prompts[-1]


def test_final_findings_carry_code_set_coverage(stage3):
    from src.guardrails.research_findings import attach_provenance
    plan, run = stage3
    evidence = recorded_evidence(plan, run.results, STAGE3_BUDGET)
    saved = ResearchFindingsDraft.model_validate(STAGE3["findings"])
    final = attach_provenance(saved, plan, evidence=evidence)
    by_section = {p.section: p for p in final.provisions}
    assert by_section["19"].coverage == "partial" and "sub-section (4)" in by_section["19"].shown_units
    assert by_section["19"].omitted_units[0] == "sub-section (2)"
    assert by_section["32"].coverage == "complete" and by_section["32"].omitted_units == []
    assert by_section["13"].coverage == "not_attempted"
    assert ResearchFindings.model_validate(final.model_dump())  # the model never supplies these: code did
