"""Phase 10.3: choosing sections from an Act's contents list. Offline: the model is scripted
and the Acts are small made-up ones, except where a saved live reply is named."""

import json

import pytest

from evaluation.compare_pickers import HELD_OUT, RUNS
from evaluation.score import load_cases
from src.config.llm_errors import LLMCallBudget
from src.guardrails.research_findings import find_evidence_problems
from src.legislation.registry import saved_registry
from src.legislation.resolver import ResolvedAct, resolve_plan_acts
from src.legislation.store import StoredSchedule, StoredSection
from src.schemas.research_plan import ResearchPlan
from src.schemas.retrieval import ActReplacement
from src.tasks.legal_research import build_retrieved_material, missing_leads, recorded_evidence
from src.tasks.section_picker import (
    ADDED_FROM,
    HINT_CHARS,
    MAX_ADDED,
    MAX_HINTS,
    MAX_LISTS_CHARS,
    MAX_PICKED,
    SHORTEST_LIST,
    SectionPicks,
    _word_stems,
    accept_picks,
    ask_picker,
    best_by_words,
    create_picker_llm,
    choose_sections,
    load_contents,
    picked_retrieval,
    picker_messages,
    picks_by_words,
    rank_sections,
    shortlist,
)
from src.tasks.source_notes import source_notes
from src.tools.india_code_index import IndexUnavailable
from tests import acts as recorded_acts
from tests.acts import ICA, ICA_ID, RERA, RERA_ID, S18_EXCERPT, lead
from tests.test_legal_researcher import ScriptedLLM


def section(number, title, text="This section says something of its own.", **more) -> StoredSection:
    return StoredSection(**dict(number=number, title=title, text=text, footnotes=[], marked_repealed=False,
                                source_url=f"https://item/{number}") | more)


RERA_SECTIONS = [
    section("17", "Transfer of title."),
    section("18", "Return of amount and compensation.",
            f"(1) If the promoter fails to give possession of an apartment, {S18_EXCERPT}"),
    section("19", "Rights and duties of allottees.",
            "(1) The allottee may obtain information.\n(4) The allottee shall be entitled to claim the refund of amount paid with interest."),
    section("20", "Omitted."),
    section("21", "Without text.", text=""),
]
ICA_SECTIONS = [section("73", "Compensation for loss or damage caused by breach of contract."),
                section("74", "Compensation for breach of contract where penalty stipulated for."),
                section("75", "Party rightfully rescinding contract, entitled to compensation.")]


def Store(acts=None, **more):
    """tests.acts.Store with the small made-up Acts above."""
    return recorded_acts.Store({RERA_ID: RERA_SECTIONS, ICA_ID: ICA_SECTIONS} if acts is None else acts, **more)


def picks(**by_question) -> SectionPicks:
    return SectionPicks.model_validate({"picks": [
        {"question_id": q, "core": core, "supporting": supporting} for q, (core, supporting) in by_question.items()]})


@pytest.fixture
def ready(rera_plan):
    """RERA (A1, no section named) and the Contract Act (A2, s.74 named by the user)."""
    plan, resolved = resolve_plan_acts(rera_plan, saved_registry())
    return plan, resolved, *load_contents(plan, resolved, Store())


def read(plan, contents, record, chosen, **more):
    return picked_retrieval(plan, contents, accept_picks(plan, contents, chosen, record), **more)


def sections_of(run):
    return [(o.lookup.origin, o.result.section_number) for o in run.outcomes]


# --- What the model is shown ----------------------------------------------------------


def test_the_list_has_the_acts_own_numbers_and_titles_and_nothing_repealed(ready):
    plan, _, contents, record = ready
    listing = contents[0].listing()
    assert "A1-18 Return of amount and compensation" in listing and "A1-19 Rights and duties of allottees" in listing
    assert "A1-20" not in listing and "A1-21" not in listing  # omitted; no text
    assert list(record.offered.values()) == [3, 3] and record.shortened == {}


def test_the_analysts_own_section_numbers_are_not_passed_on(rera_plan):
    leads = [*(l.model_dump() for l in rera_plan.provision_leads), lead(section="61", reason="Penalty from memory.")]
    plan, resolved = resolve_plan_acts(ResearchPlan.model_validate(rera_plan.model_dump() | {"provision_leads": leads}), saved_registry())
    contents, _ = load_contents(plan, resolved, Store())
    prompt = " ".join(m["content"] for m in picker_messages(plan, contents))
    assert "61" not in prompt and "from memory" not in prompt


def test_a_vague_title_gets_the_line_that_fits_the_question(ready):
    _, _, contents, _ = ready
    assert "entitled to claim the refund" in contents[0].hints["19"]
    assert '"' in contents[0].listing()


def test_hints_are_few_and_short(ready):
    plan, resolved, *_ = ready
    many = [section(str(n), f"Title {n}", "The allottee may claim a refund with interest for delayed possession " * 9) for n in range(60)]
    contents, _ = load_contents(plan, resolved, Store({RERA_ID: many, ICA_ID: ICA_SECTIONS}))
    hints = [h for a in contents for h in a.hints.values()]
    assert len(hints) == MAX_HINTS and max(map(len, hints)) <= HINT_CHARS + 4


def test_every_question_gets_its_best_match_a_line_whatever_the_number_of_acts(ready):
    """Q03 live: the lines went to every Act's best section, and ran out before the question on refunds."""
    plan, resolved, *_ = ready
    questions = [plan.research_questions[0].model_copy(update={"question_id": f"Q{n}", "question": f"Which rule covers topic{c * 4}?"})
                 for n, c in enumerate("abcdefgh", start=1)]
    plan = plan.model_copy(update={"research_questions": questions})
    # Each Act mentions every topic, but only RERA deals with it.
    rera = [section(str(n), f"Title {n}", f"The rule on topic{c * 4} is this one: topic{c * 4}, topic{c * 4}.") for n, c in enumerate("abcdefgh", start=1)]
    contract = [section(str(n), f"Heading {n}", f"This is a long section about other things, which only names topic{c * 4} once. " + "Filler words. " * 20)
                for n, c in enumerate("abcdefgh", start=1)]
    contents, _ = load_contents(plan, resolved, Store({RERA_ID: rera, ICA_ID: contract}))
    assert set(contents[0].hints) == {str(n) for n in range(1, 9)}


def test_word_forms_find_each_other():
    """The question said "replacement" of a "defective" fridge; section 39 says "replace" and "defect"."""
    assert _word_stems(["replacement", "defective", "refund", "right", "termination"]) == ["replace", "defect", "refund", "right", "termin"]
    acts = [section("38", "Procedure", "The Commission shall hear the parties."),
            section("39", "Findings", "The Commission may order the seller to replace the goods and remove the defect.")]
    assert rank_sections(acts, _word_stems(["replacement", "defective"]))[0].number == "39"


def test_words_of_the_acts_own_title_do_not_choose_the_line(ready):
    """Q03 live: "consumer" made the line of section 39 one about unidentifiable consumers, not "to replace the goods"."""
    plan, resolved, *_ = ready
    question = plan.research_questions[0].model_copy(update={"question": "Do the real estate development and regulation rules give a replacement for a flat?"})
    acts = {RERA_ID: [section("39", "Findings", "(a) to pay a sum for the regulation and development of real estate in the State as a whole; "
                              "(b) to replace the flat with another one of the same size;")], ICA_ID: ICA_SECTIONS}
    contents, _ = load_contents(plan.model_copy(update={"research_questions": [question]}), resolved, Store(acts))
    assert contents[0].hints["39"].startswith("(b) to replace the flat")


def test_the_line_answers_every_question_the_section_matches(ready):
    """Q03 live: the question that ranked section 39 highest did not say "replacement"; another one did."""
    plan, resolved, *_ = ready
    questions = [plan.research_questions[0].model_copy(update={"question_id": i, "question": q}) for i, q in (
        ("Q1", "What applies to defective goods?"), ("Q2", "Can the buyer get a replacement or refund?"))]
    acts = {RERA_ID: [section("39", "Findings", "(1) Where the goods suffer from a defect the Commission may make an order; "
                              "(b) to replace the goods with new ones without a defect;")], ICA_ID: ICA_SECTIONS}
    contents, _ = load_contents(plan.model_copy(update={"research_questions": questions}), resolved, Store(acts))
    assert contents[0].hints["39"].startswith("(b) to replace")


def test_a_long_act_is_shortened_and_the_report_says_so(ready):
    plan, resolved, *_ = ready
    long = [section(str(n), f"A title long enough to fill the list, number {n}") for n in range(1, 300)] + RERA_SECTIONS[1:3]
    long = [s.model_copy(update={"number": str(n)}) for n, s in enumerate(long, start=1)]
    contents, record = load_contents(plan, resolved, Store({RERA_ID: long, ICA_ID: ICA_SECTIONS}))
    assert {"300", "301"} <= {s.number for s in contents[0].offered} and len(contents[0].offered) <= 60
    assert "of its 301 sections are listed" in contents[0].listing()
    run = read(plan, contents, record, picks(Q1=(["A1-300"], [])))
    assert any("has 301 sections. Only the" in n for n in source_notes(run))


def test_the_neighbours_of_the_best_matches_stay_in_a_short_list():
    """Companies Act: "quits" shares no word with section 168, "Resignation of director"."""
    acts = [section(str(n), f"Accounts and audit {n}") for n in range(1, 100)]
    acts[49] = section("50", "Removal of directors", "A company may remove a director.")
    acts[50] = section("51", "Resignation", "He may give up his office by notice in writing.")
    assert rank_sections(acts, ["director"])[0].number == "50"
    assert {"50", "51"} <= {s.number for s in shortlist(acts, ["director"])}


# --- What is accepted -------------------------------------------------------------------


@pytest.mark.usefixtures("nothing_added")
def test_an_id_that_is_not_on_the_list_is_dropped_and_recorded(ready):
    plan, _, contents, record = ready
    run = read(plan, contents, record, picks(Q1=(["A1-18", "A1-99", "A7-1", "A1", "18", "A1-20"], []), Q99=(["A1-19"], [])))
    assert [s for _, s in sections_of(run)] == ["74", "18"]
    assert run.picker.not_on_the_list == ["A1-99", "A7-1", "A1", "18", "A1-20", "A1-19"]


def test_core_sections_come_before_supporting_ones_and_questions_take_turns(ready):
    plan, _, contents, record = ready
    first, second = [q.question_id for q in plan.research_questions][:2]
    plan = plan.model_copy(update={"research_questions": [q.model_copy(update={"priority": "high"}) for q in plan.research_questions]})
    got = accept_picks(plan, contents, picks(**{first: (["A1-18", "A1-19"], ["A1-17"]), second: (["A2-73", " [a1-18] "], [])}), record)
    assert [p.pick_id for p in got.picked] == ["A1-18", "A2-73", "A1-19", "A1-17"]
    assert got.picked[0].question_ids == [first, second] and got.picked[-1].level == "supporting"


@pytest.mark.usefixtures("nothing_added")
def test_the_section_the_user_named_is_always_read_first(ready):
    plan, _, contents, record = ready
    run = read(plan, contents, record, picks(Q1=(["A1-18"], [])))
    assert sections_of(run) == [("user_explicit", "74"), ("section_picker", "18")]
    both = read(plan, contents, record, picks(Q1=(["A2-74", "A1-18"], [])))  # picked as well: read once
    assert sections_of(both) == sections_of(run) and both.outcomes[0].result.for_questions == ["Q1"]


def test_a_named_section_the_act_does_not_have_is_reported_not_replaced(ready):
    plan, resolved, *_ = ready
    contents, record = load_contents(plan, resolved, Store({RERA_ID: RERA_SECTIONS, ICA_ID: ICA_SECTIONS[:1]}))
    run = read(plan, contents, record, picks(Q1=(["A1-18"], [])))
    assert run.outcomes[0].result.retrieval_status == "section_not_found" and run.outcomes[0].result.text is None


@pytest.mark.usefixtures("nothing_added")
def test_what_goes_over_the_limit_is_named(ready):
    plan, _, contents, record = ready
    run = read(plan, contents, record, picks(Q1=(["A1-18", "A1-19", "A1-17"], [])), most=2)
    assert [s for _, s in sections_of(run)] == ["74", "18"]
    assert [(k.section, k.origin) for k in run.queue.skipped] == [("19", "section_picker"), ("17", "section_picker")]
    assert [m.section for m in missing_leads(run)] == ["19", "17"]
    assert 5 <= MAX_PICKED <= 10


# --- What code adds to the model's choice -----------------------------------------------------


@pytest.fixture
def asked(ready):
    """Four questions. Section 19 of RERA fits them all fairly; its title does not say so."""
    plan, resolved, *_ = ready
    questions = [plan.research_questions[0].model_copy(update={"question_id": f"Q{n}", "question": q, "priority": "high"}) for n, q in enumerate((
        "Can the buyer claim a refund?", "Is interest paid on the refund?", "Is the refund paid with interest?", "Who may claim a refund with interest?"), start=1)]
    return plan.model_copy(update={"research_questions": questions}), resolved


def test_a_section_the_model_passed_over_is_added_if_the_words_fit(asked):
    """Q07 live: the model never chose sections 18 and 19, the refund itself."""
    plan, resolved = asked
    run = choose(plan, resolved, Store(), picks(Q1=(["A1-17"], [])))
    assert sections_of(run)[:3] == [("user_explicit", "74"), ("section_picker", "17"), ("word_match", "19")]
    added = run.outcomes[2].result
    assert added.for_questions == ["Q1", "Q2", "Q3", "Q4"] and added.selected_by == "word_match"
    assert [p.section for p in run.picker.picked] == ["17"] and run.picker.added[0].section == "19"  # who chose what stays apart
    assert run.picker.chosen_by == "model" and not run.picker.problem


def test_what_is_added_takes_no_place_from_the_models_choice(asked):
    """In saved answers, giving two of the ten places to words lost the notice rule of Q04."""
    plan, resolved = asked
    many = [section(str(n), f"Title {n}") for n in range(1, 13)] + [
        section(str(n), "Money", "The buyer may claim a refund with interest.") for n in range(40, 45)]
    reply = picks(**{q.question_id: ([f"A1-{3 * n + i}" for i in (1, 2, 3)], []) for n, q in enumerate(plan.research_questions)})
    run = choose(plan, resolved, Store({RERA_ID: many, ICA_ID: ICA_SECTIONS}), reply)
    origins = [o for o, _ in sections_of(run)]
    assert origins == ["user_explicit"] + ["section_picker"] * (MAX_PICKED - 1) + ["word_match"] * MAX_ADDED


def test_a_pick_over_the_limit_comes_back_as_the_models_own(asked):
    plan, resolved = asked
    contents, record = load_contents(plan, resolved, Store())
    run = read(plan, contents, record, picks(Q1=(["A1-17", "A1-19"], [])), most=2)
    assert ("section_picker", "19") in sections_of(run) and "19" not in [k.section for k in run.queue.skipped]


def test_only_the_few_best_matches_can_be_added(asked):
    plan, resolved = asked
    pairs = ("refund", "possession", "penalty", "agent")  # every question has its own ten sections
    questions = [q.model_copy(update={"question": f"What about the {w}?"}) for q, w in zip(plan.research_questions, pairs)]
    contents, _ = load_contents(plan, resolved, Store({RERA_ID: [
        section(str(10 * i + n), "Money", f"On the {w}. " * (n + 1)) for i, w in enumerate(pairs) for n in range(10)], ICA_ID: ICA_SECTIONS}))
    plan = plan.model_copy(update={"research_questions": questions})
    best = best_by_words(plan, contents)
    assert len(best) == ADDED_FROM and best == best_by_words(plan, contents)


def test_a_section_that_fits_several_questions_comes_first(asked):
    plan, resolved = asked
    base = plan.research_questions[0]
    plan = plan.model_copy(update={"research_questions": [
        base.model_copy(update={"question_id": f"Q{n}", "question": f"Is there a remedy for {w}?"})
        for n, w in enumerate(("delay", "defects", "eviction"), start=1)]})
    contents, _ = load_contents(plan, resolved, Store({ICA_ID: [], RERA_ID: [
        section("1", "Eviction", "Eviction, eviction. " * 5),  # the best for the last question only
        section("2", "Delay", "Delay. " * 5), section("3", "Defects", "Defects. " * 5),
        section("4", "General", "In case of delay, of defects or of eviction the person may apply. ")]}))
    best = best_by_words(plan, contents)
    assert best[0].section == "4" and best[0].question_ids == ["Q1", "Q2", "Q3"]


def test_nothing_is_added_when_the_model_did_not_choose(asked):
    plan, resolved = asked
    assert choose(plan, resolved, Store(), "not json").picker.added == []
    assert choose(plan, resolved, Store(), picks()).picker.added == []


# --- An Act that replaced another ------------------------------------------------------------


def replaced(*new_acts):
    return [ActReplacement(old_act="Old Homes Act, 1950", new_act=n, new_act_id=i, repeal_section="92", source_url="https://item/92") for n, i in new_acts]


def test_both_models_are_told_which_act_replaced_the_old_one(ready):
    """Q10 live: the report said that the old Act's definition was missing, with the new Act in front of it."""
    plan = ready[0]
    resolved = [ResolvedAct(requested="Old Homes Act, 1950", status="name_not_matched")]
    contents, record = load_contents(plan, resolved, Store(), lambda name: replaced((RERA, RERA_ID)))
    assert "(it repealed: Old Homes Act, 1950)" in contents[0].listing().splitlines()[0]
    prompt = build_retrieved_material(plan, read(plan, contents, record, picks(Q1=(["A1-18"], []))))
    assert f"- Old Homes Act, 1950: named as repealed by {RERA}, s. 92" in prompt


def test_two_possible_replacements_are_not_given_as_the_answer(ready):
    plan = ready[0]
    resolved = [ResolvedAct(requested="Old Homes Act, 1950", status="name_not_matched")]
    contents, record = load_contents(plan, resolved, Store(), lambda name: replaced((RERA, RERA_ID), (ICA, ICA_ID)))
    assert contents == [] and "REPEALED" not in build_retrieved_material(plan, read(plan, contents, record, picks()))


# --- The size of the request ----------------------------------------------------------------


def test_the_longest_lists_are_cut_until_the_request_fits(asked, monkeypatch):
    """Q02, Q04 and Q10 live: Groq refused the request every time, so the model chose nothing."""
    plan, resolved = asked
    acts = {RERA_ID: [section(str(n), f"Title {n} of a section") for n in range(1, 200)] + [
        section("200", "Money", "The buyer may claim a refund with interest.")], ICA_ID: ICA_SECTIONS}
    whole, record = load_contents(plan, resolved, Store(acts))
    assert not whole[0].shortened and record.shortened == {}
    monkeypatch.setattr("src.tasks.section_picker.MAX_LISTS_CHARS", 6500)
    contents, record = load_contents(plan, resolved, Store(acts))
    assert sum(len(m["content"]) for m in picker_messages(plan, contents)) <= 6500
    assert "200" in {s.number for s in contents[0].offered} and len(contents[1].offered) == 3
    assert list(record.shortened.values()) == [200] and list(record.offered.values())[0] == len(contents[0].offered)
    monkeypatch.setattr("src.tasks.section_picker.MAX_LISTS_CHARS", 10)  # cannot fit: every Act keeps a few, and it ends
    assert [len(a.offered) for a in load_contents(plan, resolved, Store(acts))[0]] == [SHORTEST_LIST, 3]


def test_the_reserve_leaves_room_for_the_largest_request(monkeypatch):
    """Groq adds up to our reserve to the prompt and refuses more than 8,000 tokens."""
    asked_for = {}
    monkeypatch.setattr("src.tasks.section_picker.get_llm", lambda **k: asked_for.update(k))
    create_picker_llm()
    longest = max(json.loads(p.read_text())["completion_tokens"] for p in RUNS.rglob("*.json"))
    assert 1.5 * longest < asked_for["max_completion_tokens"] and MAX_LISTS_CHARS / 3.8 + asked_for["max_completion_tokens"] <= 8000


# --- The texts, and what the report says ----------------------------------------------------


@pytest.mark.usefixtures("nothing_added")
def test_the_text_is_the_acts_own_and_passes_the_evidence_checks(ready):
    from src.guardrails.findings_review import passage_index, review_answer
    from src.guardrails.research_findings import attach_provenance
    from src.schemas.research_findings import ResearcherAnswer
    from src.tasks.legal_research import provision_reports

    plan, _, contents, record = ready
    run = read(plan, contents, record, picks(Q1=(["A1-19"], [])))
    evidence = recorded_evidence(plan, run.results)
    [eid] = [i for i, (_, p) in passage_index(evidence).items() if "claim the refund" in p.text]
    rows = [{"question_id": q.question_id, "status": "unanswered", "findings": [], "gap_type": "section_not_retrieved",
             "gap": "The passages do not answer this."} for q in plan.research_questions]
    rows[0] |= {"status": "answered", "gap_type": "none", "gap": None, "findings": [
        {"statement": "An allottee may claim a refund of the amount paid with interest.", "evidence_ids": [eid]}]}
    draft = review_answer(ResearcherAnswer.model_validate({"question_results": rows}), plan, evidence,
                          provision_reports(evidence, missing_leads(run))).draft
    assert find_evidence_problems(draft, plan, evidence) == []
    [finding] = draft.question_results[0].findings
    assert (finding.section, finding.source_url) == ("19", "https://item/19")
    origins = {(p.section, p.origin) for p in attach_provenance(draft, plan, evidence=evidence).provisions}
    assert origins == {("74", "user_explicit"), ("19", "section_picker")}


def test_the_analysts_guesses_are_not_listed_as_missing(rera_plan):
    leads = [*(l.model_dump() for l in rera_plan.provision_leads), lead(section="61", reason="Penalty.")]
    plan, resolved = resolve_plan_acts(ResearchPlan.model_validate(rera_plan.model_dump() | {"provision_leads": leads}), saved_registry())
    contents, record = load_contents(plan, resolved, Store())
    run = read(plan, contents, record, picks(Q1=(["A1-18"], [])))
    material = build_retrieved_material(plan, run)
    assert "61" not in material and "SECTION 2: Real Estate" in material and "NOT RETRIEVED" not in material


def test_an_act_that_cannot_be_read_is_reported(ready):
    plan, resolved, *_ = ready
    contents, record = load_contents(plan, resolved, Store({RERA_ID: RERA_SECTIONS}))
    run = read(plan, contents, record, picks(Q1=(["A1-18"], [])))
    assert [(k.section, k.origin) for k in run.queue.skipped] == [("74", "user_explicit")]
    assert any(n.startswith(f"{ICA} was not read: India Code did not answer") for n in source_notes(run))
    material = build_retrieved_material(plan, run)
    assert f"NOT RETRIEVED (you know nothing about what these say):\n- {ICA}, s. 74" in material


def test_an_act_nothing_was_chosen_from_is_reported(ready):
    plan, resolved, *_ = ready
    plan = plan.model_copy(update={"original_query": "Can I claim a refund?"})  # names no section
    contents, record = load_contents(plan, resolved, Store())
    run = read(plan, contents, record, picks(Q1=(["A1-18"], [])))
    assert "No section was chosen from the list of sections of: The Indian Contract Act, 1872." in source_notes(run)


def test_an_old_copy_says_so(ready):
    plan, resolved, *_ = ready
    contents, record = load_contents(plan, resolved, Store(stale=True))
    run = read(plan, contents, record, picks(Q1=(["A1-18"], [])))
    assert all("copy saved on 01 December 2026" in r.limitations[0] for r in run.results)


# --- Repealed and unknown Acts ---------------------------------------------------------------

OLD = "Old Flats Act, 1950"


def replaced_by(*names):
    ids = {RERA: RERA_ID, ICA: ICA_ID}
    return lambda _: [ActReplacement(old_act=OLD, new_act=n, new_act_id=ids[n], repeal_section="92", source_url="https://repeal") for n in names]


@pytest.fixture
def old_act(rera_plan):
    query = f"Can I claim a refund under section 18 of the {OLD}?"
    leads = [lead(OLD, "18", origin="mentioned_by_user")]
    plan = ResearchPlan.model_validate(rera_plan.model_dump() | {"original_query": query, "provision_leads": leads})
    return plan, [ResolvedAct(requested=OLD, status="name_not_matched", note="not matched")]


@pytest.mark.usefixtures("nothing_added")
def test_one_replacement_is_read_but_the_old_section_number_is_not_used_in_it(old_act):
    plan, resolved = old_act
    contents, record = load_contents(plan, resolved, Store(), replaced_by(RERA))
    run = read(plan, contents, record, picks(Q1=(["A1-19"], [])))
    assert sections_of(run) == [("section_picker", "19")]
    assert (run.results[0].act_name, run.results[0].plan_act) == (contents[0].title, OLD)
    assert [(k.act_name, k.section) for k in run.queue.skipped] == [(OLD, "18")]
    assert any("named as repealed by" in n and "s. 92" in n and "searched instead" in n for n in source_notes(run))


def test_no_choice_is_made_between_two_replacements(old_act):
    plan, resolved = old_act
    contents, record = load_contents(plan, resolved, Store(), replaced_by(RERA, ICA))
    assert contents == [] and OLD in record.unread_acts
    notes = source_notes(picked_retrieval(plan, contents, record))
    assert len(notes) == 1 and "No choice was made" in notes[0]


def test_an_unknown_name_is_never_called_repealed(old_act):
    plan, resolved = old_act

    def down(_):
        raise IndexUnavailable("ConnectError")

    for ask in (None, lambda _: [], down):
        contents, record = load_contents(plan, resolved, Store(), ask)
        [note] = source_notes(picked_retrieval(plan, contents, record))
        assert "does not show that the Act does not exist or is not in force" in note
        assert ("could not be checked" in note) == (ask is down)


def test_an_act_is_offered_once_however_often_the_plan_names_it(old_act, ready):
    """Under two names, or as the Act that replaced another one of the plan."""
    plan, resolved, *_ = ready
    contents, _ = load_contents(plan, [*resolved, *resolved, *old_act[1]], Store(), replaced_by(RERA))
    assert [a.act_id for a in contents] == [RERA_ID, ICA_ID] and contents[0].plan_act == RERA


@pytest.mark.usefixtures("nothing_added")
def test_a_named_subsection_is_its_section_and_is_read_once(rera_plan):
    plan, resolved = resolve_plan_acts(recorded_acts.with_leads(rera_plan, [lead(section="18(1)")]), saved_registry())
    contents, record = load_contents(plan, resolved, Store())
    run = read(plan, contents, record, picks(Q1=(["A1-18", "A1-19"], [])))
    assert sections_of(run) == [("user_explicit", "18"), ("section_picker", "19")]
    assert run.results[0].requested_section == "18(1)" and run.queue.skipped == []


# --- Schedules ---------------------------------------------------------------------------------


@pytest.mark.usefixtures("nothing_added")
def test_schedule_entries_can_be_chosen_and_the_rest_is_reported(ready):
    plan, resolved, *_ = ready
    schedule = StoredSchedule(title="THE SCHEDULE", text="1. Refund of money. Three years.\n2. Pears.\n3. Plums.",
                              source_url="https://item", pdf_url="https://pdf")
    contents, record = load_contents(plan, resolved[:1], Store(schedules=[schedule]))
    assert "A1-S1-1 Refund of money" in contents[0].listing()
    run = read(plan, contents, record, picks(Q1=(["A1-S1-1", "A1-S1-9"], [])))
    [entry] = run.results
    assert (entry.source_type, entry.selected_by, entry.section_number) == ("schedule", "section_picker", "Schedule, item 1")
    assert run.lookups_made == 0 and run.picker.not_on_the_list == ["A1-S1-9"]
    assert any("Only item 1 was shown, chosen by the model" in n for n in source_notes(run))
    none = read(plan, contents, record, picks(Q1=(["A1-18"], [])))
    assert any("None was chosen as relevant" in n and "https://pdf" in n for n in source_notes(none))


# --- The request ---------------------------------------------------------------------------------


@pytest.mark.parametrize("as_text", [False, True])
def test_the_model_is_asked_once_with_the_required_form(ready, as_text):
    plan, _, contents, _ = ready
    reply = picks(Q1=(["A1-18"], []))
    llm, calls = ScriptedLLM([reply.model_dump_json() if as_text else reply], read=None), LLMCallBudget()
    assert ask_picker(llm, plan, contents, calls) == reply
    assert [c.step for c in calls.calls] == ["pick_sections"] and llm.calls[0]["response_model"] is SectionPicks


# --- When the model cannot choose (through the Flow: tests/test_flow_sections.py) --------------------


def choose(plan, resolved, store, reply):
    return choose_sections(plan, resolved, store, LLMCallBudget(), llm=ScriptedLLM([reply] * 3, read=None))


def test_code_takes_the_sections_sharing_most_words_with_each_question(ready):
    plan, resolved, *_ = ready
    questions = [plan.research_questions[0].model_copy(update={"question_id": i, "question": q}) for i, q in (
        ("Q1", "When must the promoter return the amount?"), ("Q2", "What compensation follows a breach of contract?"))]
    plan = plan.model_copy(update={"research_questions": questions, "original_query": "My builder is late."})
    run = choose(plan, resolved, Store(), "not json")
    assert run.picker.chosen_by == "words" and "could not be read" in run.picker.problem
    assert run.outcomes[0].result.section_number == "18" and run.outcomes[0].lookup.origin == "word_match"
    by_question = {q: {p.section for p in run.picker.picked if q in p.question_ids} for q in ("Q1", "Q2")}
    assert "18" in by_question["Q1"] and {"73", "74"} <= by_question["Q2"]
    assert all(r.selected_by == "word_match" for r in run.results)


def test_a_section_the_user_named_needs_no_replacement_choice(ready):
    """The model found nothing else: that is an answer, not a failure."""
    plan, resolved, *_ = ready
    run = choose(plan, resolved, Store(), picks())
    assert sections_of(run) == [("user_explicit", "74")] and (run.picker.chosen_by, run.picker.problem) == ("model", "")


def test_schedule_entries_are_matched_by_words_too(ready):
    plan, resolved, *_ = ready
    schedule = StoredSchedule(title="THE SCHEDULE", text="1. Refund of the interest on possession. Three years.\n2. Pears.\n3. Plums.",
                              source_url="https://item", pdf_url="https://pdf")
    run = choose(plan, resolved[:1], Store(schedules=[schedule]), "not json")
    [entry] = [r for r in run.results if r.source_type == "schedule"]
    assert (entry.section_number, entry.selected_by) == ("Schedule, item 1", "word_match")
    assert any("Only item 1 was shown, picked by shared words" in n for n in source_notes(run))


def test_the_same_words_give_the_same_choice(ready):
    plan, _, contents, _ = ready
    assert picks_by_words(plan, contents) == picks_by_words(plan, contents)


# --- The trial's records ------------------------------------------------------------------------------


def test_held_out_cases_do_not_repeat_the_ten_queries():
    held_out = json.loads(HELD_OUT.read_text())
    known = {a.act for c in load_cases().values() for a in c.acts}
    needed = {(a.act, s) for c in load_cases().values() for a in c.acts for s in a.core}
    assert len({c["id"] for c in held_out}) == len(held_out) == 14
    one, several = [c for c in held_out if c["id"][0] == "h"], [c for c in held_out if c["id"][0] == "m"]
    assert all(a["core"] and a["act"] not in known - {"Transfer of Property Act, 1882"} for c in one for a in c["acts"])
    for c in several:  # some Acts are shared with the ten queries, the sections needed are not
        assert len(c["acts"]) >= 2 and not needed & {(a["act"], s) for a in c["acts"] for s in a["core"]}


def test_saved_replies_hold_no_secrets():
    text = " ".join(p.read_text() for p in RUNS.rglob("*.json"))
    assert text and "gsk_" not in text and "org_" not in text and "/Users/" not in text
