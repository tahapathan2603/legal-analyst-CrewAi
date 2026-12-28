"""The scorer in evaluation/: its arithmetic, its case files, and a floor under the
retrieval score, so a change that finds fewer of the needed sections fails here."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from evaluation.compare_pickers import RUNS, Item, score
from evaluation.score import _status, load_cases, main, score_run, section_scores
from src.legislation.registry import saved_registry
from src.legislation.resolver import resolve_plan_acts
from src.legislation.schedules import Entry, SplitSchedule
from src.legislation.store import ActSchedules, ActSections, StoredSchedule, StoredSection
from src.schemas.research_plan import ResearchPlan
from src.schemas.retrieval import PickerRecord
from src.tasks.section_picker import ActContents, SectionPicks

FIXTURES = Path(__file__).parent / "fixtures"
RERA, ICA = "The Real Estate (Regulation and Development) Act, 2016", "The Indian Contract Act, 1872"
CASES = load_cases()


def state(**changes) -> dict:
    text = "The promoter shall return the amount received by him."
    result = {"retrieval_status": "retrieved", "act_name": RERA, "section_number": "18", "source_url": "u", "text": text}
    finding = {"act_name": RERA, "section": "18", "supporting_excerpt": "shall return the amount", "further_passages": []}
    return {
        "status": "completed", "plan": {"research_questions": [{}, {}]},
        "retrieval": {"outcomes": [{"result": result}, {"result": {**result, "section_number": "3", "text": "x"}},
                                   {"result": {"retrieval_status": "act_not_found", "act_name": ICA}}, {"result": None}]},
        "findings_diagnostics": [{"evidence": [{"act_name": RERA, "section": "18", "shown_chars": 0}]}],
        "findings": {"question_results": [{"findings": [finding]}, {"findings": []}]},
    } | changes


def test_a_run_is_scored_by_stage():
    s = score_run("r", state(), {"groq_requests": [{"total_tokens": 5}, {"status": 429}], "total_seconds": 2}, CASES["q02"])
    assert (s.core_retrieved, s.core_shown) == ([f"{RERA[4:]} s.18"], [])  # retrieved, but none of its text was shown
    assert (s.useful, s.retrieved) == (1, 2)
    assert (s.quotes_exact, s.quotes, s.questions_answered, s.questions) == (1, 1, 1, 2)
    assert (s.calls, s.tokens, s.seconds) == (2, 5, 2)
    assert s.acts_found == s.acts_expected == [RERA[4:]]


def test_an_act_that_was_not_matched_is_not_found():
    assert ICA[4:] not in score_run("r", state(), {}, CASES["q01"]).acts_found


def test_a_changed_quote_is_not_exact():
    changed = state()
    changed["findings"]["question_results"][0]["findings"][0]["supporting_excerpt"] = "may return the amount"
    s = score_run("r", changed, {}, CASES["q02"])
    assert (s.quotes_exact, s.quotes) == (0, 1)


def test_the_same_number_in_another_act_does_not_count():
    assert section_scores(CASES["q02"], [(ICA, "18"), (RERA, "31(1)")]) == ([f"{RERA[4:]} s.31"], 1, 2)


@pytest.mark.parametrize("status, plan, expected", [
    ("needs_clarification", {}, "clarify"), ("completed", {"research_questions": []}, "proceed"), ("failed", None, None)])
def test_the_fact_decision_is_read_from_the_run(status, plan, expected):
    assert score_run("r", state(status=status, plan=plan), {}, CASES["q09"]).fact_actual == expected


def test_provider_failures_are_kept_apart_from_research_failures():
    assert _status({"status": "failed", "failure": {"kind": "quota_exhausted"}}, {}) == "failed: provider"
    assert _status({"status": "failed", "failure": {"kind": "findings_rejected"}}, {}) == "failed: findings_rejected"
    assert _status({"status": "failed"}, {"groq_requests": [{"status": 429}]}) == "failed: provider"


def test_there_is_a_case_for_each_query_and_its_sections_do_not_overlap():
    assert len(CASES) == 10
    for case in CASES.values():
        assert (case.fact_decision == "clarify") == (not case.acts)
        assert case.review_status == "provisional" or case.reviewed_by
        for act in case.acts:
            assert not set(act.core) & set(act.acceptable)


def test_the_report_says_it_is_provisional(tmp_path):
    folder = tmp_path / "q02" / "attempt1"
    folder.mkdir(parents=True)
    (folder / "state.json").write_text(json.dumps(state()))  # no run.json: the run hung
    text = main([str(tmp_path), "--save", str(tmp_path / "out.md")])
    assert "**Provisional.**" in text and "| q02/attempt1 | completed | right |" in text
    assert (tmp_path / "out.md").read_text() == text


def test_the_picker_finds_no_fewer_needed_sections_than_it_did():
    """The model's saved choices of Phase 10.3, through today's limit and order. 20 of 24;
    the search it replaced found 14. contents_lists.json has the section numbers offered then."""
    lists = json.loads((FIXTURES / "contents_lists.json").read_text())
    found = {}
    for case_id, acts in lists.items():
        plan = ResearchPlan.model_validate(json.loads((FIXTURES / "phase8" / f"{case_id}.json").read_text())["plan"])
        item = Item(CASES[case_id], resolve_plan_acts(plan, saved_registry())[0], [contents(a) for a in acts], PickerRecord())
        saved = json.loads((RUNS / "run3" / f"{case_id}.json").read_text())
        found[case_id] = len(score(item, SectionPicks.model_validate(saved["picks"]))[0])
    assert sum(len(a.core) for c in CASES.values() for a in c.acts) == 24
    assert sum(found.values()) >= 20, found


def contents(act: dict) -> ActContents:
    """An Act as it was offered, without its text."""
    now, link = datetime.now(UTC), "https://item"
    sections = [StoredSection(number=n, title="t", text="x", footnotes=[], marked_repealed=False, source_url=link)
                for n in act["sections"].split()]
    lists = list(enumerate(act["schedules"], start=1))
    return ActContents(
        act["key"], act["name"], act["title"], act["act_id"], act["plan_act"],
        ActSections(act_id=act["act_id"], retrieved_at=now, sections=sections), sections,
        schedules=ActSchedules(act_id=act["act_id"], retrieved_at=now, schedules=[
            StoredSchedule(title=s["title"], text="x", source_url=link, pdf_url=None) for _, s in lists]),
        entries=[(f"{act['key']}-S{k}-{n}", k, n, "x") for k, s in lists for n in s["offered"]],
        split={k: SplitSchedule("", "", "item", [Entry(n, "x") for n in range(1, s["entries"] + 1)]) for k, s in lists if s["entries"]})
