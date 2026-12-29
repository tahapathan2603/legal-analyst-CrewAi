"""Phase 10.2: matching Act names, the saved list of Acts, the store, and Schedules. Offline.

limitation_schedule.txt is India Code's own extracted text, saved on 2026-12-26. Its
articles 1 to 114 were compared by eye with the official PDF.
"""

import json
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from src.guardrails.findings_review import passage_index
from src.guardrails.research_findings import find_evidence_problems
from src.legislation.registry import build_registry, saved_registry
from src.legislation.resolver import resolve_act, resolve_plan_acts
from src.legislation.schedules import is_repealed, pick_entries, split_schedule
from src.legislation.store import ActStore, StoredSchedule, StoreUnavailable
from src.schemas.research_plan import ResearchPlan
from src.schemas.retrieval import ActReplacement
from src.schemas.statute import StatuteRetrievalInput
from src.tasks.legal_research import recorded_evidence, render_evidence
from src.tasks.search_words import _words
from src.tasks.source_notes import source_notes
from src.tools.india_code import _LookupFailed, html_to_text, search_all
from tests.acts import Store, make_flow, rera_findings
from tests.helpers import scripted_answer

FIXTURES = Path(__file__).parent / "fixtures"
LIMITATION = (FIXTURES / "india_code" / "limitation_schedule.txt").read_text(encoding="utf-8")
LIM_ID = "AC_CEN_3_20_00005_196336_1517807319297"
UUID = "00000000-0000-0000-0000-00000000000"


def q05(name: str) -> ResearchPlan:
    return ResearchPlan.model_validate(json.loads((FIXTURES / "phase8" / name).read_text())["plan"])


def record(n, collection, title, act_id="AC_1", **more) -> dict:
    fields = {"dc.identifier.collection": collection, "dc.title": title, "dc.identifier.act_id": act_id,
              **{f"dc.identifier.{k}": v for k, v in more.items()}}
    return {"uuid": f"{UUID}{n}", "metadata": {k: [{"value": v}] for k, v in fields.items()}}


def page(items, total=None) -> httpx.Response:
    return httpx.Response(200, json={"_embedded": {"searchResult": {
        "page": {"totalElements": len(items) if total is None else total},
        "_embedded": {"objects": [{"_embedded": {"indexableObject": i}} for i in items]}}}})


def client(answer) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(answer))


# --- Act names ----------------------------------------------------------------------


@pytest.mark.parametrize("name, title", [
    ("Limitation Act, 1963 (India)", "The Limitation Act, 1963"),  # seen live in Q05
    ("the limitation act 1963", "The Limitation Act, 1963"),
    ("Limitation Act, 1963 (36 of 1963) (India)", "The Limitation Act, 1963"),
    ("Limitation Act, 1963, India", "The Limitation Act, 1963"),
    ("Limitation Act of 1963", "The Limitation Act, 1963"),
    ("Limitation Act", "The Limitation Act, 1963"),
    ("Real Estate (Regulation & Development) Act, 2016 (RERA)", "The Real Estate (Regulation and Development) Act, 2016."),
    ("Code of Civil Procedure, 1908", "The Code of Civil Procedure, 1908"),
])
def test_one_act_is_found_however_it_is_written(name, title):
    found = resolve_act(name, saved_registry())
    assert (found.status, found.act.title) == ("matched", title)


@pytest.mark.parametrize("name", [
    "Limitation Act, 1936",  # wrong year
    "Limitaton Act, 1963",  # misspelt
    "Shops and Establishments Act",  # state law
    "India", "", "Act",
])
def test_a_near_miss_is_never_matched(name):
    found = resolve_act(name, saved_registry())
    assert (found.status, found.act) == ("name_not_matched", None)
    assert "in force" not in found.note and "exist" not in found.note


def test_a_near_miss_offers_the_closest_title():
    assert resolve_act("Limitaton Act, 1963", saved_registry()).candidates[0] == "The Limitation Act, 1963"


def test_a_name_shared_by_several_acts_is_ambiguous():
    found = resolve_act("Representation of the People Act", saved_registry())
    assert found.status == "ambiguous" and found.act is None and len(found.candidates) == 2


def test_a_repealed_act_leads_to_the_act_that_says_so():
    new = ActReplacement(old_act="x", new_act="The Industrial Relations Code, 2020", new_act_id="AC_2",
                         repeal_section="104", source_url="u")
    found = resolve_act("Industrial Disputes Act, 1947", saved_registry(), lambda name: [new])
    assert (found.status, found.act, found.replaced_by) == ("replaced", None, [new])


def test_an_amending_act_never_leads_to_the_act_it_amends():
    """India Code files "Finance Act, 2008" under the Unit Trust of India Act's id."""
    found = resolve_act("Finance Act, 2008", saved_registry())
    assert found.status == "name_not_matched" and "only as an amendment" in found.note


def test_an_amending_act_is_not_listed_as_an_act():
    built = build_registry(client(lambda r: page([record(1, "ACT_AMENDMENT", "Finance Act, 2008", act_id="AC_UTI")])))
    assert built.acts == [] and [a.title for a in built.amending] == ["Finance Act, 2008"]


@pytest.mark.parametrize("section, base, sub", [
    ("74", "74", None), ("Section 74", "74", None), ("s. 74", "74", None), ("18(1)", "18", "(1)"), ("25f", "25F", None), ("2(oo)", "2", "(oo)")])
def test_a_section_number_is_read_however_it_is_written(section, base, sub):
    request = StatuteRetrievalInput(act_name="A", section=section)
    assert (request.section_base, request.subsection) == (base, sub)


@pytest.mark.parametrize("act, section", [("   ", "74"), ("A", ""), ("A", "seventy four"), ("A", "74; DROP"), ("x" * 201, "74")])
def test_what_is_not_a_section_number_or_an_act_is_refused(act, section):
    with pytest.raises(ValidationError):
        StatuteRetrievalInput(act_name=act, section=section)


def test_the_plan_gets_the_official_name_only_where_it_differs():
    data = q05("q05.json").model_dump()
    leads = [data["provision_leads"][0] | {"act": a} for a in ("Limitation Act, 1963 (India)", "Indian Contract Act, 1872", "Unknown Act, 2001")]
    plan, resolved = resolve_plan_acts(ResearchPlan.model_validate(data | {"provision_leads": leads}), saved_registry())
    assert [l.act for l in plan.provision_leads] == ["Limitation Act, 1963", "Indian Contract Act, 1872", "Unknown Act, 2001"]
    assert [r.status for r in resolved] == ["matched", "matched", "name_not_matched"]


# --- The list of Acts -----------------------------------------------------------------


def test_the_saved_list_has_one_id_per_act():
    acts = saved_registry().acts
    assert len(acts) > 800 and len({a.act_id for a in acts}) == len(acts)


def test_two_acts_with_one_id_are_refused():
    with pytest.raises(ValueError, match="share an act_id"):
        build_registry(client(lambda r: page([record(1, "ACT", "A Act, 2001"), record(2, "ACT", "B Act, 2002")])))


def test_every_page_is_read_in_a_fixed_order():
    asked = []

    def answer(request):
        asked.append((request.url.params["page"], request.url.params["sort"]))
        n = int(request.url.params["page"])
        return page([record(n, "ACT", f"Act {n}")], total=101) if n == 0 else page(
            [record(f"{i:03}", "ACT", f"Act {i}") for i in range(100)], total=101)

    assert len(search_all(client(answer), "q")) == 101
    assert asked == [("0", "dc.title,ASC"), ("1", "dc.title,ASC")]


def test_an_incomplete_answer_is_an_error():
    with pytest.raises(_LookupFailed, match="says there are 2 records but gave 1"):
        search_all(client(lambda r: page([record(1, "ACT", "A")], total=2)), "q")


@pytest.mark.parametrize("answer", [httpx.Response(200, text="<html>maintenance</html>"), httpx.Response(200, json={"unexpected": True})])
def test_an_answer_in_another_shape_is_an_error(answer):
    with pytest.raises(_LookupFailed, match="unexpected structure"):
        search_all(client(lambda r: answer), "q")


def test_html_becomes_plain_text():
    html = '<span style="x"></span><sup>1</sup>[First &amp; line.<br/><hr/> <i>Explanation</i>.-- Two.]'
    assert html_to_text(html) == "^1[First & line.\nExplanation.-- Two.]"


# --- The store --------------------------------------------------------------------------


def section(n, number, text="<p>Text.</p>", act_id="AC_1"):
    return record(n, "SECTION", f"Title {number}", act_id, section_number=number, section_page_note=text)


def test_a_whole_act_is_fetched_once_and_kept(tmp_path):
    asked = []

    def answer(request):
        asked.append(request)
        return page([section(1, "10"), section(2, "2"), section(3, "2A"), section(4, "5", act_id="AC_OTHER")])

    first = ActStore(client(answer), tmp_path).sections("AC_1")
    again = ActStore(client(answer), tmp_path).sections("AC_1")
    assert [s.number for s in first.sections] == ["2", "2A", "10"] and first == again and len(asked) == 1
    assert first.sections[0].text == "Text." and first.sections[0].source_url.endswith(f"{UUID}2")


def test_an_old_copy_is_used_and_marked_when_india_code_is_down(tmp_path):
    ActStore(client(lambda r: page([section(1, "1")])), tmp_path).sections("AC_1")
    down = client(lambda r: httpx.Response(503))
    copy = ActStore(down, tmp_path, max_age=timedelta(0)).sections("AC_1")
    assert copy.stale and [s.number for s in copy.sections] == ["1"]
    with pytest.raises(StoreUnavailable):
        ActStore(down, tmp_path).sections("AC_2")


def test_a_damaged_copy_is_fetched_again(tmp_path):
    (tmp_path / "AC_1.ActSections.json").write_text('{"half')
    assert ActStore(client(lambda r: page([section(1, "1")])), tmp_path).sections("AC_1").sections


def test_an_incomplete_act_is_not_saved(tmp_path):
    with pytest.raises(StoreUnavailable):
        ActStore(client(lambda r: page([section(1, "1")], total=9)), tmp_path).sections("AC_1")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("act_id", ["../../x", "AC_1 OR *:*", ""])
def test_an_unsafe_id_reaches_neither_the_disk_nor_the_network(act_id, tmp_path):
    with pytest.raises(StoreUnavailable):
        ActStore(client(lambda r: pytest.fail("asked")), tmp_path).sections(act_id)


def test_a_schedules_text_file_is_read(tmp_path):
    def files(name, *uuids):
        return {"name": name, "_embedded": {"bitstreams": {"_embedded": {"bitstreams": [{"uuid": u} for u in uuids]}}}}

    def answer(request):
        if request.url.path.endswith("/content"):
            return httpx.Response(200, text="1. The text.")
        if "/items/" in request.url.path:
            return httpx.Response(200, json={"_embedded": {"bundles": {"_embedded": {"bundles": [
                files("ORIGINAL", "pdf"), files("TEXT", "txt")]}}}})
        return page([record(1, "SCHEDULE", "THE SCHEDULE")])

    [found] = ActStore(client(answer), tmp_path).schedules("AC_1").schedules
    assert found.text == "1. The text." and found.pdf_url.endswith("/pdf/content")


# --- Splitting a Schedule ----------------------------------------------------------------


@pytest.fixture(scope="module")
def articles():
    return split_schedule(LIMITATION)


def test_the_limitation_schedule_splits_into_its_137_articles(articles):
    assert [e.number for e in articles.entries] == list(range(1, 138)) and articles.word == "article"
    text = {e.number: e.text for e in articles.entries}
    assert text[19] == "19. For money payable for money lent. Three years. When the loan is made."
    assert text[70].endswith("Three years. The date of refusal after demand.")  # before a page break and wrapped headings
    assert text[113].endswith("Three years. When the right to sue accrues.")
    assert articles.entries[18].headings == ["FIRST DIVISION—SUITS", "PART II.—SUITS RELATING TO CONTRACTS"]
    assert articles.entries[113].headings == ["SECOND DIVISION—APPEALS"]


def test_page_furniture_and_footnotes_are_not_read_as_law(articles):
    law = " ".join(e.text for e in articles.entries)
    assert "Period of limitation Time" not in law and "Subs. by" not in law and "DIVISION—" not in law
    noted = {e.number: e.footnotes for e in articles.entries if e.footnotes}
    assert {n: f[0][:24] for n, f in noted.items()} == {
        98: "1. Subs. by Act 52 of 19", 127: "1. Subs. by Act 104 of 1", 136: "1. Subs. by Act 53 of 19"}
    assert "^1[Sixty days]" in articles.entries[126].text


def test_no_word_of_the_schedule_is_lost(articles):
    """Everything in the file is in an entry, a heading, a footnote, or is page furniture."""
    kept = " ".join([articles.title, articles.columns, *(e.text.replace("^", "") for e in articles.entries),
                     *(f for e in articles.entries for f in e.footnotes), *{h for e in articles.entries for h in e.headings}])
    left_out = set(LIMITATION.split()) - set(kept.split())
    assert left_out <= {str(n) for n in range(12, 26)}  # page numbers


@pytest.mark.parametrize("change", [
    lambda t: t.replace("50. By the manager", "By the manager"),  # one number missing
    lambda t: t.replace("(w.e.f. 29-12-1964).", "(w.e.f."),  # a footnote that may go on
    lambda t: t.replace("SECOND DIVISION—APPEALS", "SECOND DIVISION—APPEALS\nAND MORE"),
    lambda t: t.replace("1[Sixty days]", "Sixty days"),  # a footnote with nowhere to go
    lambda t: "\n".join(t.split("\n")[:20]),
    lambda t: "",
])
def test_a_schedule_that_does_not_add_up_is_refused(change):
    assert change(LIMITATION) != LIMITATION and split_schedule(change(LIMITATION)) is None


def test_one_missing_number_is_enough_to_refuse():
    assert split_schedule("1. Apples.\n2. Pears.\n3. Plums.\n4. Figs.") is not None
    assert split_schedule("1. Apples.\n2. Pears.\n3. Plums.\n5. Figs.") is None  # else "Figs" would join item 3


def test_a_repealed_schedule_is_nothing_to_report():
    assert is_repealed("SCHEDULE.—[Enactments repealed].—Rep. by the Repealing and Amending Act, 1891 (12 of 1891).")
    assert not is_repealed(LIMITATION) and not is_repealed(None)


QUESTIONS = {  # the articles were written down before any score was seen
    "My tenant has not paid rent for two years. How long do I have to sue?": {52},
    "A newspaper printed false statements about me. Limitation for a libel case?": {75},
    "My brother excluded me from the joint family property and I want my share": {110},
    "The seller refuses to hand over the flat. Time limit for specific performance of the contract": {54},
    "The builder broke our contract. How long to sue for compensation for breach?": {55},
    "My neighbour trespassed on my land and I want compensation": {87},
    "I was wrongly put in jail, compensation for false imprisonment": {73},
    "My employer has not paid my wages": {7},
    "The insurance company rejected my late father's life insurance claim": {44},
    "I guaranteed a friend's loan and had to pay the bank. Can I recover from the friend?": {42},  # missed: "surety"
    "The carrier lost my goods in transport": {10},
    "I sold goods on credit and the buyer never paid": {14, 15},
    "The borrower gave me a cheque for the loan which was cashed": {19, 20},
    "Someone copied my copyright work": {88},
    "How long to execute a decree of the civil court?": {136},
    "I want to appeal to the High Court against a civil court decree": {116},
    "The court passed an ex parte decree against me, how do I set it aside?": {123},
    "Someone has occupied my land for years, suit for possession based on title": {64, 65},
}


def test_entries_are_picked_no_worse_than_before(articles):
    """17 of 18. Shared words cannot connect "guaranteed" with "surety"."""
    right = [q for q, wanted in QUESTIONS.items() if wanted & {e.number for e in pick_entries(articles, _words(q, set()))}]
    assert len(right) >= 17, set(QUESTIONS) - set(right)


def test_words_that_describe_every_entry_pick_nothing(articles):
    assert pick_entries(articles, ["limitation", "period", "suit", "time"]) == []


# --- A Schedule entry as evidence ----------------------------------------------------------


def schedule(text=LIMITATION, title="THE SCHEDULE"):
    return StoredSchedule(title=title, text=text, source_url="https://item", pdf_url="https://pdf")


@pytest.fixture
def loan():
    """Q05's plan, with only its Limitation Act leads (no section numbers)."""
    data = q05("q05.json").model_dump()
    lead = next(l for l in data["provision_leads"] if "Limitation" in l["act"])
    plan, resolved = resolve_plan_acts(ResearchPlan.model_validate(
        data | {"provision_leads": [lead | {"act": "Limitation Act, 1963 (India)", "section": None}]}), saved_registry())
    return plan, resolved


def choose(loan, *schedules, model_answers=True, **store):
    """The run when the model picks article 19, or (model_answers=False) cannot be reached."""
    from src.config.llm_errors import LLMCallBudget
    from src.legislation.store import StoredSection
    from src.tasks.section_picker import choose_sections
    from tests.test_legal_researcher import ScriptedLLM

    bar = StoredSection(number="3", title="Bar of limitation.", text="Every suit instituted after the prescribed period shall be dismissed.",
                        footnotes=[], marked_repealed=False, source_url="https://item/3")
    plan, resolved = loan
    llm = ScriptedLLM([], read=("S1-19",)) if model_answers else ScriptedLLM(["not json"], read=None)
    return choose_sections(plan, resolved, Store({LIM_ID: [bar]}, schedules=schedules, **store), LLMCallBudget(), llm=llm)


@pytest.mark.parametrize("model_answers, how", [(True, "chosen by the model"), (False, "picked by shared words")])
def test_q05_is_shown_the_article_on_money_lent(loan, model_answers, how):
    run = choose(loan, schedule(), model_answers=model_answers)
    prompt = render_evidence(recorded_evidence(loan[0], run.results))
    assert "Limitation Act, 1963, Schedule, article 19" in prompt
    assert "19. For money payable for money lent. Three years. When the loan is made." in prompt
    assert "columns: Description of suit Period of limitation Time from which period begins to run" in prompt
    [found] = [r for r in run.results if r.section_number == "Schedule, article 19"]
    assert (found.source_type, found.act_id, found.web_url) == ("schedule", LIM_ID, "https://pdf")
    assert "Compare it with the official PDF" in found.limitations[0]
    note = " ".join(source_notes(run))
    assert "has 137 articles. Only article" in note and how in note and "Another may fit the facts better: https://pdf" in note


@pytest.mark.usefixtures("nothing_added")
def test_a_finding_from_a_schedule_passes_the_checks_and_a_changed_period_does_not(loan):
    from src.guardrails.findings_review import review_answer
    from src.guardrails.research_findings import attach_provenance
    from src.schemas.research_findings import ResearcherAnswer
    from src.tasks.legal_research import provision_reports

    plan, run = loan[0], choose(loan, schedule())
    evidence = recorded_evidence(plan, run.results)
    [eid] = [i for i, (_, p) in passage_index(evidence).items() if p.text.startswith("19. ")]

    def draft(statement):
        rows = [{"question_id": q.question_id, "status": "unanswered", "findings": [], "gap_type": "section_not_retrieved",
                 "gap": "The passages do not answer this."} for q in plan.research_questions]
        rows[0] |= {"status": "answered", "gap_type": "none", "gap": None,
                    "findings": [{"statement": statement, "evidence_ids": [eid]}]}
        answer = ResearcherAnswer.model_validate({"question_results": rows})
        return review_answer(answer, plan, evidence, provision_reports(evidence, [])).draft

    good = draft("A suit for money lent must be brought within three years from when the loan is made (article 19).")
    assert find_evidence_problems(good, plan, evidence) == []
    [finding] = good.question_results[0].findings
    assert (finding.section, finding.notes) == ("Schedule, article 19", [])
    provisions = attach_provenance(good, plan, evidence=evidence).provisions
    assert {p.origin for p in provisions} == {"section_picker"}
    wrong = draft("A suit for money lent must be brought within 12 years.")
    assert [n.code for n in wrong.question_results[0].findings[0].notes] == ["number_not_in_passage"]


@pytest.mark.parametrize("schedules, store, words", [
    ([schedule("Some words without numbers.")], {}, "The Limitation Act, 1963: not read"),
    ([schedule(None)], {}, "not read"),
    ([schedule("1. Apples.\n2. Pears.\n3. Plums.")], {}, "None shares enough words"),
    ([], {"no_schedules": True}, "could not be checked"),
])
def test_a_schedule_that_gives_nothing_is_reported_with_the_reason(loan, schedules, store, words):
    run = choose(loan, *schedules, **store)
    assert not any(r.source_type == "schedule" for r in run.results)
    assert len([n for n in source_notes(run) if words in n]) == 1


def test_an_act_with_five_unread_schedules_gets_one_note(loan):
    run = choose(loan, *(schedule("x", f"SCHEDULE {n}") for n in range(5)), schedule("Rep. by Act 1 of 1900."))
    [note] = [n for n in source_notes(run) if "SCHEDULE" in n]
    assert "SCHEDULE 0" in note and "SCHEDULE 4" in note


@pytest.mark.usefixtures("nothing_added")
def test_an_old_copy_of_a_schedule_says_so(loan):
    [article] = choose(loan, schedule(), stale=True).results
    assert "copy saved on 01 December 2026" in article.limitations[0]


# --- The Flow ---------------------------------------------------------------------------------


def test_the_flow_resolves_names_and_reports_schedules(rera_plan):
    flow, _ = make_flow([rera_plan, scripted_answer(rera_findings())], store=Store(schedules=[schedule("no numbers")]))
    result = flow.kickoff(inputs={"query": rera_plan.original_query})
    assert flow.state.status == "completed"
    assert {r.status for r in flow.state.resolved_acts} == {"matched"}
    assert any("not read" in l and "https://pdf" in l for l in result.limitations)
