"""Phase 9: checking suggested sections, following repealed Acts, noting Schedules. Offline.

IndiaCodeIndex is tested against a mock transport; the wordings of the repeal sections
are shortened from India Code's own text. The saved-plan test replays the ten Phase 8
plans with discoveries recorded from India Code (tests/fixtures/phase8_discoveries.json).
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from src.flows.legal_research_flow import LegalResearchFlow
from src.schemas.discovery import ActReplacement, DiscoveryResult, PlanDiscovery, ProvisionCandidate, ScheduleNotice
from src.schemas.research_plan import ProvisionLead, ResearchPlan
from src.tasks.provision_discovery import discover_for_plan
from src.tasks.retrieval_queue import build_retrieval_queue, retrieval_limitations, retrieve_for_plan
from src.tasks.section_check import title_support
from src.tools.india_code_index import IndexUnavailable, IndiaCodeIndex, names_as_repealed
from tests.test_flow_discovery import ICA, RERA, RERA_ID, RERA_IC, S18_URL, lead, offline_discover, rera_plan, with_leads  # noqa: F401
from tests.test_legal_research_flow import FlowLLM
from tests.test_retrieval_queue import tool

FIXTURES = Path(__file__).parent / "fixtures"
IDA, IRC = "Industrial Disputes Act, 1947", "The Industrial Relations Code, 2020"
IRC_ID = "AC_CEN_6_0_00038_2020-35_1609825400"  # newer Acts have a hyphen in their id
IRC_S104 = ("(1) The following enactments are hereby repealed, namely:\n(a) the Trade Unions Act, 1926 (16 of 1926);\n"
            "(b) the Industrial Employment (Standing Orders) Act, 1946 (20 of 1946); and\n"
            "(c) the Industrial Disputes Act, 1947 (14 of 1947).\n(2) Notwithstanding such repeal, anything done stands.")
URL = "https://indiacode.gov.in/server/api/core/items/00000000-0000-0000-0000-00000000000"


def item(n: int, **meta) -> dict:
    names = {"act": "act_name", "act_id": "act_id", "number": "section_number", "text": "section_page_note"}
    metadata = {f"dc.identifier.{names[k]}": [{"value": v}] for k, v in meta.items() if k in names}
    metadata["dc.title"] = [{"value": meta["title"]}]
    return {"_embedded": {"indexableObject": {"uuid": URL.rsplit("/", 1)[1] + str(n), "metadata": metadata}}}


def index_answering(*items, status=200, log=None) -> IndiaCodeIndex:
    def handler(request):
        if log is not None:
            log.append(request.url.params["query"])
        body = {"_embedded": {"searchResult": {"page": {"totalElements": len(items)}, "_embedded": {"objects": list(items)}}}}
        return httpx.Response(status, json=body)
    return IndiaCodeIndex(httpx.Client(transport=httpx.MockTransport(handler)))


class FakeIndex(IndiaCodeIndex):
    """Fixed answers; `fail` makes every question fail as when India Code is down."""

    def __init__(self, titles=None, replacements=(), schedules=(), fail=False):
        super().__init__()
        self._titles, self._replacements, self._schedules, self.fail = titles or {}, list(replacements), list(schedules), fail
        self.asked = []

    def _answer(self, what, value):
        self.asked.append(what)
        if self.fail:
            raise IndexUnavailable("India Code did not answer (ConnectError).")
        return value

    def section_titles(self, act_id, sections):
        return self._answer("titles", {s: self._titles[s] for s in sections if s in self._titles})

    def replacements(self, act_name):
        return self._answer("replacements", self._replacements)

    def schedules(self, act_ids):
        return self._answer("schedules", self._schedules)


def replacement(new=IRC, act_id=IRC_ID, n=1, section="104") -> ActReplacement:
    return ActReplacement(old_act=IDA, new_act=new, new_act_id=act_id, repeal_section=section, source_url=f"{URL}{n}")


def suggest(act, section, reason, confidence="high"):
    return lead(act, section, origin="analyst_suggestion", reason=reason) | {"confidence": confidence}


# --- Is this Act listed as repealed? -------------------------------------------------


@pytest.mark.parametrize("text, act", [
    (IRC_S104, IDA),
    ("(1) The Consumer Protection Act, 1986 (68 of 1986) is hereby repealed.", "Consumer Protection Act, 1986"),
    ("(1) The Indian Penal Code (45 of 1860) is hereby repealed.\n(2) Notwithstanding", "Indian Penal Code, 1860"),
])
def test_an_act_listed_as_repealed_is_recognised(text, act):
    assert names_as_repealed(text, act)


@pytest.mark.parametrize("text, act", [
    # Competition Act s. 66 and ANRF Act s. 27: named after the operative words, not repealed
    ("(1) The Monopolies Act, 1969 is hereby repealed.\nProvided that notwithstanding anything contained in the "
     "Industrial Disputes Act, 1947 (14 of 1947)", IDA),
    ("(1) The Old Act, 1950 is repealed.\n(2) Cases under the Industrial Disputes Act, 1947 continue.", IDA),
    # Benami Act s. 56: one section of an Act is repealed, not the Act
    ("(1) Section 66 of the Code of Civil Procedure, 1908 (5 of 1908) and section 281A of the Income-tax Act, 1961 "
     "(43 of 1961), are hereby repealed.", "Income-tax Act, 1961"),
    ("(1) The Consumer Protection Act, 1986 (68 of 1986) is hereby repealed.", "Consumer Protection Act, 2019"),
    ("(1) This Act extends the Industrial Disputes Act, 1947.", IDA),
])
def test_an_act_only_mentioned_is_not_taken_as_repealed(text, act):
    assert not names_as_repealed(text, act)


# --- The three questions to India Code -----------------------------------------------


def test_replacements_come_from_the_repeal_sections():
    log = []
    found = index_answering(
        item(1, act=IRC, act_id=IRC_ID, number="104", title="Repeal and savings.", text=IRC_S104),
        item(2, act="The Competition Act, 2002", act_id="AC_X", number="66", title="Repeal and saving.",
             text="(1) The Monopolies Act is repealed. Provided that notwithstanding the Industrial Disputes Act, 1947"),
        log=log).replacements(IDA)
    assert [(r.old_act, r.new_act, r.new_act_id, r.repeal_section) for r in found] == [(IDA, IRC, IRC_ID, "104")]
    assert len(log) == 1 and "CENTRAL" in log[0] and "industrial disputes act" in log[0].lower()


def test_section_titles_are_one_request_and_only_for_this_act():
    log = []
    titles = index_answering(
        item(1, act=RERA_IC, act_id=RERA_ID, number="18", title="Return of amount and compensation."),
        item(2, act="Other", act_id="AC_OTHER", number="19", title="Not this Act."), log=log,
    ).section_titles(RERA_ID, ["18", "19", "18", "1) OR *"])
    assert titles == {"18": "Return of amount and compensation."}
    assert len(log) == 1 and "(18 OR 19)" in log[0] and "*" not in log[0]


def test_hyphenated_act_ids_are_accepted():
    """The 2020 Codes and the 2023 criminal Acts have a hyphen in their id."""
    index = index_answering(item(1, act=IRC, act_id=IRC_ID, number="58", title="Notice of change."))
    assert index.section_titles(IRC_ID, ["58"]) == {"58": "Notice of change."}


def test_an_unsafe_act_id_is_never_sent():
    log = []
    assert index_answering(log=log).section_titles("AC_1 OR *:*", ["18"]) == {}
    assert index_answering(log=log).schedules(["x) OR (*"]) == [] and log == []


def test_schedules_are_named_with_their_link():
    found = index_answering(item(3, act="The Limitation Act, 1963.", act_id="AC_LIM", title="THE SCHEDULE")).schedules(["AC_LIM"])
    assert [(s.act_name, s.title, s.source_url) for s in found] == [("The Limitation Act, 1963", "THE SCHEDULE", f"{URL}3")]


def test_no_answer_is_not_the_answer_no():
    with pytest.raises(IndexUnavailable):
        index_answering(status=503).replacements(IDA)


# --- Does the official title support the analyst's reason? -----------------------------


@pytest.mark.parametrize("act, section, reason, title, expected", [
    ("Specific Relief Act, 1963", "10", "Specific performance of a contract to sell land.",
     "Cases in which specific performance of contract enforceable.", "verified"),
    (ICA, "73", "Compensation for loss caused by breach of contract.",
     "Compensation for loss or damage caused by breach of contract.", "verified"),
    # 1986 Act numbers, checked against the 2019 Act
    ("Consumer Protection Act, 2019", "14", "Findings of the District Forum and remedies.", "Procedure of Central Authority.", "mismatch"),
    # two words in six are not enough
    (RERA, "15", "Obligations of the promoter on delay.",
     "Obligations of promoter in case of transfer of a real estate project to a third party.", "weak"),
    (RERA, "999", "Refund.", None, "no_such_section"),
])
def test_title_support(act, section, reason, title, expected):
    assert title_support(ProvisionLead.model_validate(suggest(act, section, reason)), title) == expected


def test_checked_titles_decide_the_order_of_suggestions(rera_plan):  # noqa: F811
    plan = with_leads(rera_plan, [
        lead(),
        suggest(ICA, "56", "Frustration when performance becomes impossible."),
        suggest(ICA, "74", "Compensation for breach where a penalty is stipulated.", "low"),
        suggest(ICA, "999", "Anything."),
    ])
    index = FakeIndex({"56": "Wagering agreements void.", "74": "Compensation for breach of contract where penalty stipulated for."})
    discovery = discover_for_plan(plan, offline_discover(), index=index)
    assert {t.section: t.outcome for t in discovery.suggested_titles} == {"56": "mismatch", "74": "verified", "999": "no_such_section"}
    queue = build_retrieval_queue(plan, discovery)
    order = [l.section for l in queue.lookups]
    assert order.index("74") < order.index("56") == len(order) - 1  # low confidence but confirmed beats high but contradicted
    assert [(s.section, s.reason) for s in queue.skipped if s.section == "999"] == [("999", "India Code has no such section in this Act")]


def test_a_contradicted_number_waits_behind_an_unchecked_one(rera_plan):  # noqa: F811
    plan = with_leads(rera_plan, [suggest(ICA, "56", "Frustration when performance becomes impossible."),
                                  suggest(RERA, "15", "Obligations on delay.", "low")])
    index = FakeIndex({"56": "Wagering agreements void.",
                       "15": "Obligations of promoter in case of transfer of a real estate project to a third party."})
    queue = build_retrieval_queue(plan, discover_for_plan(plan, offline_discover(), index=index))
    suggested = [l.section for l in queue.lookups if l.origin == "analyst_suggestion"]
    assert suggested == ["15", "56"]


def test_a_section_the_user_named_is_looked_up_whatever_its_title(rera_plan):  # noqa: F811
    index = FakeIndex({"74": "Something else entirely."})
    discovery = discover_for_plan(rera_plan, offline_discover(), index=index)
    assert discovery.suggested_titles == []
    assert build_retrieval_queue(rera_plan, discovery).lookups[0].section == "74"


def test_an_unavailable_index_is_recorded_and_changes_nothing_else(rera_plan):  # noqa: F811
    plan = with_leads(rera_plan, [lead(), suggest(RERA, "18", "Refund.")])
    without = discover_for_plan(plan, offline_discover())
    down = discover_for_plan(plan, offline_discover(), index=FakeIndex(fail=True))
    assert down.index_errors and without.index_errors == []
    assert [l.section for l in build_retrieval_queue(plan, down).lookups] == [l.section for l in build_retrieval_queue(plan, without).lookups]
    assert any("could not be checked" in n for n in retrieval_limitations(down, retrieve_for_plan(plan, tool(), down)))


# --- Repealed Acts --------------------------------------------------------------------


def candidate(n, section, title, terms, rank=1) -> ProvisionCandidate:
    return ProvisionCandidate(act_name=IRC, act_id=IRC_ID, section_number=section, section_title=title, rank=rank,
                              matched_terms=terms, title_match=True, snippet=title, source_url=f"{URL}{n}")


@pytest.fixture
def discover_irc():
    """India Code without the 1947 Act: only the 2020 Code can be searched."""
    asked = []

    def discover(request):
        asked.append((request.act_name, request.terms))
        found = "Relations" in request.act_name
        return DiscoveryResult(
            requested_act=request.act_name, request=request, query_sent="q" if found else None,
            discovery_status="candidates_found" if found else "act_not_found", act_name=IRC if found else None,
            act_id=IRC_ID if found else None, message="test", discovered_at=datetime.now(UTC),
            candidates=[candidate(5, "70", "Conditions precedent to retrenchment of workers.", request.terms[:3])] if found else [])
    discover.asked = asked
    return discover


@pytest.fixture
def dismissal_plan(rera_plan):  # noqa: F811
    reason = "Notice and compensation on retrenchment."
    return with_leads(rera_plan, [suggest(IDA, "25F", reason), lead(IDA, reason=reason, origin="analyst_suggestion")])


def test_one_replacement_is_searched_and_labelled(dismissal_plan, discover_irc):
    discovery = discover_for_plan(dismissal_plan, discover_irc, index=FakeIndex(replacements=[replacement()]))
    assert [act for act, _ in discover_irc.asked] == [IDA, IRC]
    assert discover_irc.asked[0][1] == discover_irc.asked[1][1]  # the same words, not new ones
    assert [(p.replaces, p.candidate.section_number) for p in discovery.provisions] == [(IDA, "70")]
    queue = build_retrieval_queue(dismissal_plan, discovery)
    assert [(l.act_name, l.section) for l in queue.lookups] == [(IRC, "70")]
    assert [(s.section, "does not list this Act" in s.reason) for s in queue.skipped] == [("25F", True)]
    note = " ".join(retrieval_limitations(discovery, retrieve_for_plan(dismissal_plan, tool(), discovery)))
    assert "s. 104" in note and "may still govern events before the change" in note


def test_several_replacements_are_reported_and_none_is_chosen(dismissal_plan, discover_irc):
    both = [replacement(), replacement("The Other Code, 2021", "AC_OTHER", 2, "9")]
    discovery = discover_for_plan(dismissal_plan, discover_irc, index=FakeIndex(replacements=both))
    assert [act for act, _ in discover_irc.asked] == [IDA] and discovery.provisions == []
    note = " ".join(retrieval_limitations(discovery, retrieve_for_plan(dismissal_plan, tool(), discovery)))
    assert "No choice was made" in note and "The Other Code, 2021" in note and IRC in note


def test_no_replacement_leaves_the_act_not_found(dismissal_plan, discover_irc):
    discovery = discover_for_plan(dismissal_plan, discover_irc, index=FakeIndex())
    assert (discovery.replacements, discovery.provisions, discovery.index_errors) == ([], [], [])


def test_a_replacement_already_in_the_plan_is_searched_once(rera_plan, discover_irc):  # noqa: F811
    reason = "Notice and compensation on retrenchment."
    plan = with_leads(rera_plan, [lead(IDA, reason=reason, origin="analyst_suggestion"), lead(IRC, reason=reason, origin="analyst_suggestion")])
    discovery = discover_for_plan(plan, discover_irc, index=FakeIndex(replacements=[replacement()]))
    assert [act for act, _ in discover_irc.asked] == [IDA, IRC]
    assert [p.replaces for p in discovery.provisions] == [None]


def test_a_failed_replacement_check_is_reported(dismissal_plan, discover_irc):
    discovery = discover_for_plan(dismissal_plan, discover_irc, index=FakeIndex(fail=True))
    assert any(f"Whether {IDA} was replaced could not be checked" in e for e in discovery.index_errors)


# --- Schedules, and the Flow --------------------------------------------------------------


def test_the_flow_checks_titles_and_reports_schedules(rera_plan, monkeypatch):  # noqa: F811
    from tests.test_flow_discovery import happy_replies

    notice = ScheduleNotice(act_name="The Limitation Act, 1963", act_id="AC_LIM", title="THE SCHEDULE", source_url=S18_URL)
    index = FakeIndex(schedules=[notice])
    flow = LegalResearchFlow(llm=FlowLLM(happy_replies(rera_plan)), statute_tool=tool(), discover=offline_discover(),
                             index=index, suppress_flow_events=True)
    result = flow.kickoff(inputs={"query": rera_plan.original_query})
    assert flow.state.status == "completed" and index.asked == ["schedules"]
    assert any("has a Schedule" in l and "could not be read" in l and S18_URL in l for l in result.limitations)


def test_a_flow_with_its_own_india_code_never_goes_live():
    assert LegalResearchFlow(discover=offline_discover(), suppress_flow_events=True)._index() is None
    assert LegalResearchFlow(statute_tool=tool(), suppress_flow_events=True)._index() is None
    assert isinstance(LegalResearchFlow(suppress_flow_events=True)._index(), IndiaCodeIndex)


# --- The ten Phase 8 plans ------------------------------------------------------------------


def saved_queue(n: int):
    plan = ResearchPlan.model_validate(json.loads((FIXTURES / "phase8" / f"q{n:02}.json").read_text())["plan"])
    discovery = PlanDiscovery.model_validate(json.loads((FIXTURES / "phase8_discoveries.json").read_text())[str(n)])
    return build_retrieval_queue(plan, discovery)


def in_order(queue) -> list[str]:
    return [f"{l.act_name.removeprefix('The ').split(' Act')[0].split(',')[0]} {l.section}" for l in queue.lookups]


def short(queue) -> set[str]:
    return set(in_order(queue))


def test_saved_plans_ask_for_better_sections_than_before():
    """What Phase 9 changed. Not a claim that these are the right sections in law."""
    assert {"Specific Relief 10", "Transfer of Property 54", "Registration 17"} <= short(saved_queue(6))
    assert "Transfer of Property 69" not in short(saved_queue(6))  # a mortgagee's power of sale
    assert "Transfer of Property 58" not in short(saved_queue(2))  # mortgages again
    for n in (4, 9, 10):  # no lookup spent on an Act India Code does not list
        assert not [l for l in saved_queue(n).lookups if l.act_name.startswith(("Industrial Disputes", "Payment of Gratuity", "Indian Penal"))]
    assert all(len(saved_queue(n).lookups) == 5 for n in range(1, 11))


def test_a_second_strong_section_goes_before_another_acts_weak_one():
    """q02: RERA s. 19 (allottees' rights) used to lose its lookup to a Consumer
    Protection Act section that only matched a few words."""
    queue = in_order(saved_queue(2))
    assert "Real Estate (Regulation and Development) 19" in queue
    assert not any(l.startswith("Consumer Protection") for l in queue)


def test_known_limit_consumer_complaint_sections_are_still_missed():
    """q08 asks how to file a consumer complaint. Sections 34, 35 and 41 of the 2019 Act
    are not among the results. When this fails, retrieval got better: update it."""
    assert not {"Consumer Protection 34", "Consumer Protection 35", "Consumer Protection 41"} & short(saved_queue(8))
