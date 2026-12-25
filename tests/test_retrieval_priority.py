"""Retrieval queue priority, offline: the combined suggested-and-discovered boost
needs the analyst's reason to agree with India Code's title or snippet; Acts the
user never mentioned rank after the user's Acts; mismatched candidates stay
eligible at lower priority; user-explicit sections, the five-lookup limit,
deduplication and fair allocation are unchanged.

The Phase 8 Stage 3 pattern is replayed from the saved run
(tests/fixtures/phase8_stage3_state.json); made-up Acts cover the rest.
"""

import copy
import json
from pathlib import Path

import pytest

from src.guardrails.research_plan import act_key, user_named_acts
from src.schemas.discovery import DiscoveredProvision, PlanDiscovery, ProvisionCandidate
from src.schemas.research_plan import ProvisionLead, ResearchPlan
from src.tasks.provision_discovery import _leads_by_act
from src.tasks.retrieval_queue import (
    AGREED,
    DISCOVERED,
    MISMATCHED,
    SUGGESTED_ONLY,
    MAX_RETRIEVALS,
    build_retrieval_queue,
    candidate_priority,
)
from src.tasks.section_check import suggestion_consistency

FIXTURES = Path(__file__).parent / "fixtures"
STAGE3 = json.loads((FIXTURES / "phase8_stage3_state.json").read_text())
URL = "https://indiacode.gov.in/server/api/core/items/0b000f69-17c4-465e-a7e0-cad878af1f02"

HOUSING = "Made-up Housing Act, 2001"
TRIBUNALS = "Made-up Tribunals Act, 2003"


def lead(act, section=None, origin="analyst_suggestion", confidence="high", reason="Relevant to the dispute."):
    return {"act": act, "section": section, "origin": origin, "verification_status": "unverified",
            "confidence": confidence, "reason": reason}


def plan_with(plan_data, query, leads):
    data = copy.deepcopy(plan_data)
    data["original_query"], data["provision_leads"] = query, leads
    return ResearchPlan.model_validate(data)


def found(act, number, rank, title="Rights of buyers.", snippet="the buyer may claim a refund with interest"):
    return DiscoveredProvision(lead_act=act, candidate=ProvisionCandidate(
        act_name=act, act_id=f"ID_{act_key(act)}", section_number=number, section_title=title, rank=rank,
        matched_terms=[], title_match=False, snippet=snippet, source_url=URL))


def queue(plan, provisions, max_lookups=MAX_RETRIEVALS):
    discovery = PlanDiscovery(leads=[], provisions=provisions, explicit_lookups=0, lookup_budget=max_lookups)
    return build_retrieval_queue(plan, discovery, max_lookups)


def sections(q):
    return [(l.act_name, l.section) for l in q.lookups]


# --- The Stage 3 failure pattern -----------------------------------------------------------

@pytest.fixture
def stage3():
    return ResearchPlan.model_validate(STAGE3["plan"]), PlanDiscovery.model_validate(STAGE3["discovery"])


def test_stage_3_rera_s20_no_longer_jumps_ahead_of_s19(stage3):
    """Live: s.20 (suggested as 'penalties and interest for default', really
    'Establishment and incorporation of the Authority') was looked up second and
    s.19 (the allottee's refund right) last. Now s.19 leads and s.20 waits."""
    plan, discovery = stage3
    previous = [o["lookup"]["section"] for o in STAGE3["retrieval"]["outcomes"]]
    assert previous.index("20") == 1 and previous.index("19") == 4
    q = build_retrieval_queue(plan, discovery)
    order = [l.section for l in q.lookups]
    assert order[0] == "19" and "20" not in order
    assert order.index("73") < order.index("74")  # the analyst's ICA sections, consistent with their titles, stay
    skipped = {(k.act_name, k.section): k.reason for k in q.skipped}
    assert skipped[("The Real Estate (Regulation and Development) Act, 2016.", "20")] == "over the 5-lookup limit"
    s19 = q.lookups[0]
    assert s19.user_named_act and s19.suggestion_check is None and s19.priority == "Act named by the user; discovered"
    s73 = next(l for l in q.lookups if l.section == "73")
    assert (s73.user_named_act, s73.suggestion_check) == (False, "consistent")  # "contract" is not naming the Act


def test_stage_3_consistency_checks(stage3):
    plan, discovery = stage3
    leads = {l.section: l for l in plan.provision_leads if l.section}
    candidates = {d.candidate.section_number: d.candidate for d in discovery.provisions}
    assert suggestion_consistency(leads["20"], candidates["20"]) == "mismatch"
    assert suggestion_consistency(leads["73"], candidates["73"]) == "consistent"
    assert suggestion_consistency(leads["74"], candidates["74"]) == "consistent"
    assert user_named_acts(plan) == {"real estate regulation and development act 2016"}  # RERA by acronym; not the ICA


def test_consistency_is_unknown_without_a_title_or_a_usable_reason():
    candidate = found(HOUSING, "9", 1, title=None).candidate.model_copy(update={"section_title": None, "title_match": False})
    assert suggestion_consistency(ProvisionLead(**lead(HOUSING, "9", reason="Refund of the deposit.")), candidate) == "unknown"
    assert suggestion_consistency(ProvisionLead(**lead(HOUSING, "9", reason="The Act.")), found(HOUSING, "9", 1).candidate) == "unknown"


def test_half_the_reason_words_in_the_snippet_count_as_consistent():
    candidate = found(HOUSING, "9", 1, title="Miscellaneous.", snippet="the buyer may claim a refund of the deposit paid").candidate
    assert suggestion_consistency(ProvisionLead(**lead(HOUSING, "9", reason="Refund of deposit")), candidate) == "consistent"
    assert suggestion_consistency(ProvisionLead(**lead(HOUSING, "9", reason="Penalties on builders for delay")), candidate) == "mismatch"


# --- Priority rules with made-up Acts -----------------------------------------------------------

@pytest.fixture
def housing_query():
    return "My builder under the Made-up Housing Act, 2001 has not refunded my deposit."


def test_a_consistent_suggestion_keeps_the_combined_boost_and_a_mismatch_loses_it(plan_data, housing_query):
    plan = plan_with(plan_data, housing_query, [
        lead(HOUSING), lead(HOUSING, "9", reason="Refund of the deposit to the buyer."),
        lead(HOUSING, "4", reason="Penalties on the builder for delay.")])
    provisions = [found(HOUSING, "4", 1, title="Constitution of the Board."),  # India Code's top hit, mismatched
                  found(HOUSING, "7", 2, title="Duties of builders."),
                  found(HOUSING, "9", 3, title="Refund of deposit.")]
    q = queue(plan, provisions)
    assert [l.section for l in q.lookups] == ["9", "7", "4"]
    by_section = {l.section: l for l in q.lookups}
    assert by_section["9"].suggestion_check == "consistent" and "consistent" in by_section["9"].priority
    assert by_section["4"].suggestion_check == "mismatch" and "no combined boost" in by_section["4"].priority
    assert by_section["7"].suggestion_check is None


def test_a_mismatched_candidate_stays_eligible_after_plain_discovered_ones(plan_data, housing_query):
    plan = plan_with(plan_data, housing_query, [lead(HOUSING), lead(HOUSING, "4", reason="Penalties for delay."),
                                                lead(TRIBUNALS)])
    provisions = [found(HOUSING, "4", 1, title="Constitution of the Board."), found(HOUSING, "7", 2),
                  found(TRIBUNALS, "12", 1, title="Appeals."), found(TRIBUNALS, "13", 2, title="Costs.")]
    q = queue(plan, provisions, max_lookups=4)
    assert sections(q) == [(HOUSING, "7"), (TRIBUNALS, "12"), (TRIBUNALS, "13"), (HOUSING, "4")]
    assert sections(queue(plan, provisions, max_lookups=3)) == [(HOUSING, "7"), (TRIBUNALS, "12"), (TRIBUNALS, "13")]
    # s.4 is recorded twice: as India Code's candidate and as the analyst's suggestion of the same section
    assert [(k.section, k.origin, k.reason) for k in queue(plan, provisions, max_lookups=3).skipped] == [
        ("4", "india_code_discovery", "over the 3-lookup limit"), ("4", "analyst_suggestion", "over the 3-lookup limit")]


def test_acts_the_analyst_added_rank_after_the_users_acts(plan_data, housing_query):
    plan = plan_with(plan_data, housing_query, [lead(TRIBUNALS, origin="mentioned_by_user"), lead(HOUSING)])  # label is wrong
    provisions = [found(TRIBUNALS, "12", 1), found(TRIBUNALS, "13", 2), found(HOUSING, "7", 1), found(HOUSING, "9", 2)]
    q = queue(plan, provisions, max_lookups=3)
    assert sections(q) == [(HOUSING, "7"), (TRIBUNALS, "12"), (HOUSING, "9")]  # one each first, then the user's Act
    assert [l.user_named_act for l in q.lookups] == [True, False, True]
    assert q.lookups[1].priority.startswith("Act added by the analyst")


def test_fair_allocation_still_gives_every_act_one_lookup(plan_data, housing_query):
    plan = plan_with(plan_data, housing_query, [lead(HOUSING), lead(TRIBUNALS)])
    provisions = [found(HOUSING, "7", 1), found(HOUSING, "9", 2), found(HOUSING, "11", 3), found(TRIBUNALS, "12", 1)]
    assert sections(queue(plan, provisions, max_lookups=2)) == [(HOUSING, "7"), (TRIBUNALS, "12")]


def test_user_explicit_sections_still_come_first(plan_data):
    query = "Does section 7 of the Made-up Housing Act, 2001 give me a refund?"
    plan = plan_with(plan_data, query, [lead(HOUSING, "7", origin="mentioned_by_user"), lead(TRIBUNALS, "12")])
    provisions = [found(TRIBUNALS, "12", 1, title="Appeals.", snippet="appeals lie to the tribunal"),
                  found(HOUSING, "9", 1)]
    q = queue(plan, provisions)
    assert [(l.section, l.origin) for l in q.lookups] == [
        ("7", "user_explicit"), ("9", "india_code_discovery"), ("12", "india_code_discovery")]


def test_only_suggested_sections_fill_what_is_left_users_act_first_then_confidence(plan_data, housing_query):
    plan = plan_with(plan_data, housing_query, [
        lead(HOUSING), lead(HOUSING, "30", confidence="low"), lead(HOUSING, "31", confidence="high"),
        lead(TRIBUNALS, "40", confidence="high")])
    q = queue(plan, [found(HOUSING, "7", 1), found(TRIBUNALS, "12", 1)])
    # even a low-confidence suggestion in the user's Act comes before one in an Act the analyst added
    assert sections(q) == [(HOUSING, "7"), (TRIBUNALS, "12"), (HOUSING, "31"), (HOUSING, "30"), (TRIBUNALS, "40")]
    assert q.lookups[2].priority == "Act named by the user; only suggested by the analyst"


def test_deduplication_is_preserved(plan_data, housing_query):
    plan = plan_with(plan_data, housing_query, [lead(HOUSING), lead(HOUSING, "7", reason="Rights of buyers.")])
    q = queue(plan, [found(HOUSING, "7", 1), found("The Made-up Housing Act, 2001.", "7", 2)])
    assert sections(q) == [(HOUSING, "7")]
    assert [k.reason for k in q.skipped] == ["duplicate of lookup 1", "duplicate of lookup 1"]


def test_priority_key_order():
    keys = [candidate_priority(AGREED, True), candidate_priority(DISCOVERED, True), candidate_priority(AGREED, False),
            candidate_priority(DISCOVERED, False), candidate_priority(MISMATCHED, True), candidate_priority(MISMATCHED, False),
            candidate_priority(SUGGESTED_ONLY, True, "high"), candidate_priority(SUGGESTED_ONLY, True, "low"),
            candidate_priority(SUGGESTED_ONLY, False, "high")]
    assert keys == sorted(keys)


def test_discovery_searches_the_users_act_first(plan_data, housing_query):
    plan = plan_with(plan_data, housing_query, [lead(TRIBUNALS, origin="mentioned_by_user"), lead(HOUSING, confidence="low")])
    assert [l.act for l, _ in _leads_by_act(plan)] == [HOUSING, TRIBUNALS]
