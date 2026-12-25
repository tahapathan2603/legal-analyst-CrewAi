"""Phase 7, step 1: discovery schemas and fixtures. Offline; no discovery engine yet.

The fixtures are real India Code responses (see fixtures/india_code/discovery/README.md).
Candidates here are built by a small test helper that reads fixture metadata, so
the schemas are checked against real data before the engine exists.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.schemas.discovery import (
    MAX_CANDIDATES,
    MAX_TERMS,
    SNIPPET_MAX_CHARS,
    DiscoveryRequest,
    DiscoveryResult,
    ProvisionCandidate,
)
from src.tools.india_code import html_to_text

FIXTURES = Path(__file__).parent / "fixtures" / "india_code"
DISCOVERY = FIXTURES / "discovery"
RERA_ACT_ID = "AC_CEN_17_19_00033_201616_1517807328405"
RERA_TITLE = "The Real Estate (Regulation and Development) Act, 2016."
RERA_QUERY = (
    f"dc.identifier.collection:SECTION AND dc.identifier.act_id:{RERA_ACT_ID} "
    "AND (refund OR return OR interest OR possession OR withdraw OR delay)"
)
NOW = datetime(2026, 12, 25, 6, 0, tzinfo=UTC)


def load(name: str) -> dict:
    return json.loads((DISCOVERY / name).read_text())


def items(response: dict) -> list[dict]:
    return [o["_embedded"]["indexableObject"] for o in response["_embedded"]["searchResult"]["_embedded"]["objects"]]


def meta(item: dict, key: str) -> str | None:
    values = item["metadata"].get(key) or []
    return values[0]["value"] if values else None


def candidate_from(item: dict, rank: int, terms: list[str]) -> ProvisionCandidate:
    """Test helper: what the discovery engine will produce from one search hit."""
    title = meta(item, "dc.title")
    text = html_to_text(meta(item, "dc.identifier.section_page_note") or "")
    lowered_title, lowered_text = (title or "").lower(), text.lower()
    matched = [t for t in terms if t in lowered_title or t in lowered_text]
    return ProvisionCandidate(
        act_name=meta(item, "dc.identifier.act_name"),
        act_id=meta(item, "dc.identifier.act_id"),
        section_number=meta(item, "dc.identifier.section_number"),
        section_title=title,
        rank=rank,
        matched_terms=matched,
        title_match=any(t in lowered_title for t in matched),
        snippet=text[:SNIPPET_MAX_CHARS],
        source_url=f"https://indiacode.gov.in/server/api/core/items/{item['uuid']}",
    )


RERA_TERMS = ["refund", "return", "interest", "possession", "withdraw", "delay"]


@pytest.fixture
def rera_request() -> DiscoveryRequest:
    return DiscoveryRequest(
        act_name="Real Estate (Regulation and Development) Act, 2016",
        terms=RERA_TERMS, question_ids=["Q2", "Q3"], max_candidates=2,
    )


@pytest.fixture
def rera_candidates() -> list[ProvisionCandidate]:
    hits = items(load("sections_rera_refund_or.json"))
    return [candidate_from(hit, rank, RERA_TERMS) for rank, hit in enumerate(hits[:2], start=1)]


def result(request, status="candidates_found", candidates=(), **overrides) -> DiscoveryResult:
    found = status in ("candidates_found", "no_candidates")
    fields = {
        "requested_act": request.act_name if request else "  ",
        "request": request,
        "discovery_status": status,
        "query_sent": RERA_QUERY if found else None,
        "act_name": RERA_TITLE if found else None,
        "act_id": RERA_ACT_ID if found else None,
        "candidates": list(candidates),
        "message": "test",
        "discovered_at": NOW,
    }
    return DiscoveryResult(**(fields | overrides))


# --- The fixtures record real API behaviour (what step 2 will rely on) ---------------

def test_rera_fixture_is_relevance_ordered_with_full_text_and_no_snippets():
    response = load("sections_rera_refund_or.json")
    hits = items(response)
    assert [meta(h, "dc.identifier.section_number") for h in hits] == ["18", "19", "12", "4", "17"]
    assert meta(hits[0], "dc.title") == "Return of amount and compensation."
    assert all(meta(h, "dc.identifier.act_id") == RERA_ACT_ID for h in hits)
    assert "with interest" in html_to_text(meta(hits[0], "dc.identifier.section_page_note"))
    objects = response["_embedded"]["searchResult"]["_embedded"]["objects"]
    assert all(not o.get("hitHighlights") for o in objects)          # no server snippets
    assert response["_embedded"]["searchResult"]["page"]["totalElements"] == 31


def test_act_fixture_gives_the_act_id():
    act = items(load("act_search_rera.json"))[0]
    assert (meta(act, "dc.title"), meta(act, "dc.identifier.act_id")) == (RERA_TITLE, RERA_ACT_ID)
    assert meta(act, "dc.identifier.state_name") == "CENTRAL"


# --- Valid discovery results -------------------------------------------------------

def test_valid_result_from_real_fixture(rera_request, rera_candidates):
    found = result(rera_request, candidates=rera_candidates)
    assert [c.section_number for c in found.candidates] == ["18", "19"]
    assert found.candidates[0].section_title == "Return of amount and compensation."
    assert found.candidates[0].title_match is True                    # "return" in the title
    assert {"return", "interest", "possession"} <= set(found.candidates[0].matched_terms)


def test_candidate_provenance_and_metadata_survive_a_round_trip(rera_request, rera_candidates):
    found = result(rera_request, candidates=rera_candidates)
    again = DiscoveryResult.model_validate_json(found.model_dump_json())
    assert again == found
    s18 = again.candidates[0]
    hit = items(load("sections_rera_refund_or.json"))[0]
    assert s18.source_url == f"https://indiacode.gov.in/server/api/core/items/{hit['uuid']}"
    assert (s18.act_id, s18.act_name, s18.rank) == (RERA_ACT_ID, RERA_TITLE, 1)
    assert s18.origin == "india_code_search"
    assert again.query_sent == RERA_QUERY and again.discovered_at == NOW


def test_snippet_is_verbatim_section_text(rera_candidates):
    hit = items(load("sections_rera_refund_or.json"))[0]
    text = html_to_text(meta(hit, "dc.identifier.section_page_note"))
    assert rera_candidates[0].snippet in text
    assert len(rera_candidates[0].snippet) <= SNIPPET_MAX_CHARS


# --- Unverified status ---------------------------------------------------------------

def test_candidates_and_results_are_always_unverified(rera_request, rera_candidates):
    found = result(rera_request, candidates=rera_candidates)
    assert found.verification_status == "unverified"
    assert all(c.verification_status == "unverified" for c in found.candidates)
    data = rera_candidates[0].model_dump()
    with pytest.raises(ValidationError, match="verification_status"):
        ProvisionCandidate.model_validate(data | {"verification_status": "verified"})
    with pytest.raises(ValidationError, match="verification_status"):
        result(rera_request, candidates=rera_candidates, verification_status="verified")


def test_candidate_origin_cannot_claim_another_source(rera_candidates):
    data = rera_candidates[0].model_dump()
    with pytest.raises(ValidationError, match="origin"):
        ProvisionCandidate.model_validate(data | {"origin": "analyst_suggestion"})


# --- Empty results -------------------------------------------------------------------

def test_no_candidates_result(rera_request):
    empty = json.loads((FIXTURES / "search_empty.json").read_text())
    assert empty["_embedded"]["searchResult"]["page"]["totalElements"] == 0  # real empty response
    none_found = result(rera_request, "no_candidates")
    assert none_found.candidates == [] and none_found.act_id == RERA_ACT_ID


def test_no_candidates_needs_the_act_and_the_query(rera_request):
    with pytest.raises(ValidationError, match="requires the act_id and the query_sent"):
        result(rera_request, "no_candidates", query_sent=None)


def test_candidates_found_needs_candidates(rera_request):
    with pytest.raises(ValidationError, match="needs 1 to 2 candidates"):
        result(rera_request, "candidates_found", candidates=[])


# --- Invalid input -------------------------------------------------------------------

@pytest.mark.parametrize("terms", [
    [], ["refund"] * 2, [f"t{i}x" for i in range(MAX_TERMS + 1)],
    ['refund"'], ["section:18"], ["Refund"], ["refund interest"], ["a"], ["(refund"], ["x" * 41],
])
def test_request_rejects_unsafe_or_bad_terms(terms):
    with pytest.raises(ValidationError):
        DiscoveryRequest(act_name="Consumer Protection Act, 2019", terms=terms)


@pytest.mark.parametrize("fields", [
    {"act_name": "   "}, {"act_name": "x" * 201}, {"max_candidates": 0},
    {"max_candidates": MAX_CANDIDATES + 1}, {"question_ids": ["Q1", "Q1"]},
])
def test_request_rejects_bad_fields(fields):
    with pytest.raises(ValidationError):
        DiscoveryRequest(**({"act_name": "Consumer Protection Act, 2019", "terms": ["refund"]} | fields))


def test_invalid_input_result_may_lack_a_request():
    invalid = result(None, "invalid_input", message="act_name must not be blank")
    assert invalid.request is None and invalid.candidates == []


def test_only_invalid_input_may_lack_a_request():
    with pytest.raises(ValidationError, match="only an invalid_input result"):
        result(None, "source_unavailable")


def test_rejected_query_is_invalid_input(rera_request):
    error = load("error_422_unbalanced_quote.json")
    assert error["status"] == 422                                      # real India Code answer
    rejected = result(rera_request, "invalid_input", query_sent=RERA_QUERY, act_id=RERA_ACT_ID,
                      message="India Code rejected the query (HTTP 422).")
    assert rejected.candidates == []


# --- Ambiguous Acts ------------------------------------------------------------------

def test_fixture_has_many_acts_with_one_name():
    titles = [meta(i, "dc.title") for i in items(load("act_search_repealing_amending.json"))]
    assert len(titles) == 8 and all("Repealing and Amending Act" in t for t in titles)
    assert load("act_search_repealing_amending.json")["_embedded"]["searchResult"]["page"]["totalElements"] == 19


def test_ambiguous_result_has_no_act_or_candidates(rera_candidates):
    request = DiscoveryRequest(act_name="Repealing and Amending Act", terms=["repeal"])
    ambiguous = result(request, "ambiguous", message="19 central Acts share this name; give the year.")
    assert ambiguous.act_id is None and ambiguous.query_sent is None
    with pytest.raises(ValidationError, match="no single Act was found"):
        result(request, "ambiguous", act_id=RERA_ACT_ID)
    with pytest.raises(ValidationError):
        result(request, "ambiguous", candidates=rera_candidates[:1])


def test_act_not_found_has_no_act(rera_request):
    assert result(rera_request, "act_not_found").act_id is None
    with pytest.raises(ValidationError, match="no single Act was found"):
        result(rera_request, "act_not_found", query_sent=RERA_QUERY)


# --- Unavailable sources and malformed responses --------------------------------------

@pytest.mark.parametrize("status", ["source_unavailable", "malformed_response"])
def test_failures_carry_no_candidates(rera_request, rera_candidates, status):
    failed = result(rera_request, status, message="India Code returned HTTP 503.")
    assert failed.candidates == []
    with pytest.raises(ValidationError, match=f"{status} must not carry candidates"):
        result(rera_request, status, candidates=rera_candidates)


# --- Invalid or incomplete candidate data ----------------------------------------------

@pytest.mark.parametrize(("field", "value"), [
    ("source_url", "http://test1.indiacode.nic.in/handle/123456789/545141"),  # the dead stored uri
    ("source_url", "https://example.com/server/api/core/items/0b000f69-17c4-465e-a7e0-cad878af1f02"),
    ("source_url", "https://indiacode.gov.in/server/api/core/items/not-a-uuid"),
    ("section_number", "18(1)"), ("section_number", "Section 18"), ("section_number", ""),
    ("rank", 0), ("snippet", "   "), ("snippet", "x" * (SNIPPET_MAX_CHARS + 1)),
    ("act_id", ""), ("act_name", " "), ("matched_terms", ["Refund"]), ("matched_terms", ["refund", "refund"]),
])
def test_candidate_rejects_invalid_values(rera_candidates, field, value):
    with pytest.raises(ValidationError):
        ProvisionCandidate.model_validate(rera_candidates[0].model_dump() | {field: value})


@pytest.mark.parametrize("missing", ["act_id", "section_number", "section_title", "rank", "matched_terms",
                                     "title_match", "snippet", "source_url"])
def test_candidate_rejects_incomplete_data(rera_candidates, missing):
    data = rera_candidates[0].model_dump()
    del data[missing]
    with pytest.raises(ValidationError, match=missing):
        ProvisionCandidate.model_validate(data)


def test_title_match_needs_a_title(rera_candidates):
    with pytest.raises(ValidationError, match="title_match requires a section_title"):
        ProvisionCandidate.model_validate(rera_candidates[0].model_dump() | {"section_title": None})


def test_result_rejects_inconsistent_candidates(rera_request, rera_candidates):
    s18, s19 = rera_candidates
    with pytest.raises(ValidationError, match="ranks must be unique and in ascending order"):
        result(rera_request, candidates=[s19, s18])
    with pytest.raises(ValidationError, match="candidate sections must not repeat"):
        result(rera_request, candidates=[s18, s18.model_copy(update={"rank": 2})])
    with pytest.raises(ValidationError, match="belongs to another Act"):
        result(rera_request, candidates=[s18.model_copy(update={"act_id": "AC_CEN_OTHER"})])
    with pytest.raises(ValidationError, match="matched terms that were not requested"):
        result(rera_request, candidates=[s18.model_copy(update={"matched_terms": ["penalty"]})])
    with pytest.raises(ValidationError, match="needs 1 to 2 candidates"):
        result(rera_request, candidates=[s18, s19, s19.model_copy(update={"rank": 3, "section_number": "12"})])


def test_result_needs_a_timezone_aware_time(rera_request, rera_candidates):
    with pytest.raises(ValidationError, match="timezone-aware"):
        result(rera_request, candidates=rera_candidates, discovered_at=datetime(2026, 12, 25, 6, 0))
