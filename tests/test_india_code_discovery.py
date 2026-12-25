"""Phase 7, step 2: the India Code discovery engine. Offline.

India Code is replaced by httpx.MockTransport serving the real responses in
fixtures/india_code/discovery/. The Act search and the section search are told
apart by the query, and every query sent is recorded so tests can check it.
"""

import copy
import json
import re
from pathlib import Path

import httpx
import pytest

from src.schemas.discovery import ITEM_URL_PATTERN, SNIPPET_MAX_CHARS, DiscoveryRequest, DiscoveryResult
from src.tools.india_code import html_to_text
from src.tools.india_code_discovery import (
    SEARCH_WINDOW,
    build_section_query,
    discover_sections,
    is_generic_section,
    make_snippet,
)
from src.tools.india_code_discovery import _term_pattern

FIXTURES = Path(__file__).parent / "fixtures" / "india_code"
DISCOVERY = FIXTURES / "discovery"

RERA = "The Real Estate (Regulation and Development) Act, 2016"
RERA_ID = "AC_CEN_17_19_00033_201616_1517807328405"
RERA_TERMS = ["refund", "return", "interest", "possession", "withdraw", "delay"]
CPA = "The Consumer Protection Act, 2019"
CPA_ID = "AC_CEN_21_44_00007_201935_1596441164903"
CPA_TERMS = ["deficiency", "refund", "complaint", "compensation", "service"]


def load(name: str) -> dict:
    path = DISCOVERY / name if (DISCOVERY / name).exists() else FIXTURES / name
    return json.loads(path.read_text())


def hits(response: dict) -> list[dict]:
    return [o["_embedded"]["indexableObject"] for o in response["_embedded"]["searchResult"]["_embedded"]["objects"]]


def meta(item: dict, key: str) -> str | None:
    values = item["metadata"].get(key) or []
    return values[0]["value"] if values else None


def respond(body) -> httpx.Response:
    if isinstance(body, httpx.Response):
        return body
    if isinstance(body, Exception):
        raise body
    if isinstance(body, (dict, list)):
        return httpx.Response(200, json=body)
    return httpx.Response(200, content=body)


def india_code(act="act_search_rera.json", sections="sections_rera_refund_or.json", queries=None):
    """A client whose Act search and section search return the given fixtures.
    Each may also be a dict, a raw body, an httpx.Response or an exception."""
    def handler(request: httpx.Request) -> httpx.Response:
        query = request.url.params["query"]
        if queries is not None:
            queries.append((query, request.url.params.get("size")))
        body = act if "collection:ACT" in query else sections
        return respond(load(body) if isinstance(body, str) and body.endswith(".json") else body)
    return httpx.Client(transport=httpx.MockTransport(handler))


def discover(act_name=RERA, terms=RERA_TERMS, max_candidates=2, **client_args) -> DiscoveryResult:
    request = {"act_name": act_name, "terms": terms, "max_candidates": max_candidates}
    return discover_sections(request, india_code(**client_args))


def numbers(result: DiscoveryResult) -> list[str]:
    return [c.section_number for c in result.candidates]


def with_hits(fixture: str, change) -> dict:
    """A copy of a section-search fixture with its hit list changed by `change`."""
    response = copy.deepcopy(load(fixture))
    objects = response["_embedded"]["searchResult"]["_embedded"]["objects"]
    objects[:] = change(objects)
    return response


# --- RERA refund / interest ---------------------------------------------------


def test_rera_refund_discovery_finds_sections_18_and_19():
    result = discover()
    assert result.discovery_status == "candidates_found"
    assert numbers(result) == ["18", "19"]
    assert result.act_id == RERA_ID
    assert result.act_name.startswith("The Real Estate (Regulation and Development) Act, 2016")
    s18 = result.candidates[0]
    assert s18.section_title == "Return of amount and compensation."
    assert s18.title_match is True
    assert s18.matched_terms == ["return", "interest", "possession", "withdraw", "delay"]


def test_original_india_code_ranks_are_kept():
    result = discover(max_candidates=5)
    server_order = [meta(h, "dc.identifier.section_number") for h in hits(load("sections_rera_refund_or.json"))]
    assert numbers(result) == server_order == ["18", "19", "12", "4", "17"]
    assert [c.rank for c in result.candidates] == [1, 2, 3, 4, 5]


def test_candidates_keep_act_metadata_and_request():
    result = discover()
    for c in result.candidates:
        assert c.act_id == RERA_ID
        assert c.act_name
        assert c.origin == "india_code_search"
    assert result.request.terms == RERA_TERMS
    assert result.requested_act == RERA


# --- Consumer Protection Act ------------------------------------------------------


def test_consumer_protection_discovery():
    result = discover(CPA, CPA_TERMS, 3, act="act_search_consumer_protection.json",
                      sections="sections_cpa_complaint_or.json")
    assert result.discovery_status == "candidates_found"
    assert result.act_id == CPA_ID
    # s.2 Definitions (India Code's #2, matches every term) is demoted out of 3 places.
    assert numbers(result) == ["39", "35", "38"]
    assert [c.rank for c in result.candidates] == [1, 4, 5]


# --- Ranking and generic-section demotion -------------------------------------------


def test_definitions_is_demoted_not_excluded():
    result = discover(CPA, CPA_TERMS, 5, act="act_search_consumer_protection.json",
                      sections="sections_cpa_complaint_or.json")
    assert numbers(result) == ["39", "2", "85", "35", "38"]  # all five, server order
    assert any("s. 2 (Definitions.)" in note and "general section" in note for note in result.limitations)


def test_title_weight_outranks_a_weak_server_rank():
    # s.35 and s.38 (rank 4 and 5) have "complaint" in the title and beat s.85 (rank 3),
    # whose only match is "service" in "product service provider".
    result = discover(CPA, CPA_TERMS, 3, act="act_search_consumer_protection.json",
                      sections="sections_cpa_complaint_or.json")
    assert "85" not in numbers(result)


def test_server_rank_breaks_ties():
    # Make every hit identical in content; then India Code's order decides.
    def same_text(objects):
        text = objects[0]["_embedded"]["indexableObject"]["metadata"]["dc.identifier.section_page_note"]
        title = objects[0]["_embedded"]["indexableObject"]["metadata"]["dc.title"]
        for o in objects:
            o["_embedded"]["indexableObject"]["metadata"]["dc.identifier.section_page_note"] = text
            o["_embedded"]["indexableObject"]["metadata"]["dc.title"] = title
        return objects
    result = discover(max_candidates=2, sections=with_hits("sections_rera_refund_or.json", same_text))
    assert [c.rank for c in result.candidates] == [1, 2]


@pytest.mark.parametrize("title", [
    "Definitions.", "Definition", "Short title, extent and commencement.", "Short title and commencement.",
    "Interpretation.", "Power of appropriate Government to make rules.", "Power to make regulations.",
    "Powers of Central Government to make rules.", "Repeal and savings.", "Savings.",
])
def test_generic_titles(title):
    assert is_generic_section(title)


@pytest.mark.parametrize("title", [
    "Return of amount and compensation.", "Rights and duties of allottees.",
    "Findings of District Commission.", None, "",
])
def test_specific_titles(title):
    assert not is_generic_section(title)


def test_rera_live_regression_section_18_outranks_section_40():
    # Recorded live response (Step 3). s.18 is India Code's #3 but has no search term in
    # its title; s.40 is #8 with "interest" in its title. With titles counting double,
    # s.40 took the second place; s.18 is the refund-and-interest provision.
    result = discover(terms=["refund", "interest", "possession"], max_candidates=2,
                      sections="sections_rera_refund_interest_possession.json")
    assert result.discovery_status == "candidates_found"
    assert numbers(result) == ["19", "18"]
    assert [c.rank for c in result.candidates] == [1, 3]
    assert "40" not in numbers(result)
    assert all(c.verification_status == "unverified" for c in result.candidates)
    assert result.candidates[1].source_url == (
        "https://indiacode.gov.in/server/api/core/items/"
        + next(h["uuid"] for h in hits(load("sections_rera_refund_interest_possession.json"))
               if meta(h, "dc.identifier.section_number") == "18"))
    s40 = next(h for h in hits(load("sections_rera_refund_interest_possession.json"))
               if meta(h, "dc.identifier.section_number") == "40")
    assert "interest" in meta(s40, "dc.title").lower()  # the title hit is still real
    wider = discover(terms=["refund", "interest", "possession"], max_candidates=5,
                     sections="sections_rera_refund_interest_possession.json")
    ranks = {c.section_number: c.rank for c in wider.candidates}
    assert "18" in ranks and ("40" not in ranks or ranks["18"] < ranks["40"])


# --- Vocabulary gap -------------------------------------------------------------


def test_vocabulary_gap_single_term_misses_section_18():
    # Real India Code result: "refund" alone finds only s.19 and s.2; s.18 says
    # "return the amount". Discovery reports what India Code finds, nothing more.
    result = discover(terms=["refund"], sections="sections_rera_refund_only.json")
    assert numbers(result) == ["19", "2"]
    assert "18" not in numbers(result)
    assert any("different words" in note for note in result.limitations)


def test_synonym_terms_close_the_gap():
    assert "18" in numbers(discover())


# --- Snippets -------------------------------------------------------------------


def _section_text(fixture: str, number: str) -> str:
    hit = next(h for h in hits(load(fixture)) if meta(h, "dc.identifier.section_number") == number)
    return html_to_text(meta(hit, "dc.identifier.section_page_note"))


@pytest.mark.parametrize("fixture,act,terms,n", [
    ("sections_rera_refund_or.json", RERA, RERA_TERMS, 5),
    ("sections_rera_refund_only.json", RERA, ["refund"], 2),
])
def test_snippets_are_verbatim_and_bounded(fixture, act, terms, n):
    result = discover(act, terms, n, sections=fixture)
    for c in result.candidates:
        assert len(c.snippet) <= SNIPPET_MAX_CHARS
        assert c.snippet in _section_text(fixture, c.section_number)


def test_snippet_contains_the_match():
    result = discover(terms=["refund"], sections="sections_rera_refund_only.json")
    s19 = result.candidates[0]
    assert "refund" in s19.snippet.lower()
    assert "entitled to claim the refund" in s19.snippet


def test_make_snippet_word_boundaries_and_fallback():
    text = " ".join(f"word{i}" for i in range(200)) + " the refund is due " + "tail " * 100
    snippet = make_snippet(text, ["refund"])
    assert "refund" in snippet and len(snippet) <= SNIPPET_MAX_CHARS
    assert snippet in text
    assert not snippet.startswith("ord") and snippet.split()[0].startswith("word")
    assert make_snippet("Short text without the term.", ["refund"]) == "Short text without the term."
    long = "abc " * 200
    assert make_snippet(long, ["zzz"]) == long[:SNIPPET_MAX_CHARS].strip()


def test_term_matches_word_prefix_only():
    # "refund" matches "refunded", but "interest" must not match inside "disinterested".
    assert _term_pattern("refund").search("is refunded to the allottee")
    assert not _term_pattern("interest").search("a disinterested party")
    result = discover(terms=["refund"], sections="sections_rera_refund_only.json")
    assert all(c.matched_terms == ["refund"] for c in result.candidates)


# --- Query construction ---------------------------------------------------------


def test_query_built_only_from_validated_terms():
    queries = []
    result = discover(queries=queries)
    expected = (f"dc.identifier.collection:SECTION AND dc.identifier.act_id:{RERA_ID} "
                "AND (refund OR return OR interest OR possession OR withdraw OR delay)")
    assert result.query_sent == expected
    assert queries[-1] == (expected, str(SEARCH_WINDOW))
    assert queries[-1][0] == load("sections_rera_refund_or.json")["query"]  # what India Code itself recorded


@pytest.mark.parametrize("terms", [
    ['refund"'], ["refund)"], ["a:b"], ["Refund"], ["refund OR x"], ["&&"], ["!refund"], [""],
])
def test_unsafe_terms_never_reach_india_code(terms):
    queries = []
    result = discover(terms=terms, queries=queries)
    assert result.discovery_status == "invalid_input"
    assert result.request is None and result.query_sent is None
    assert queries == []  # nothing was sent at all


def test_raw_user_text_is_rejected():
    queries = []
    result = discover(terms=["my builder has not given possession, can I get a refund?"], queries=queries)
    assert result.discovery_status == "invalid_input"
    assert queries == []


@pytest.mark.parametrize("bad", [{}, {"act_name": RERA}, {"terms": ["refund"]},
                                 {"act_name": " ", "terms": ["refund"]}, "not a dict"])
def test_invalid_requests(bad):
    result = discover_sections(bad, india_code())
    assert result.discovery_status == "invalid_input"
    assert result.candidates == []
    assert result.message.startswith("Invalid discovery request")


def test_accepts_a_validated_request():
    request = DiscoveryRequest(act_name=RERA, terms=["refund"], question_ids=["Q2"])
    result = discover_sections(request, india_code(sections="sections_rera_refund_only.json"))
    assert result.discovery_status == "candidates_found"
    assert result.request.question_ids == ["Q2"]


def test_unsafe_act_id_from_india_code_is_not_inserted():
    with pytest.raises(ValueError):
        build_section_query("AC_1) OR (x", ["refund"])
    act = copy.deepcopy(load("act_search_rera.json"))
    hits(act)[0]["metadata"]["dc.identifier.act_id"][0]["value"] = "AC_1) OR (x"
    queries = []
    result = discover(act=act, queries=queries)
    assert result.discovery_status == "malformed_response"
    assert all("collection:SECTION" not in q for q, _ in queries)


# --- Empty results and Act resolution ---------------------------------------------


def test_no_candidates():
    result = discover(sections="search_empty.json")
    assert result.discovery_status == "no_candidates"
    assert result.candidates == []
    assert result.act_id == RERA_ID and result.query_sent


def test_hits_from_other_acts_are_dropped():
    def other_act(objects):
        for o in objects:
            o["_embedded"]["indexableObject"]["metadata"]["dc.identifier.act_id"][0]["value"] = "AC_OTHER"
        return objects
    result = discover(sections=with_hits("sections_rera_refund_or.json", other_act))
    assert result.discovery_status == "no_candidates"


def test_ambiguous_act():
    queries = []
    result = discover("Repealing and Amending Act", act="act_search_repealing_amending.json", queries=queries)
    assert result.discovery_status == "ambiguous"
    assert result.act_id is None and result.query_sent is None and result.candidates == []
    assert "Specify the year" in result.message
    assert len(queries) == 1  # no section search


def test_unknown_act():
    result = discover("The Imaginary Act, 2099", act="search_empty.json")
    assert result.discovery_status == "act_not_found"
    assert result.act_id is None and result.query_sent is None


def test_act_without_year_is_noted():
    result = discover("The Real Estate (Regulation and Development) Act")
    assert result.discovery_status == "candidates_found"
    assert any("No year was given" in note for note in result.limitations)


def test_repealed_act_is_noted():
    act = copy.deepcopy(load("act_search_rera.json"))
    hits(act)[0]["metadata"]["dc.identifier.repealed"][0]["value"] = "true"
    result = discover(act=act)
    assert any("repealed" in note for note in result.limitations)


# --- HTTP errors: rejected query vs outage --------------------------------------------


@pytest.mark.parametrize("code", [400, 422])
def test_rejected_section_query_is_invalid_input_not_outage(code):
    error = httpx.Response(code, json=load("error_422_unbalanced_quote.json"))
    result = discover(sections=error)
    assert result.discovery_status == "invalid_input"
    assert "rejected the search query" in result.message
    assert result.query_sent  # kept, so the query can be inspected
    assert result.act_id == RERA_ID


def test_rejected_act_query_is_invalid_input():
    result = discover(act=httpx.Response(422, json=load("error_422_unbalanced_quote.json")))
    assert result.discovery_status == "invalid_input"
    assert result.query_sent is None


@pytest.mark.parametrize("where", ["act", "sections"])
@pytest.mark.parametrize("failure", [
    httpx.Response(503, text="Service Unavailable"),
    httpx.Response(500, text="error"),
    httpx.ConnectError("refused"),
    httpx.ReadTimeout("slow"),
])
def test_source_unavailable(where, failure):
    result = discover(**{where: failure})
    assert result.discovery_status == "source_unavailable"
    assert result.candidates == []


# --- Malformed responses ---------------------------------------------------------


@pytest.mark.parametrize("where", ["act", "sections"])
@pytest.mark.parametrize("body", [b"<html>not json</html>", {"_embedded": {}}, [], {"unexpected": 1}])
def test_malformed_responses(where, body):
    result = discover(**{where: body})
    assert result.discovery_status == "malformed_response"
    assert result.candidates == []


def test_act_record_without_act_id_is_malformed():
    act = copy.deepcopy(load("act_search_rera.json"))
    del hits(act)[0]["metadata"]["dc.identifier.act_id"]
    assert discover(act=act).discovery_status == "malformed_response"


def test_all_section_records_unusable_is_malformed():
    def strip(objects):
        for o in objects:
            o["_embedded"]["indexableObject"]["metadata"].pop("dc.identifier.section_page_note", None)
        return objects
    result = discover(sections=with_hits("sections_rera_refund_or.json", strip))
    assert result.discovery_status == "malformed_response"


def test_incomplete_and_duplicate_records_are_skipped():
    def damage(objects):
        objects[0]["_embedded"]["indexableObject"]["uuid"] = None  # s.18 has no id
        dup = copy.deepcopy(objects[1])  # s.19 twice
        return [objects[0], objects[1], dup, *objects[2:]]
    result = discover(max_candidates=5, sections=with_hits("sections_rera_refund_or.json", damage))
    assert result.discovery_status == "candidates_found"
    assert numbers(result) == ["19", "12", "4", "17"]
    assert [c.rank for c in result.candidates] == [2, 4, 5, 6]  # original positions
    assert any("incomplete" in n for n in result.limitations)
    assert any("duplicate" in n for n in result.limitations)


# --- Source URLs and verification status ----------------------------------------------


def test_source_urls_are_india_code_items():
    result = discover(max_candidates=5)
    by_number = {meta(h, "dc.identifier.section_number"): h["uuid"] for h in hits(load("sections_rera_refund_or.json"))}
    for c in result.candidates:
        assert re.fullmatch(ITEM_URL_PATTERN, c.source_url)
        assert c.source_url == f"https://indiacode.gov.in/server/api/core/items/{by_number[c.section_number]}"
        assert "test1.indiacode.nic.in" not in c.source_url


def test_record_with_bad_uuid_is_skipped():
    def bad_uuid(objects):
        objects[0]["_embedded"]["indexableObject"]["uuid"] = "../../etc/passwd"
        return objects
    result = discover(sections=with_hits("sections_rera_refund_or.json", bad_uuid))
    assert "18" not in numbers(result)


@pytest.mark.parametrize("kwargs", [
    {}, {"sections": "search_empty.json"}, {"act": "act_search_repealing_amending.json"},
    {"sections": httpx.Response(503)}, {"terms": ["Bad term"]},
])
def test_everything_is_unverified(kwargs):
    result = discover(**kwargs)
    assert result.verification_status == "unverified"
    assert all(c.verification_status == "unverified" for c in result.candidates)
    assert any("not legally verified" in n for n in result.limitations) or result.discovery_status == "invalid_input"


def test_result_round_trips_through_json():
    result = discover()
    assert DiscoveryResult.model_validate_json(result.model_dump_json()) == result
