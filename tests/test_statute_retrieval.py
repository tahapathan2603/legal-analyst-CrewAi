"""Offline tests for the Statute Retrieval Tool. Every HTTP call is mocked.

The fixtures in tests/fixtures/india_code/ are real India Code API responses
captured on 2026-12-17, so the parsing is tested against the actual format.
"""

import copy
import json
from pathlib import Path

import httpx
import pytest

from src.schemas.statute import StatuteRetrievalInput, StatuteRetrievalResult
from src.tools.india_code import html_to_text, retrieve_statute
from src.tools.statute_retrieval_tool import StatuteRetrievalTool, _cache_only_retrieved

FIXTURES = Path(__file__).parent / "fixtures" / "india_code"
S74_UUID = "457aacbc-644b-4202-a3cb-1bc539e60bdd"
ICA = "Indian Contract Act, 1872"


def load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


ACT_SEARCH = load("act_search_indian_contract_act.json")
SECTION_SEARCH = load("section_search_ica_74.json")
EMPTY_SEARCH = load("search_empty.json")


def section_item(payload: dict) -> dict:
    return payload["_embedded"]["searchResult"]["_embedded"]["objects"][0]["_embedded"]["indexableObject"]


def mock_client(act=ACT_SEARCH, section=SECTION_SEARCH, *, status=200, error=None, calls=None):
    """An httpx client whose 'India Code' answers from fixtures."""

    def handler(request: httpx.Request) -> httpx.Response:
        query = request.url.params.get("query", "")
        if calls is not None:
            calls.append(query)
        if error is not None:
            raise error
        if status != 200:
            return httpx.Response(status, text="Service Unavailable")
        body = act if "collection:ACT" in query else section
        if isinstance(body, str):
            return httpx.Response(200, text=body)
        return httpx.Response(200, json=body)

    return httpx.Client(transport=httpx.MockTransport(handler))


# --- Input validation -------------------------------------------------------

@pytest.mark.parametrize(
    ("section", "base", "sub"),
    [("74", "74", None), ("Section 74", "74", None), ("s. 74", "74", None),
     ("18(1)", "18", "(1)"), ("25f", "25F", None), ("2(oo)", "2", "(oo)")],
)
def test_section_formats_accepted(section, base, sub):
    request = StatuteRetrievalInput(act_name=ICA, section=section)
    assert (request.section_base, request.subsection) == (base, sub)


@pytest.mark.parametrize(
    ("act", "section"),
    [("   ", "74"), (ICA, ""), (ICA, "seventy four"), (ICA, "74; DROP"), ("x" * 201, "74")],
)
def test_invalid_input_rejected_without_any_request(act, section):
    calls = []
    result = retrieve_statute(act, section, client=mock_client(calls=calls))
    assert result.retrieval_status == "invalid_input"
    assert result.source_identified is False and result.text is None
    assert calls == []  # never touched the network


# --- Successful retrieval ---------------------------------------------------

def test_successful_retrieval_of_section_74():
    calls = []
    r = retrieve_statute(ICA, "74", client=mock_client(calls=calls))

    assert r.retrieval_status == "retrieved"
    assert r.source_identified is True
    assert r.verification_status == "unverified"  # retrieved is not verified
    assert r.act_name == "The Indian Contract Act, 1872"
    assert r.section_number == "74"
    assert r.section_title.startswith("Compensation for breach of contract where penalty")
    assert r.text.startswith("^1[When a contract has been broken")
    assert "Illustrations" in r.text and "(g) A borrows Rs. 100" in r.text
    assert "<" not in r.text  # HTML removed
    assert len(r.footnotes) == 4 and r.footnotes[0].startswith("^1. Subs. by Act 6 of 1899")
    assert r.jurisdiction == "CENTRAL"
    assert r.retrieved_at is not None
    assert any("not legally verified" in l for l in r.limitations)

    # Two-step lookup: Act first, then the section by act_id.
    assert len(calls) == 2
    assert "collection:ACT" in calls[0] and "CENTRAL" in calls[0]
    assert "AC_CEN_3_20_00035_187209_1523268996428" in calls[1] and "section_number:74" in calls[1]


def test_source_url_and_metadata_preserved():
    r = retrieve_statute(ICA, "74", client=mock_client())
    assert r.source_url == f"https://indiacode.gov.in/server/api/core/items/{S74_UUID}"
    assert r.web_url == "https://indiacode.gov.in/handle/123456789/531448"
    assert r.act_id == "AC_CEN_3_20_00035_187209_1523268996428"
    assert r.source_institution == "India Code, Ministry of Law and Justice, Legislative Department"
    assert "test1.indiacode" not in r.model_dump_json()  # the dead stored URI is never used


def test_subsection_request_returns_whole_section_with_limitation():
    r = retrieve_statute(ICA, "74(1)", client=mock_client())
    assert r.retrieval_status == "retrieved"
    assert any("not only subsection (1)" in l for l in r.limitations)


def test_act_name_without_year_matches_with_limitation():
    r = retrieve_statute("indian contract act", "74", client=mock_client())
    assert r.retrieval_status == "retrieved"
    assert any("No year was given" in l for l in r.limitations)


# --- Not found / ambiguous --------------------------------------------------

def test_act_not_found():
    r = retrieve_statute("Imaginary Statute Act, 2099", "1", client=mock_client(act=EMPTY_SEARCH))
    assert r.retrieval_status == "act_not_found"
    assert r.source_identified is False and r.text is None and r.source_url is None


def test_wrong_year_is_not_silently_matched():
    r = retrieve_statute("Indian Contract Act, 1999", "74", client=mock_client())
    assert r.retrieval_status == "act_not_found"


def test_section_not_found():
    r = retrieve_statute(ICA, "9999", client=mock_client(section=EMPTY_SEARCH))
    assert r.retrieval_status == "section_not_found"
    assert r.source_identified is True  # the Act itself was located
    assert r.text is None and r.verification_status == "unverified"


def test_duplicate_section_records_are_ambiguous():
    doubled = copy.deepcopy(SECTION_SEARCH)
    objects = doubled["_embedded"]["searchResult"]["_embedded"]["objects"]
    objects.append(copy.deepcopy(objects[0]))
    r = retrieve_statute(ICA, "74", client=mock_client(section=doubled))
    assert r.retrieval_status == "ambiguous" and r.text is None


# --- Website unavailable / network errors -----------------------------------

@pytest.mark.parametrize("status", [500, 503, 404])
def test_http_error_reported_as_source_unavailable(status):
    r = retrieve_statute(ICA, "74", client=mock_client(status=status))
    assert r.retrieval_status == "source_unavailable" and str(status) in r.message
    assert r.text is None


@pytest.mark.parametrize(
    "error",
    [httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), httpx.RemoteProtocolError("bad")],
)
def test_network_errors_reported_as_source_unavailable(error):
    r = retrieve_statute(ICA, "74", client=mock_client(error=error))
    assert r.retrieval_status == "source_unavailable"
    assert type(error).__name__ in r.message and r.text is None


# --- Missing or malformed content -------------------------------------------

def test_non_json_response_is_malformed():
    r = retrieve_statute(ICA, "74", client=mock_client(act="<html>maintenance</html>"))
    assert r.retrieval_status == "malformed_response"


def test_unexpected_json_structure_is_malformed():
    r = retrieve_statute(ICA, "74", client=mock_client(section={"unexpected": True}))
    assert r.retrieval_status == "malformed_response"


def test_section_record_without_text_is_malformed():
    blank = copy.deepcopy(SECTION_SEARCH)
    section_item(blank)["metadata"]["dc.identifier.section_page_note"] = [{"value": "<br/><hr/>"}]
    r = retrieve_statute(ICA, "74", client=mock_client(section=blank))
    assert r.retrieval_status == "malformed_response" and r.text is None


def test_section_record_without_id_is_malformed():
    no_id = copy.deepcopy(SECTION_SEARCH)
    del section_item(no_id)["uuid"]
    r = retrieve_statute(ICA, "74", client=mock_client(section=no_id))
    assert r.retrieval_status == "malformed_response" and r.source_url is None


# --- HTML conversion ---------------------------------------------------------

def test_html_to_text():
    html = '<span style="x"></span><sup>1</sup>[First &amp; line.<br/><hr/> <i>Explanation</i>.-- Two.]'
    assert html_to_text(html) == "^1[First & line.\nExplanation.-- Two.]"


# --- The CrewAI tool wrapper -------------------------------------------------

def test_tool_run_returns_typed_result():
    tool = StatuteRetrievalTool(http_client=mock_client())
    result = tool.run(act_name=ICA, section="74")
    assert isinstance(result, StatuteRetrievalResult) and result.retrieval_status == "retrieved"


def test_tool_output_for_agent_is_json():
    tool = StatuteRetrievalTool(http_client=mock_client())
    as_text = tool.format_output_for_agent(tool.run(act_name=ICA, section="74"))
    assert json.loads(as_text)["verification_status"] == "unverified"


def test_tool_rejects_blank_arguments_before_running():
    tool = StatuteRetrievalTool(http_client=mock_client())
    with pytest.raises(ValueError, match="act_name must not be blank"):
        tool.run(act_name="  ", section="74")


def test_only_successful_retrievals_are_cached():
    ok = retrieve_statute(ICA, "74", client=mock_client())
    down = retrieve_statute(ICA, "74", client=mock_client(status=503))
    assert _cache_only_retrieved(None, ok) is True
    assert _cache_only_retrieved(None, down) is False


def test_start_run_clears_results_and_usage():
    """One tool instance can serve several runs: each starts without the results and the count of the last."""
    tool = StatuteRetrievalTool(http_client=mock_client())
    tool.max_usage_count = 5
    tool.run(act_name=ICA, section="74")
    assert len(tool.results) == 1 and tool.current_usage_count == 1
    tool.start_run()
    assert tool.results == [] and tool.current_usage_count == 0
    assert tool.max_usage_count == 5  # the limit itself is kept
