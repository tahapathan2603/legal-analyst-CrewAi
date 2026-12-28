"""Two Acts for offline tests, with India Code's own recorded text, and ways to run on them.

RERA has ten sections, among them 11, 13, 17, 18 and 19 (as recorded in fixtures/india_code/discovery) and the
Indian Contract Act has 73 and 74. They are read by the real ActStore code from the
recorded responses; Store then serves them from memory.
"""

import copy
import html
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx

from src.config.llm_errors import LLMCallBudget
from src.flows.legal_research_flow import LegalResearchFlow
from src.legislation.registry import saved_registry
from src.legislation.resolver import resolve_plan_acts
from src.legislation.store import ActSchedules, ActSections, ActStore, StoreUnavailable
from src.schemas.research_plan import ResearchPlan
from src.schemas.retrieval import RetrievalRun
from src.tasks.section_picker import choose_sections
from src.tools.india_code_index import IndexUnavailable, IndiaCodeIndex

FIXTURES = Path(__file__).parent / "fixtures"
RECORDED = FIXTURES / "india_code"
WHEN = datetime(2026, 12, 1, tzinfo=UTC)
RERA, ICA = "Real Estate (Regulation and Development) Act, 2016", "Indian Contract Act, 1872"
RERA_ID, ICA_ID = (next(a.act_id for a in saved_registry().acts if name in a.title) for name in (RERA, ICA))
ITEM = "https://indiacode.gov.in/server/api/core/items/"
S18_URL, S19_URL = ITEM + "0b000f69-17c4-465e-a7e0-cad878af1f02", ITEM + "985c11f7-a522-437b-81d4-02649e6dce3b"
S74_URL = ITEM + "457aacbc-644b-4202-a3cb-1bc539e60bdd"
# The real section 73 as recorded in the Phase 6 live run.
ICA_S73 = json.loads((RECORDED / "pune_flat_results.json").read_text())[0]
S73_URL = ICA_S73["source_url"]
S18_EXCERPT = ("to return the amount received by him in respect of that apartment, plot, building, "
               "as the case may be, with interest at such rate as may be prescribed")
S73_EXCERPT = ("the party who suffers by such breach is entitled to receive, from the party who has broken "
               "the contract, compensation for any loss or damage caused to him thereby")
S74_EXCERPT = ("the party complaining of the breach is entitled, whether or not actual damage "
               "or loss is proved to have been caused thereby, to receive from the party who "
               "has broken the contract reasonable compensation")


def _objects(response: dict) -> list[dict]:
    return response["_embedded"]["searchResult"]["_embedded"]["objects"]


def _s73() -> dict:
    """The recorded response for s. 74 with the recorded values of s. 73 in it. No text is invented."""
    found = copy.deepcopy(_objects(json.loads((RECORDED / "section_search_ica_74.json").read_text()))[0])
    item = found["_embedded"]["indexableObject"]
    item["uuid"] = S73_URL.rsplit("/", 1)[1]
    item["metadata"]["dc.identifier.section_number"][0]["value"] = ICA_S73["section_number"]
    item["metadata"]["dc.title"][0]["value"] = ICA_S73["section_title"]
    item["metadata"]["dc.identifier.section_page_note"][0]["value"] = html.escape(ICA_S73["text"])
    item["metadata"]["dc.identifier.section_footnote"] = []
    return found


def _read(act_id: str, objects: list[dict]):
    body = {"_embedded": {"searchResult": {"page": {"totalElements": len(objects)}, "_embedded": {"objects": objects}}}}
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body)))
    return ActStore()._fetch_sections(client, act_id).sections


ACTS = {
    RERA_ID: _read(RERA_ID, _objects(json.loads((RECORDED / "discovery" / "sections_rera_refund_interest_possession.json").read_text()))),
    ICA_ID: _read(ICA_ID, [_s73(), *_objects(json.loads((RECORDED / "section_search_ica_74.json").read_text()))]),
}


class Store(ActStore):
    """Acts from memory; one that is not there is an Act India Code does not answer for."""

    def __init__(self, acts=None, schedules=(), stale=False, no_schedules=False):
        self.acts = ACTS if acts is None else acts
        self._schedules, self._stale, self._no_schedules = schedules, stale, no_schedules
        self.asked: list[str] = []

    def sections(self, act_id):
        self.asked.append(act_id)
        if act_id not in self.acts:
            raise StoreUnavailable("India Code did not answer usefully (ConnectError).")
        return ActSections(act_id=act_id, retrieved_at=WHEN, stale=self._stale, sections=self.acts[act_id])

    def schedules(self, act_id):
        if self._no_schedules:
            raise StoreUnavailable("India Code did not answer usefully (ConnectError).")
        return ActSchedules(act_id=act_id, retrieved_at=WHEN, stale=self._stale, schedules=list(self._schedules))


class FakeIndex(IndiaCodeIndex):
    """Fixed answers; `fail`: India Code is down."""

    def __init__(self, replacements=(), fail=False):
        super().__init__()
        self._replacements, self.fail = list(replacements), fail

    def replacements(self, act_name):
        if self.fail:
            raise IndexUnavailable("India Code did not answer (ConnectError).")
        return self._replacements


# --- Plans -----------------------------------------------------------------------


def lead(act=RERA, section=None, origin="mentioned_by_user", reason="Named by the user: refund with interest for delayed possession."):
    return {"act": act, "section": section, "origin": origin, "verification_status": "unverified",
            "confidence": "high", "reason": reason}


def cites(act: str, section: str) -> str:
    return f" [The user also cites Section {section} of the {act}.]"


def with_leads(plan: ResearchPlan, leads: list[dict]) -> ResearchPlan:
    """The plan with other leads. The query is rewritten to cite exactly the sections
    labelled mentioned_by_user, as a real query would; analyst suggestions are not in it."""
    query = plan.original_query.split(" [The user also cites")[0]
    query += "".join(cites(l["act"], l["section"]) for l in leads if l["section"] and l["origin"] == "mentioned_by_user")
    return ResearchPlan.model_validate(plan.model_dump() | {"provision_leads": leads, "original_query": query})


# --- Running -----------------------------------------------------------------------


def read_sections(plan: ResearchPlan, *numbers: str, store: ActStore | None = None) -> RetrievalRun:
    """The retrieval run when the model chooses these section numbers."""
    from tests.test_legal_researcher import ScriptedLLM

    plan, resolved = resolve_plan_acts(plan, saved_registry())
    return choose_sections(plan, resolved, store or Store(), LLMCallBudget(), llm=ScriptedLLM([], read=numbers))


def make_flow(replies, read=("19", "18"), store: ActStore | None = None, index: IndiaCodeIndex | None = None):
    """(flow, model). The model answers with `replies` and chooses the sections numbered `read`;
    read=None: its choice is one of the replies."""
    from tests.test_legal_researcher import ScriptedLLM

    llm = ScriptedLLM(replies, read=read)
    return LegalResearchFlow(llm=llm, store=store or Store(), index=index or FakeIndex(), suppress_flow_events=True), llm


# --- Findings, as statements with quotes (tests/helpers.py turns them into passage ids) ------


def provision(act, section, url, title, complete=True, status="retrieved"):
    got = status == "retrieved"
    return {"act_name": act, "section": section, "retrieval_status": status, "text_complete": complete and got,
            "verification_status": "unverified", "source_url": url if got else None, "section_title": title if got else None}


def rera_findings(extra_provisions=()) -> dict:
    """Honest findings for rera_plan when s. 74 (named by the user), s. 19 and s. 18 were read."""
    return {
        "original_query": "q",
        "question_results": [
            {"question_id": "Q1", "question": "RERA refund?", "related_issue_ids": ["I1", "I2"],
             "status": "partially_answered",
             "findings": [{"statement": "On delay the promoter must return the amount with interest.",
                           "act_name": RERA, "section": "18", "supporting_excerpt": S18_EXCERPT}],
             "unanswered_reason": "The prescribed interest rate is set by rules, which were not retrieved."},
            {"question_id": "Q2", "question": "Rate?", "related_issue_ids": ["I2"], "status": "unanswered",
             "findings": [], "unanswered_reason": "Needs Maharashtra rules and case law."},
        ],
        "provisions": [
            provision(ICA, "74", S74_URL, "Compensation for breach of contract where penalty stipulated for.", complete=False),
            provision(RERA, "18", S18_URL, "Return of amount and compensation."),
            provision(RERA, "19", S19_URL, "Rights and duties of allottees.", complete=False),
            *extra_provisions,
        ],
        "limitations": ["Retrieved text is not legally verified."],
    }


# --- Runs saved before Phase 10.3 ------------------------------------------------------------


def saved_retrieval(data: dict) -> RetrievalRun:
    """A retrieval run of Phase 8 in today's form: the sections the old search found or the
    analyst suggested are treated as chosen. Their texts are as saved."""
    outcomes = []
    for o in data["outcomes"]:
        if o["result"] is None or o.get("duplicate_of"):
            continue
        by_user = o["lookup"]["origin"] == "user_explicit"
        origin = "user_explicit" if by_user else "section_picker"
        outcomes.append({"lookup": o["lookup"] | {"origin": origin}, "result": o["result"] | (
            {} if by_user else {"selected_by": origin, "plan_act": o["lookup"].get("lead_act")})})
    return RetrievalRun.model_validate({"queue": {"lookups": [o["lookup"] for o in outcomes], "max_lookups": 10}, "outcomes": outcomes})
