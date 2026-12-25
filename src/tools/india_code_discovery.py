"""Discover candidate sections of a central Act on India Code from keywords.

Deterministic: no LLM. Used when a research plan names an Act but no section,
so section numbers come from India Code's own search, never from model memory.

Steps (two searches, both through india_code._search):
  1. find_act() resolves the exact central Act and its act_id (as retrieval does).
  2. One section search inside that act_id, built only from validated terms:
         dc.identifier.collection:SECTION AND dc.identifier.act_id:<id> AND (t1 OR t2 ...)
     India Code returns hits in relevance order with full text, but no scores
     or snippets.
  3. Local signals choose which hits become candidates, in this priority:
     not a generic section; then a higher score (TITLE_WEIGHT x terms in the title
     + terms matched anywhere); then India Code's own rank.
     Generic sections (Definitions, Short title, rule-making powers, ...) are
     demoted, not removed: they fill remaining places only.
  4. The chosen candidates are returned in India Code's original order, with
     their original ranks, a verbatim snippet and the item's source URL.

Every failure is returned as a status, never raised. A query India Code rejects
(HTTP 400/422) is "invalid_input", not "source_unavailable".
"""

import re
from datetime import UTC, datetime
from typing import Any

import httpx
from pydantic import ValidationError

from src.schemas.discovery import SNIPPET_MAX_CHARS, DiscoveryRequest, DiscoveryResult, ProvisionCandidate
from src.tools.india_code import ITEM_URL, _LookupFailed, _meta, _new_client, _search, find_act, html_to_text

SEARCH_WINDOW = 10  # hits requested from India Code (~11-16 KB each); candidates come from these
TITLE_WEIGHT = 1  # a term in the title counts once more: titles state the subject (2 let one title word beat India Code's rank 3 with rank 8; see Step 3)
SNIPPET_LEAD_CHARS = 80  # text kept before the first match, for context
QUERY_REJECTED_STATUSES = (400, 422)
# Newer Acts have a hyphen in the id (AC_CEN_6_0_00038_2020-35_...). Only letters, digits,
# "_" and "-" inside: nothing that means something in the query syntax.
_SAFE_ACT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

GENERIC_TITLES = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^definitions?\b",
        r"^short title",
        r"^interpretation\b",
        r"^repeals? and savings?\b",
        r"^savings?\b",
        r"\bpowers? (?:of [\w ]+ )?to make (?:rules|regulations)\b",
    )
]

DISCOVERY_LIMITATIONS = [
    "Candidates come from India Code's keyword search. They are leads to retrieve "
    "and check, not evidence, and are not legally verified.",
    "Keyword search matches words, not meaning: a relevant section that uses "
    "different words can be missed.",
]


def build_section_query(act_id: str, terms: list[str]) -> str:
    """The only query discovery sends for sections. `terms` are validated
    DiscoveryRequest terms ([a-z0-9]+), so nothing can alter the query syntax."""
    if not _SAFE_ACT_ID.match(act_id):
        raise ValueError(f"unexpected characters in act_id {act_id!r}")
    return (
        f"dc.identifier.collection:SECTION AND dc.identifier.act_id:{act_id} "
        f"AND ({' OR '.join(terms)})"
    )


def is_generic_section(title: str | None) -> bool:
    return any(p.search((title or "").strip()) for p in GENERIC_TITLES)


def _term_pattern(term: str) -> re.Pattern[str]:
    """A term matches a word that starts with it ("refund" matches "refunds"),
    close to India Code's own light stemming."""
    return re.compile(rf"\b{re.escape(term)}\w*", re.IGNORECASE)


def make_snippet(text: str, terms: list[str]) -> str:
    """A verbatim extract (at most SNIPPET_MAX_CHARS) starting a little before the
    earliest match, cut at word boundaries. Without a match, the opening text."""
    positions = [m.start() for t in terms if (m := _term_pattern(t).search(text))]
    start = 0
    if positions:
        start = max(0, min(positions) - SNIPPET_LEAD_CHARS)
        if start:  # begin at a word boundary
            space = text.find(" ", start)
            start = space + 1 if 0 <= space < min(positions) else start
    end = start + SNIPPET_MAX_CHARS
    if end < len(text):  # end at a word boundary
        space = text.rfind(" ", start, end)
        end = space if space > start else end
    return text[start:end].strip()


def _hit_to_candidate(hit: dict, rank: int, terms: list[str], act_id: str) -> tuple[ProvisionCandidate, dict]:
    """Build a candidate (raises ValueError/ValidationError if the record is incomplete)."""
    title = _meta(hit, "dc.title")
    text = html_to_text(_meta(hit, "dc.identifier.section_page_note") or "")
    if not text:
        raise ValueError("section record has no text")
    if not hit.get("uuid"):
        raise ValueError("section record has no id")
    title_hits = [t for t in terms if _term_pattern(t).search(title or "")]
    text_hits = [t for t in terms if _term_pattern(t).search(text)]
    matched = [t for t in terms if t in title_hits or t in text_hits]
    candidate = ProvisionCandidate(
        act_name=_meta(hit, "dc.identifier.act_name") or "",
        act_id=act_id,
        section_number=_meta(hit, "dc.identifier.section_number") or "",
        section_title=title,
        rank=rank,
        matched_terms=matched,
        title_match=bool(title_hits),
        snippet=make_snippet(text, matched or terms),
        source_url=ITEM_URL.format(uuid=hit["uuid"]),
    )
    signals = {"generic": is_generic_section(title), "title_hits": len(title_hits), "matched": len(matched)}
    return candidate, signals


def _priority(entry: tuple[ProvisionCandidate, dict]) -> tuple:
    candidate, s = entry
    return (s["generic"], -(TITLE_WEIGHT * s["title_hits"] + s["matched"]), candidate.rank)


def discover_sections(
    request: DiscoveryRequest | dict[str, Any], client: httpx.Client | None = None
) -> DiscoveryResult:
    """Find candidate sections for one Act. Never raises for expected failures."""
    if not isinstance(request, DiscoveryRequest):
        raw = request if isinstance(request, dict) else {}
        try:
            request = DiscoveryRequest.model_validate(request)
        except ValidationError as e:
            reasons = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()[:5])
            return DiscoveryResult(
                requested_act=str(raw.get("act_name", "")), request=None, discovery_status="invalid_input",
                query_sent=None, act_name=None, act_id=None, message=f"Invalid discovery request: {reasons}",
                limitations=[], discovered_at=datetime.now(UTC),
            )

    state: dict[str, Any] = {"query_sent": None, "act_name": None, "act_id": None}
    limitations: list[str] = []

    def outcome(status: str, message: str, candidates: list[ProvisionCandidate] | None = None) -> DiscoveryResult:
        return DiscoveryResult(
            requested_act=request.act_name, request=request, discovery_status=status,
            candidates=candidates or [], message=message,
            limitations=limitations + DISCOVERY_LIMITATIONS, discovered_at=datetime.now(UTC), **state,
        )

    owns_client = client is None
    client = client or _new_client()
    try:
        act_item, act_notes = find_act(client, request.act_name)
        limitations.extend(act_notes)
        act_id = _meta(act_item, "dc.identifier.act_id")
        state["act_name"] = _meta(act_item, "dc.title")
        if not act_id or not _SAFE_ACT_ID.match(act_id):
            return outcome("malformed_response", "India Code's Act record has no usable act_id.")
        state["act_id"] = act_id
        if (_meta(act_item, "dc.identifier.repealed") or "").lower() == "true":
            limitations.append("India Code marks this Act as repealed.")

        state["query_sent"] = build_section_query(act_id, request.terms)
        hits = _search(client, state["query_sent"], size=SEARCH_WINDOW)
    except _LookupFailed as e:
        if e.status in ("act_not_found", "ambiguous"):
            state.update(act_name=None, act_id=None, query_sent=None)
        return outcome(e.status, e.message)
    except httpx.HTTPStatusError as e:
        code = e.response.status_code
        if code in QUERY_REJECTED_STATUSES:
            return outcome("invalid_input", f"India Code rejected the search query (HTTP {code}).")
        return outcome("source_unavailable", f"India Code returned HTTP {code}.")
    except httpx.TransportError as e:
        return outcome("source_unavailable", f"Could not reach India Code ({e.__class__.__name__}).")
    finally:
        if owns_client:
            client.close()

    own = [h for h in hits if _meta(h, "dc.identifier.act_id") == act_id]  # search is tokenised
    if not own:
        return outcome("no_candidates", f"No section of {state['act_name'].rstrip('.')} matched {request.terms}.")

    usable: list[tuple[ProvisionCandidate, dict]] = []
    seen_sections: set[str] = set()
    skipped = duplicates = 0
    for rank, hit in enumerate(own, start=1):
        try:
            candidate, signals = _hit_to_candidate(hit, rank, request.terms, act_id)
        except (ValueError, ValidationError):
            skipped += 1
            continue
        if candidate.section_number.upper() in seen_sections:
            duplicates += 1
            continue
        seen_sections.add(candidate.section_number.upper())
        usable.append((candidate, signals))
    if not usable:
        return outcome("malformed_response", f"India Code returned {len(own)} section records, none complete.")
    if skipped:
        limitations.append(f"{skipped} incomplete section record(s) from India Code were skipped.")
    if duplicates:
        limitations.append(f"{duplicates} duplicate section record(s) from India Code were skipped.")

    chosen = sorted(usable, key=_priority)[: request.max_candidates]
    chosen.sort(key=lambda entry: entry[0].rank)  # back to India Code's order
    for candidate, signals in chosen:
        if signals["generic"]:
            limitations.append(
                f"s. {candidate.section_number} ({candidate.section_title}) is a general section; "
                "it was kept only because fewer specific sections matched."
            )
    limitations.append(
        f"Chosen from the first {len(own)} section(s) India Code ranked for these terms."
    )
    candidates = [c for c, _ in chosen]
    return outcome(
        "candidates_found",
        f"Found {len(candidates)} candidate section(s) of {state['act_name'].rstrip('.')}: "
        + ", ".join(f"s. {c.section_number}" for c in candidates) + ".",
        candidates,
    )
