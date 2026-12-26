"""Retrieve one section of a central Indian Act from India Code.

India Code (https://indiacode.gov.in) runs DSpace 9 and exposes a public JSON
REST API. Inspected on 2026-12-17:

  * Acts and sections are separate items. Act items have
    dc.identifier.collection = ACT; each section is its own item with
    collection = SECTION, the parent's dc.identifier.act_id, its
    dc.identifier.section_number, and the statutory text as HTML in
    dc.identifier.section_page_note (amendment notes in section_footnote).
  * dc.identifier.state_name = CENTRAL distinguishes central Acts from state
    versions of the same Act.
  * The stored dc.identifier.uri points at test1.indiacode.nic.in, which does
    not resolve, so it is never used. The API item URL (the exact record the
    text came from) is the source_url.

Retrieval is two searches: Act name -> act_id, then act_id + section number.
No text is ever generated: every failure is returned as a status, not a guess.
"""

import re
from datetime import UTC, datetime
from html import unescape
from html.parser import HTMLParser

import httpx
from pydantic import ValidationError

from src.schemas.statute import StatuteRetrievalInput, StatuteRetrievalResult

BASE_URL = "https://indiacode.gov.in"
SEARCH_URL = f"{BASE_URL}/server/api/discover/search/objects"
ITEM_URL = f"{BASE_URL}/server/api/core/items/{{uuid}}"
WEB_URL = f"{BASE_URL}/handle/{{handle}}"
USER_AGENT = "legal-intelligence-ai/0.1 (research prototype)"
TIMEOUT_SECONDS = 20.0

STANDARD_LIMITATIONS = [
    "Retrieved from India Code but not legally verified: not cross-checked against "
    "the Gazette or any other official copy.",
    "India Code publishes the current consolidated text; it may lag recent "
    "amendments and does not show the version in force on a past date.",
]


class _LookupFailed(Exception):
    def __init__(self, status: str, message: str, source_identified: bool = False):
        super().__init__(message)
        self.status = status
        self.message = message
        self.source_identified = source_identified


# ---------------------------------------------------------------------------
# HTML -> plain text
# ---------------------------------------------------------------------------
class _TextExtractor(HTMLParser):
    """Keep text, turn <br>/<hr> into line breaks, render <sup>n</sup> as ^n."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in ("br", "hr", "p", "center"):
            self.parts.append("\n")
        elif tag == "sup":
            self.parts.append("^")

    def handle_data(self, data):
        self.parts.append(data)


def html_to_text(fragment: str) -> str:
    parser = _TextExtractor()
    parser.feed(fragment)
    lines = (re.sub(r"[ \t\xa0]+", " ", line).strip() for line in "".join(parser.parts).split("\n"))
    return "\n".join(line for line in lines if line)


def split_footnotes(fragment: str) -> list[str]:
    """India Code separates footnotes with <hr> rules."""
    return [text for part in re.split(r"<hr[^>]*>", fragment) if (text := html_to_text(part))]


# ---------------------------------------------------------------------------
# India Code search
# ---------------------------------------------------------------------------
def _meta(item: dict, key: str) -> str | None:
    values = item.get("metadata", {}).get(key) or []
    return values[0].get("value") if values else None


def _search(client: httpx.Client, query: str, size: int = 50) -> list[dict]:
    """Items matching `query`, in India Code's relevance order (at most `size`, max 100)."""
    return _search_page(client, {"query": query, "dsoType": "ITEM", "size": size})[0]


def search_all(client: httpx.Client, query: str) -> list[dict]:
    """Every item matching `query`, page by page, or an error if India Code's own count
    is not reached. Without a fixed order its pages repeat some items and miss others."""
    items: dict[str, dict] = {}
    page, total = 0, None
    while total is None or page * 100 < total:
        found, total = _search_page(client, {"query": query, "dsoType": "ITEM", "size": 100, "page": page,
                                             "sort": "dc.title,ASC"})
        items.update((i["uuid"], i) for i in found if i.get("uuid"))
        page += 1
    if len(items) != total:
        raise _LookupFailed("malformed_response", f"India Code says there are {total} records but gave {len(items)}.")
    return list(items.values())


def _search_page(client: httpx.Client, params: dict) -> tuple[list[dict], int]:
    response = client.get(SEARCH_URL, params=params)
    response.raise_for_status()
    try:
        result = response.json()["_embedded"]["searchResult"]
        objects = result["_embedded"]["objects"]
        return [obj["_embedded"]["indexableObject"] for obj in objects], result.get("page", {}).get("totalElements", len(objects))
    except (ValueError, KeyError, TypeError) as e:
        raise _LookupFailed(
            "malformed_response", f"India Code search returned an unexpected structure ({e.__class__.__name__})."
        ) from e


def _normalise_act(name: str) -> str:
    name = re.sub(r"[^a-z0-9 ]", " ", name.lower())
    name = re.sub(r"^the ", "", re.sub(r"\s+", " ", name).strip())
    return name


def _without_year(name: str) -> str:
    return re.sub(r"\s*\b(1[6-9]|20)\d{2}\b\s*$", "", name).strip()


def _escape_phrase(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def find_act(client: httpx.Client, act_name: str) -> tuple[dict, list[str]]:
    """Return the unique central Act item matching act_name, plus any limitations."""
    phrase = _escape_phrase(_without_year(_normalise_act(act_name)))
    items = _search(
        client,
        f'dc.identifier.collection:ACT AND dc.identifier.state_name:CENTRAL AND dc.title:"{phrase}"',
    )
    # The search also returns ACT_AMENDMENT records: amending Acts, filed under the act_id
    # of the Act they amend. Taking one would fetch another Act's sections.
    items = [i for i in items if _meta(i, "dc.identifier.collection") == "ACT"]
    wanted = _normalise_act(act_name)
    exact = [i for i in items if _normalise_act(_meta(i, "dc.title") or "") == wanted]
    if len(exact) == 1:
        return exact[0], []

    if not exact and _without_year(wanted) == wanted:  # user gave no year
        same_name = [
            i for i in items if _without_year(_normalise_act(_meta(i, "dc.title") or "")) == wanted
        ]
        if len(same_name) == 1:
            title = _meta(same_name[0], "dc.title")
            return same_name[0], [f"No year was given; matched the only central Act named '{title}'."]
        exact = same_name

    if len(exact) > 1:
        titles = sorted({_meta(i, "dc.title") or "?" for i in exact})
        raise _LookupFailed("ambiguous", f"Several central Acts match '{act_name}': {titles}. Specify the year.")

    nearby = sorted({_meta(i, "dc.title") or "?" for i in items})[:5]
    hint = f" Similar titles on India Code: {nearby}." if nearby else ""
    raise _LookupFailed("act_not_found", f"No central Act titled '{act_name}' was found on India Code.{hint}")


def find_section(client: httpx.Client, act_id: str, section_base: str) -> dict:
    items = _search(
        client,
        f"dc.identifier.collection:SECTION AND dc.identifier.act_id:{act_id} "
        f"AND dc.identifier.section_number:{section_base}",
    )
    # Search is tokenised; keep only exact metadata matches.
    matches = [
        i for i in items
        if (_meta(i, "dc.identifier.act_id") == act_id)
        and (_meta(i, "dc.identifier.section_number") or "").upper() == section_base
    ]
    if not matches:
        raise _LookupFailed(
            "section_not_found", f"India Code has no section {section_base} for this Act.",
            source_identified=True,
        )
    if len(matches) > 1:
        raise _LookupFailed(
            "ambiguous", f"India Code has {len(matches)} records for section {section_base}; refusing to guess.",
            source_identified=True,
        )
    return matches[0]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def _new_client() -> httpx.Client:
    return httpx.Client(
        timeout=TIMEOUT_SECONDS, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    )


def retrieve_statute(
    act_name: str, section: str, client: httpx.Client | None = None
) -> StatuteRetrievalResult:
    """Fetch one section. Never raises for expected failures; returns a status instead."""
    try:
        request = StatuteRetrievalInput(act_name=act_name, section=section)
    except ValidationError as e:
        reasons = "; ".join(err["msg"] for err in e.errors())
        return StatuteRetrievalResult(
            requested_act=act_name, requested_section=section, retrieval_status="invalid_input",
            source_identified=False, message=f"Invalid input: {reasons}",
        )

    def failure(status: str, message: str, identified: bool = False) -> StatuteRetrievalResult:
        return StatuteRetrievalResult(
            requested_act=request.act_name, requested_section=request.section,
            retrieval_status=status, source_identified=identified, message=message,
        )

    owns_client = client is None
    client = client or _new_client()
    try:
        act_item, limitations = find_act(client, request.act_name)
        act_id = _meta(act_item, "dc.identifier.act_id")
        if not act_id:
            return failure("malformed_response", "India Code's Act record has no act_id.", identified=True)

        section_item = find_section(client, act_id, request.section_base)
        raw_text = _meta(section_item, "dc.identifier.section_page_note") or ""
        text = html_to_text(raw_text)
        if not text:
            return failure(
                "malformed_response",
                f"India Code's record for section {request.section_base} contains no text.",
                identified=True,
            )
        if not section_item.get("uuid"):
            return failure(
                "malformed_response",
                "India Code's section record has no id, so its source URL cannot be preserved.",
                identified=True,
            )
    except _LookupFailed as e:
        return failure(e.status, e.message, e.source_identified)
    except httpx.HTTPStatusError as e:
        return failure("source_unavailable", f"India Code returned HTTP {e.response.status_code}.")
    except httpx.TransportError as e:  # DNS failure, refused connection, timeout, ...
        return failure("source_unavailable", f"Could not reach India Code ({e.__class__.__name__}).")
    finally:
        if owns_client:
            client.close()

    if request.subsection:
        limitations.append(
            f"India Code stores whole sections: all of section {request.section_base} is "
            f"returned, not only subsection {request.subsection}."
        )
    if (_meta(section_item, "dc.identifier.repealed") or "").lower() == "true":
        limitations.append("India Code marks this section as repealed.")
    if "^" in text:
        limitations.append("^n markers show amended text; see footnotes for the amending Acts.")

    ministry = _meta(section_item, "dc.identifier.ministry_name")
    department = _meta(section_item, "dc.identifier.department_name")
    handle = section_item.get("handle")
    return StatuteRetrievalResult(
        requested_act=request.act_name,
        requested_section=request.section,
        retrieval_status="retrieved",
        source_identified=True,
        message=f"Retrieved section {request.section_base} from India Code.",
        act_name=_meta(section_item, "dc.identifier.act_name") or _meta(act_item, "dc.title"),
        act_id=act_id,
        section_number=_meta(section_item, "dc.identifier.section_number"),
        section_title=_meta(section_item, "dc.title"),
        text=text,
        footnotes=split_footnotes(_meta(section_item, "dc.identifier.section_footnote") or ""),
        jurisdiction=_meta(section_item, "dc.identifier.state_name"),
        source_institution=", ".join(
            p for p in ("India Code", ministry, department) if p
        ),
        source_url=ITEM_URL.format(uuid=section_item["uuid"]),
        web_url=WEB_URL.format(handle=handle) if handle else None,
        retrieved_at=datetime.now(UTC),
        limitations=limitations + STANDARD_LIMITATIONS,
    )
