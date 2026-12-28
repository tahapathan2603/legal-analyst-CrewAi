"""Ask India Code: the search request, its paging, and HTML turned into plain text.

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

src/legislation/ builds on this: the list of Acts (registry.py) and whole Acts (store.py).
"""

import re
from html.parser import HTMLParser

import httpx

BASE_URL = "https://indiacode.gov.in"
SEARCH_URL = f"{BASE_URL}/server/api/discover/search/objects"
ITEM_URL = f"{BASE_URL}/server/api/core/items/{{uuid}}"
USER_AGENT = "legal-intelligence-ai/0.1 (research prototype)"
TIMEOUT_SECONDS = 20.0

STANDARD_LIMITATIONS = [
    "Retrieved from India Code but not legally verified: not cross-checked against "
    "the Gazette or any other official copy.",
    "India Code publishes the current consolidated text; it may lag recent "
    "amendments and does not show the version in force on a past date.",
]


class _LookupFailed(Exception):
    """India Code answered, but not in a way that can be used."""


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
        raise _LookupFailed(f"India Code says there are {total} records but gave {len(items)}.")
    return list(items.values())


def _search_page(client: httpx.Client, params: dict) -> tuple[list[dict], int]:
    response = client.get(SEARCH_URL, params=params)
    response.raise_for_status()
    try:
        result = response.json()["_embedded"]["searchResult"]
        objects = result["_embedded"]["objects"]
        return [obj["_embedded"]["indexableObject"] for obj in objects], result.get("page", {}).get("totalElements", len(objects))
    except (ValueError, KeyError, TypeError) as e:
        raise _LookupFailed(f"India Code search returned an unexpected structure ({e.__class__.__name__}).") from e


def _normalise_act(name: str) -> str:
    name = re.sub(r"[^a-z0-9 ]", " ", name.lower())
    name = re.sub(r"^the ", "", re.sub(r"\s+", " ", name).strip())
    return name


def _without_year(name: str) -> str:
    return re.sub(r"\s*\b(1[6-9]|20)\d{2}\b\s*$", "", name).strip()


def _escape_phrase(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _new_client() -> httpx.Client:
    return httpx.Client(
        timeout=TIMEOUT_SECONDS, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    )
