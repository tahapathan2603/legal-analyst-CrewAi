"""Small questions to India Code that cost one request and save a wasted lookup.

  section_titles   what are sections 12, 14 and 15 of this Act actually about?
                   (Phase 8: nearly every Consumer Protection Act number the analyst
                   recalled was from the repealed 1986 Act.)
  replacements     which central Act says it repeals this one? Read from the "Repeal
                   and savings" sections of the Acts themselves, never from memory.
  schedules        which of these Acts have a Schedule? India Code lists them, but the
                   records hold no text, so the report can only say they exist.

No LLM. Read-only. A failed request is an IndexUnavailable, which callers record and
carry on without: these answers improve the order of lookups, they are never evidence.
"""

import re

import httpx

from src.schemas.discovery import ActReplacement, ScheduleNotice
from src.tools.india_code import (
    ITEM_URL,
    _escape_phrase,
    _LookupFailed,
    _meta,
    _new_client,
    _normalise_act,
    _search,
    _without_year,
    html_to_text,
)
from src.tools.india_code_discovery import _SAFE_ACT_ID

_SAFE_SECTION = re.compile(r"^\d+[A-Z]{0,3}$")
YEAR_WITHIN_CHARS = 25  # "the Industrial Disputes Act, 1947 (14 of 1947)"


class IndexUnavailable(RuntimeError):
    """India Code did not answer usefully. Nothing may be concluded from it."""


def names_as_repealed(text: str, act_name: str) -> bool:
    """Does the opening of a "Repeal and savings" section list this Act as repealed?

    Only the operative opening counts: before sub-section (2) and before any
    "Notwithstanding". Later parts mention old Acts for other reasons (Competition
    Act s. 66 and ANRF Act s. 27 name Acts they do not repeal). The Act itself must be
    listed: "section 281A of the Income-tax Act, 1961" (Benami Act s. 56) repeals one
    section of it, so a name straight after "of the" or "in the" does not count."""
    opening = re.split(r"\(2\)|\bnotwithstanding\b", text, maxsplit=1, flags=re.IGNORECASE)[0]
    if not re.search(r"\brepeal", opening, re.IGNORECASE):
        return False
    wanted = _normalise_act(act_name)
    name = r"\W+".join(re.escape(w) for w in _without_year(wanted).split())
    year = re.search(r"\b(?:1[6-9]|20)\d{2}\b\s*$", wanted)
    pattern = rf"\b{name}\b" + (rf".{{0,{YEAR_WITHIN_CHARS}}}?\b{year.group().strip()}\b" if year else "")
    return any(not re.search(r"\b(?:of|in|under|to)\s+(?:the\s+)?$", opening[:m.start()], re.IGNORECASE)
               for m in re.finditer(pattern, opening, re.IGNORECASE | re.DOTALL))


class IndiaCodeIndex:
    def __init__(self, client: httpx.Client | None = None):
        self._client = client

    def _items(self, query: str, size: int = 50) -> list[dict]:
        client = self._client or _new_client()
        try:
            return _search(client, query, size)
        except (httpx.HTTPError, _LookupFailed) as error:
            raise IndexUnavailable(f"India Code did not answer ({type(error).__name__}).") from error
        finally:
            if self._client is None:
                client.close()

    def section_titles(self, act_id: str, sections: list[str]) -> dict[str, str]:
        """{section number: official title}, for those the Act has."""
        wanted = [s for s in dict.fromkeys(s.upper() for s in sections) if _SAFE_SECTION.match(s)]
        if not wanted or not _SAFE_ACT_ID.match(act_id):
            return {}
        items = self._items(f"dc.identifier.collection:SECTION AND dc.identifier.act_id:{act_id} "
                            f"AND dc.identifier.section_number:({' OR '.join(wanted)})")
        titles = {}
        for item in items:
            number = (_meta(item, "dc.identifier.section_number") or "").upper()
            if _meta(item, "dc.identifier.act_id") == act_id and number in wanted:
                titles[number] = _meta(item, "dc.title") or ""
        return titles

    def replacements(self, act_name: str) -> list[ActReplacement]:
        """The central Acts whose repeal section lists `act_name`. None, one or several:
        the caller must not choose between several."""
        phrase = _escape_phrase(_without_year(_normalise_act(act_name)))
        if not phrase:
            return []
        items = self._items("dc.identifier.collection:SECTION AND dc.identifier.state_name:CENTRAL "
                            f'AND dc.title:repeal* AND dc.identifier.section_page_note:"{phrase}"')
        found: dict[str, ActReplacement] = {}
        for item in items:
            text = html_to_text(_meta(item, "dc.identifier.section_page_note") or "")
            name, act_id = _meta(item, "dc.identifier.act_name"), _meta(item, "dc.identifier.act_id")
            number = _meta(item, "dc.identifier.section_number")
            if not (name and act_id and number and item.get("uuid")) or not names_as_repealed(text, act_name):
                continue
            if _normalise_act(name) != _normalise_act(act_name):
                found.setdefault(act_id, ActReplacement(
                    old_act=act_name, new_act=name.strip().rstrip("."), new_act_id=act_id, repeal_section=number,
                    source_url=ITEM_URL.format(uuid=item["uuid"])))
        return list(found.values())

    def schedules(self, act_ids: list[str]) -> list[ScheduleNotice]:
        ids = [i for i in dict.fromkeys(act_ids) if _SAFE_ACT_ID.match(i)]
        if not ids:
            return []
        items = self._items(f"dc.identifier.collection:SCHEDULE AND dc.identifier.act_id:({' OR '.join(ids)})")
        return [ScheduleNotice(act_name=(_meta(i, "dc.identifier.act_name") or "").strip().rstrip("."),
                               act_id=_meta(i, "dc.identifier.act_id"), title=_meta(i, "dc.title") or "Schedule",
                               source_url=ITEM_URL.format(uuid=i["uuid"]))
                for i in items if _meta(i, "dc.identifier.act_id") in ids and i.get("uuid")]
