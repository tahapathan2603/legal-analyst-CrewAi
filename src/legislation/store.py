"""Whole Acts from India Code, kept on disk: every section, and the text of the Schedules.

One Act takes one to three requests, once a week. Without the store, each run asks for
the same sections again, one at a time.

  * An answer is saved only if it is complete: as many sections as India Code says there are.
  * If India Code does not answer and an older copy exists, the older copy is used and
    marked `stale`. Without one, StoreUnavailable is raised. Nothing is filled in.
  * The files hold public law only: never a query, never a key. Deleting the folder is safe.

A Schedule's text is what India Code extracted from its PDF. src/legislation/schedules.py
decides whether it can be split into entries.
"""

import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from src.tools.india_code import (
    BASE_URL,
    ITEM_URL,
    _LookupFailed,
    _meta,
    _new_client,
    html_to_text,
    search_all,
    split_footnotes,
)

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "india_code"
MAX_AGE = timedelta(days=7)
MAX_SCHEDULE_CHARS = 300_000
_SAFE_ACT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")  # it is part of a query and of a file name


class StoreUnavailable(RuntimeError):
    """The Act could not be loaded. Nothing may be concluded about the law from this."""


class StoredSection(BaseModel):
    number: str
    title: str
    text: str
    footnotes: list[str]
    marked_repealed: bool
    source_url: str


class StoredSchedule(BaseModel):
    title: str
    text: str | None  # None: India Code has no extracted text
    source_url: str
    pdf_url: str | None


class ActSections(BaseModel):
    act_id: str
    retrieved_at: datetime
    stale: bool = False
    sections: list[StoredSection]


class ActSchedules(BaseModel):
    act_id: str
    retrieved_at: datetime
    stale: bool = False
    schedules: list[StoredSchedule]


Saved = TypeVar("Saved", ActSections, ActSchedules)


class ActStore:
    def __init__(self, client: httpx.Client | None = None, folder: Path = CACHE_DIR, max_age: timedelta = MAX_AGE):
        self._client, self._folder, self._max_age = client, folder, max_age

    def sections(self, act_id: str) -> ActSections:
        return self._load(act_id, ActSections, self._fetch_sections)

    def schedules(self, act_id: str) -> ActSchedules:
        return self._load(act_id, ActSchedules, self._fetch_schedules)

    def _load(self, act_id: str, kind: type[Saved], fetch: Callable[[httpx.Client, str], Saved]) -> Saved:
        if not _SAFE_ACT_ID.match(act_id):
            raise StoreUnavailable("That is not an India Code act_id.")
        path = self._folder / f"{act_id}.{kind.__name__}.json"
        saved = None
        try:
            saved = kind.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError):
            pass  # not there, or not readable: fetch it again
        if saved is not None and datetime.now(UTC) - saved.retrieved_at < self._max_age:
            return saved
        client = self._client or _new_client()
        try:
            fresh = fetch(client, act_id)
        except (httpx.HTTPError, _LookupFailed, KeyError, TypeError, ValueError) as error:
            if saved is not None:
                return saved.model_copy(update={"stale": True})
            raise StoreUnavailable(f"India Code did not answer usefully ({type(error).__name__}).") from error
        finally:
            if self._client is None:
                client.close()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            part.write_text(fresh.model_dump_json(), encoding="utf-8")
            part.replace(path)  # so a stopped run never leaves half a file
        except OSError:
            pass  # not saved: fetched again next time
        return fresh

    def _fetch_sections(self, client: httpx.Client, act_id: str) -> ActSections:
        items = [i for i in search_all(client, f"dc.identifier.collection:SECTION AND dc.identifier.act_id:{act_id}")
                 if _meta(i, "dc.identifier.collection") == "SECTION" and _meta(i, "dc.identifier.act_id") == act_id]
        if not items:
            raise ValueError("no sections")
        return ActSections(act_id=act_id, retrieved_at=datetime.now(UTC), sections=sorted((StoredSection(
            number=(_meta(i, "dc.identifier.section_number") or "").upper(), title=(_meta(i, "dc.title") or "").strip(),
            text=html_to_text(_meta(i, "dc.identifier.section_page_note") or ""),
            footnotes=split_footnotes(_meta(i, "dc.identifier.section_footnote") or ""),
            marked_repealed=(_meta(i, "dc.identifier.repealed") or "").lower() == "true",
            source_url=ITEM_URL.format(uuid=i["uuid"])) for i in items), key=_in_order))

    def _fetch_schedules(self, client: httpx.Client, act_id: str) -> ActSchedules:
        items = [i for i in search_all(client, f"dc.identifier.collection:SCHEDULE AND dc.identifier.act_id:{act_id}")
                 if _meta(i, "dc.identifier.collection") == "SCHEDULE" and _meta(i, "dc.identifier.act_id") == act_id]
        return ActSchedules(act_id=act_id, retrieved_at=datetime.now(UTC),
                            schedules=[self._fetch_schedule(client, i) for i in items])

    def _fetch_schedule(self, client: httpx.Client, item: dict) -> StoredSchedule:
        url = ITEM_URL.format(uuid=item["uuid"])
        response = client.get(url, params={"embed": "bundles/bitstreams"})
        response.raise_for_status()
        files = {b["name"]: b["_embedded"]["bitstreams"]["_embedded"]["bitstreams"]
                 for b in response.json()["_embedded"]["bundles"]["_embedded"]["bundles"]}

        def content_url(bundle: str) -> str | None:  # several files: which is the Schedule is not known
            found = files.get(bundle) or []
            return f"{BASE_URL}/server/api/core/bitstreams/{found[0]['uuid']}/content" if len(found) == 1 else None

        text = None
        if text_url := content_url("TEXT"):
            response = client.get(text_url)
            response.raise_for_status()
            if len(response.text) <= MAX_SCHEDULE_CHARS:
                text = response.text
        return StoredSchedule(title=(_meta(item, "dc.title") or "Schedule").strip().rstrip("."), text=text or None,
                              source_url=url, pdf_url=content_url("ORIGINAL"))


def _in_order(section: StoredSection) -> tuple[int, str]:
    number = re.match(r"\d+", section.number)
    return (int(number.group()) if number else 10**6, section.number)
