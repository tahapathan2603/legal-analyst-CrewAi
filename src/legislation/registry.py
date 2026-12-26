"""The list of central Acts on India Code: official title -> act_id.

A saved copy (central_acts.json) is used, so matching a name costs no request and
works offline. Rebuild it when India Code has new Acts:

    .venv/bin/python -m src.legislation.registry

Only records whose collection is exactly ACT are Acts. India Code's search for ACT also
returns ACT_AMENDMENT records: amending Acts, filed under the act_id of the Act they
amend ("Finance Act, 2008" carries the id of the Unit Trust of India Act). They are kept
apart, so an amending Act's name can never lead to another Act's sections.
"""

import json
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import httpx
from pydantic import BaseModel

from src.tools.india_code import _meta, _new_client, search_all

SAVED = Path(__file__).with_name("central_acts.json")
QUERY = "dc.identifier.collection:ACT AND dc.identifier.state_name:CENTRAL"


class ActRecord(BaseModel):
    title: str
    act_id: str


class AmendingAct(BaseModel):
    title: str
    amends: str  # the Act it is filed under


class Registry(BaseModel):
    built_at: datetime
    acts: list[ActRecord]
    amending: list[AmendingAct]


def build_registry(client: httpx.Client) -> Registry:
    items = search_all(client, QUERY)
    acts, amending = [], []
    for item in items:
        title, act_id = (_meta(item, "dc.title") or "").strip(), _meta(item, "dc.identifier.act_id")
        kind = _meta(item, "dc.identifier.collection")
        if kind == "ACT" and title and act_id:
            acts.append(ActRecord(title=title, act_id=act_id))
        elif kind == "ACT_AMENDMENT" and title:
            amending.append(AmendingAct(title=title, amends=(_meta(item, "dc.identifier.act_name") or "").strip()))
    if len({a.act_id for a in acts}) != len(acts):
        raise ValueError("Two Acts share an act_id, so a name could lead to the wrong Act. The list was not saved.")
    return Registry(built_at=datetime.now(UTC), acts=acts, amending=amending)


@cache
def saved_registry() -> Registry:
    return Registry.model_validate_json(SAVED.read_text(encoding="utf-8"))


if __name__ == "__main__":
    with _new_client() as http:
        registry = build_registry(http)
    SAVED.write_text(json.dumps(registry.model_dump(mode="json"), ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    print(f"Saved {len(registry.acts)} Acts and {len(registry.amending)} amending Acts to {SAVED.name}")
