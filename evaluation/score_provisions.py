"""Compare the provisions found in a document with a list written by a person. Offline, free.

    .venv/bin/python -m scripts.find_provisions lease.pdf --classify --json found.json
    .venv/bin/python evaluation/score_provisions.py found.json expected.json

Write expected.json from the document itself, BEFORE looking at what the program found:

    {"every_provision_listed": true,
     "provisions": [{"number": "4", "starts": "TERMINATION", "parent": null, "categories": ["termination"]},
                    {"number": "4.1", "starts": "Either party may", "parent": "4", "categories": ["termination"]}]}

number: null if it has none. parent: the number of the provision above, or the first words of an unnumbered heading or schedule.
categories (optional): any that would be right. Leave it out where people could disagree.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.provisions.categories import body  # noqa: E402
from src.schemas.provisions import Provision, ProvisionCollection  # noqa: E402


def _plain(text: str) -> str:
    return re.sub(r"\W+", " ", text or "").strip().lower()


def _is(p: Provision, number: str | None, starts: str) -> bool:
    return _plain(p.number) == _plain(number) and any(_plain(t).startswith(_plain(starts)) for t in (body(p, p.original_text), p.original_text, p.heading or ""))


def score(found: ProvisionCollection, expected: dict) -> dict:
    """Counts as (right, of), and every single difference in words."""
    wrong, matched, parents, subjects = [], {}, [0, 0], [0, 0]
    for e in expected["provisions"]:
        name = f"{e.get('number') or '-'} \"{e['starts']}\""
        p = next((p for p in found.provisions if p.provision_id not in matched and _is(p, e.get("number"), e["starts"])), None)
        if p is None:
            wrong.append(f"not found: {name}")
            continue
        matched[p.provision_id] = e
        above = found.get(p.parent_id) if p.parent_id else None
        parents[1] += 1
        if (above is None and not e.get("parent")) or (above and e.get("parent") and (_plain(above.number) == _plain(e["parent"]) or _is(above, above.number, e["parent"]))):
            parents[0] += 1
        else:
            wrong.append(f"parent of {name}: {(above.number or above.heading) if above else 'none'} instead of {e.get('parent') or 'none'}")
        if e.get("categories"):
            subjects[1] += 1
            if set(p.classification.categories) & set(e["categories"]):
                subjects[0] += 1
            else:
                wrong.append(f"subject of {name}: {', '.join(p.classification.categories) or 'not classified'} instead of {' or '.join(e['categories'])}")
    extra = [p for p in found.provisions if p.kind in ("provision", "schedule") and p.provision_id not in matched] if expected.get("every_provision_listed") else []
    wrong += [f"not expected: {p.number or '-'} \"{body(p, p.original_text)[:40]}\"" for p in extra]
    return {"found": (len(matched), len(expected["provisions"])), "extra": len(extra), "parents": tuple(parents), "subjects": tuple(subjects), "wrong": wrong}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    result = score(ProvisionCollection.model_validate_json(Path(sys.argv[1]).read_text()), json.loads(Path(sys.argv[2]).read_text()))
    for what in ("found", "parents", "subjects"):
        print(f"{what}: {result[what][0]} of {result[what][1]}")
    print(f"extra: {result['extra']}")
    print("\n".join(f"  {w}" for w in result["wrong"]))
