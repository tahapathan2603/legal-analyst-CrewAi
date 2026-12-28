"""How long should a run wait before asking, so that it is not refused? Offline.

    .venv/bin/python evaluation_runs/phase10_requests/replay_spacing.py

Replays Pace over the requests of the saved Phase 10 runs, each with the provider's headers
saved just before it. A refusal counts as avoided if we would have waited until the moment the
provider named in it. What the provider would really have said then cannot be known.
"""

import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import src.config.llm_requests as door


def requests() -> list[tuple[dict, list[dict]]]:
    """(the exchange before it, every try of this request), for all but the first of each run."""
    found = []
    for file in sorted(p for f in ("phase10_live", "phase10_reasoning") for p in ROOT.glob(f"evaluation_runs/{f}/q*/attempt*/http.json")):
        asked = [e for e in json.loads(file.read_text()) if e.get("rate_headers")]
        before = None
        while asked:
            tries = [asked.pop(0)]
            while tries[-1]["status"] != 200 and asked:
                tries.append(asked.pop(0))
            if before:
                found.append((before, tries))
            before = tries[-1]
    return found


def replay(extra: int, items: list) -> str:
    door.EXTRA_TOKENS = extra
    waited = refusals = twice = 0
    for before, tries in items:
        now = [before["start"] + before["seconds"]]
        pace = door.Pace(clock=lambda: now[0])
        pace.note(httpx.Headers(before["rate_headers"]))
        now[0] = start = tries[0]["start"]
        wait = pace.wait_for(len(json.dumps(tries[0]["request_body"])))
        room = [t["start"] - start + float(t["rate_headers"]["retry-after"]) for t in tries if t["status"] != 200]
        left = [r for r in room if r > wait + 1]
        waited += max([wait] + [r + 1 for r in left])
        refusals += len(left)
        twice += len(left) >= 2
    return f"{extra:5} extra tokens: {refusals:2} refusals, {twice} requests refused twice, {waited:.0f} s waiting"


if __name__ == "__main__":
    items = requests()
    refused = [sum(t["status"] != 200 for t in tries) for _, tries in items]
    print(f"{len(items)} requests after the first of their run")
    print(f"as it was, no spacing: {sum(refused):2} refusals, {sum(r >= 2 for r in refused)} requests refused twice, "
          f"{sum(t[-1]['start'] - t[0]['start'] for _, t in items):.0f} s waiting")
    for extra in (0, 500, 1000, 2000, 3300):
        print(replay(extra, items))
