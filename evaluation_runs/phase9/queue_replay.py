"""Before/after lookup order on the ten saved Phase 8 plans. READ-ONLY India Code
requests (discovery, title, replacement and Schedule checks); no LLM, no statute
text retrieved. Run from the project root:  .venv/bin/python evaluation_runs/phase9/queue_replay.py"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, ".")
from src.schemas.research_plan import ResearchPlan
from src.tasks.provision_discovery import discover_for_plan
from src.tasks.retrieval_queue import build_retrieval_queue
from src.tools.india_code import _new_client
from src.tools.india_code_index import IndiaCodeIndex

index = IndiaCodeIndex(_new_client())


def replay(n: int) -> str:
    data = json.load(open(f"tests/fixtures/phase8/q{n:02}.json"))
    plan = ResearchPlan.model_validate(data["plan"])
    discovery = discover_for_plan(plan, index=index)
    queue = build_retrieval_queue(plan, discovery)
    out = [f"\nq{n:02} {plan.original_query[:110]}",
           "  before: " + "; ".join(f"{o['lookup']['act_name'].removeprefix('The ')[:26]} s.{o['lookup']['section']}" for o in data["retrieval"]["outcomes"]),
           "  after:  " + "; ".join(f"{l.act_name.removeprefix('The ')[:26]} s.{l.section}" for l in queue.lookups)]
    out += [f"    title check: {t.act_name[:30]} s.{t.section}: {t.outcome} | {t.title}" for t in discovery.suggested_titles]
    out += [f"    replacement: {r.old_act} -> {r.new_act} (s. {r.repeal_section})" for r in discovery.replacements]
    out += [f"    skipped: {k.act_name[:34]} s.{k.section}: {k.reason}" for k in queue.skipped]
    out += [f"    ERROR {e}" for e in discovery.index_errors]
    return "\n".join(out)


with ThreadPoolExecutor(3) as pool:  # three requests at a time: polite to a public server
    print("\n".join(pool.map(replay, range(1, 11))))
