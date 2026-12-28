"""Phase 10.4: does the run stop for vague queries, and only for those?

    .venv/bin/python -m evaluation.check_facts --ask run1   # LIVE: one analyst request per query
    .venv/bin/python -m evaluation.check_facts              # score what is saved, offline

The ten queries and evaluation/fact_cases.json. The analyst's whole plan is saved, so a change
to the rule can be scored again without asking the model. Saved plans are never overwritten.
"""

import argparse
import contextlib
import io
import json
import os
import time
from pathlib import Path

from evaluation.score import load_cases
from src.agents.query_analyst import create_query_analyst
from src.config.llm import get_llm
from src.config.llm_errors import LLMCallBudget, LLMStopped
from src.config.settings import get_settings
from src.schemas.research_plan import KeyFacts, ResearchPlan
from src.tasks.fact_check import decide_facts, telling_words
from src.tasks.query_analysis import create_query_analysis_task

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "evaluation" / "fact_cases.json"
PACE_SECONDS = 40  # Groq's free tier: 8,000 tokens a minute, about 5,100 a query
RUNS = ROOT / "evaluation_runs" / "phase10_facts"
WORDS_NEEDED = 3  # the baseline: enough if the query has this many telling words. Fitted to these very queries.


def queries() -> dict[str, tuple[str, bool]]:
    """id -> (query, should research go ahead?)"""
    ten = {c.id: (c.query, c.fact_decision == "proceed") for c in load_cases().values()}
    return ten | {c["id"]: (c["query"], c["expected"] == "research") for c in json.loads(CASES.read_text())["cases"]}


def ask(run: Path, case_id: str, query: str) -> str:
    llm, calls = get_llm(), LLMCallBudget()
    task = create_query_analysis_task(create_query_analyst(llm=llm))
    task.interpolate_inputs_and_add_conversation_history({"query": query})
    try:
        plan = calls.run("analyse_query", task.execute_sync).pydantic
    except LLMStopped as stopped:
        return f"{case_id} failed: {stopped.failure.kind}: {stopped.failure.message[:300]}"
    usage = llm.get_token_usage_summary()
    (run / f"{case_id}.json").write_text(json.dumps({
        "provider": get_settings().provider, "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
        "requests": usage.successful_requests, "outcomes": [c.outcome for c in calls.calls],
        "plan": plan.model_copy(update={"original_query": query}).model_dump()}, indent=1, ensure_ascii=False) + "\n")
    return f"{case_id} ok"


def report(run: Path) -> str:
    rows, right, baseline, tokens, n = [], 0, 0, 0, 0
    for case_id, (query, proceed) in queries().items():
        if not (run / f"{case_id}.json").exists():
            continue
        saved = json.loads((run / f"{case_id}.json").read_text())
        plan = ResearchPlan.model_validate(saved["plan"])
        decision = decide_facts(plan)
        n, right, baseline = n + 1, right + (decision.enough == proceed), baseline + (
            (len(telling_words(query, query)) >= WORDS_NEEDED) == proceed)
        tokens += saved["prompt_tokens"] + saved["completion_tokens"]
        facts: KeyFacts = plan.key_facts
        rows.append(f"| {case_id} | {query[:70]} | {facts.relationship or '-'} | {facts.event or '-'} | {facts.topic or '-'} | "
                    f"{'research' if decision.enough else 'ask'} | {'' if decision.enough == proceed else '**wrong**'} |")
    return "\n".join([f"## {run.name}: {right} of {n} right (counting words alone: {baseline} of {n}); {tokens} tokens", "",
                      "| Case | Query | Connection quoted | Event quoted | Topic quoted | Decision | |", "|---|---|---|---|---|---|---|", *rows, ""])


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the decision whether there are enough facts.")
    parser.add_argument("--ask", metavar="NAME", help="LIVE: ask the analyst and save its plans under this name")
    parser.add_argument("--only", help="comma-separated case ids")
    args = parser.parse_args()
    if args.ask:
        os.environ.setdefault("LLM_CACHE", "off")  # a live test must not be a replay
        run = RUNS / args.ask
        run.mkdir(parents=True, exist_ok=True)
        todo = {k: q for k, (q, _) in queries().items()
                if not (run / f"{k}.json").exists() and (not args.only or k in args.only.split(","))}
        done = []
        for item in todo.items():
            if done and get_settings().provider == "groq":
                time.sleep(PACE_SECONDS)
            # one at a time: OpenRouter refuses parallel requests on a low balance
            with contextlib.redirect_stdout(io.StringIO()):  # CrewAI prints a lot
                done.append(ask(run, *item))
            if not done[-1].endswith(" ok"):
                break
        print("\n".join(line for line in done if not line.endswith(" ok")) or "none failed", f"({len(done)} of {len(todo)} asked)")
    for run in sorted(p for p in RUNS.glob("*") if p.is_dir()):
        print(report(run))


if __name__ == "__main__":
    main()
