"""Score saved research runs against the expected answers in evaluation/cases/. Offline, no LLM.

    .venv/bin/python -m evaluation.score evaluation_runs/phase8_ten_query evaluation_runs/phase9_live
    .venv/bin/python -m evaluation.score <folder> --save report.md

Reads every qNN/attemptN/state.json (and run.json, if there) below each folder.

What is scored, by code:
  fact decision   did the run stop to ask, or go ahead, as expected?
  Acts            were the expected Acts found on India Code?
  core sections   were the sections the answer needs retrieved, and was their text shown to the model?
  useful lookups  of the sections retrieved, how many are core or acceptable?
  quotes          does every quoted passage stand in the retrieved text?
What is not: whether a statement is right in law. The must_say and must_not_say lists
in each case are for a person to mark.

The expected answers are PROVISIONAL until a qualified person has reviewed them
(review_status in each case file), and so is every score made with them.
"""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel

from src.guardrails.research_findings import _normalise, lookup_key
from src.schemas.statute import StatuteRetrievalInput

CASES = Path(__file__).parent / "cases"
API_FAILURES = {"quota_exhausted", "rate_limited", "request_too_large", "server_error", "timeout", "network"}


class ExpectedAct(BaseModel):
    act: str
    expected: bool  # False: reasonable to look at, not needed
    core: list[str]  # the answer needs these sections
    acceptable: list[str]  # relevant, not needed
    schedule: str | None = None  # what is needed from the Act's Schedule
    schedule_entries: list[str] = []  # the entry (any one of them) that holds it


class Case(BaseModel):
    id: str
    category: str
    query: str
    review_status: str
    reviewed_by: str | None
    fact_decision: str  # proceed | clarify
    acts: list[ExpectedAct]
    must_say: list[str]
    must_not_say: list[str]


class Score(BaseModel):
    run: str
    status: str
    fact_expected: str
    fact_actual: str | None  # None: the run failed before deciding
    acts_expected: list[str]
    acts_found: list[str]
    core: list[str]
    core_retrieved: list[str]
    core_shown: list[str]
    retrieved: int
    useful: int
    schedules_needed: list[str]
    schedules_found: list[str]
    quotes: int
    quotes_exact: int
    findings: int
    questions_answered: int
    questions: int
    calls: int | None
    tokens: int | None
    seconds: float | None


def load_cases() -> dict[str, Case]:
    return {c.id: c for c in (Case.model_validate_json(p.read_text()) for p in sorted(CASES.glob("*.json")))}


def _act(name: str) -> str:
    return lookup_key(name, None)[0]


def _section(act: str, section: str) -> tuple[str, str]:
    try:
        section = StatuteRetrievalInput(act_name="x", section=section).section_base
    except ValueError:
        pass
    return _act(act), section.upper()


def section_scores(case: Case, sections: Iterable[tuple[str, str]]) -> tuple[list[str], int, int]:
    """(core sections among `sections`, how many are useful, how many there are)."""
    got = {_section(act, section) for act, section in sections}
    core = {_section(a.act, s): f"{a.act} s.{s}" for a in case.acts for s in a.core}
    useful = set(core) | {_section(a.act, s) for a in case.acts for s in a.acceptable}
    return [label for key, label in core.items() if key in got], len(got & useful), len(got)


def _status(state: dict, run: dict) -> str:
    if state["status"] in ("completed", "needs_clarification"):
        return state["status"]
    if state["status"] != "failed":
        return "stopped (hung)"
    kind = (state.get("failure") or {}).get("kind")
    if kind is None:  # runs saved before Phase 9: the last answer the model provider gave
        last = next((g.get("status") for g in reversed(run.get("groq_requests") or [])), None)
        return "failed: provider" if last in (413, 429) else "failed: findings rejected"
    return "failed: provider" if kind in API_FAILURES else f"failed: {kind}"


def score_run(name: str, state: dict, run: dict, case: Case) -> Score:
    outcomes = (state.get("retrieval") or {}).get("outcomes") or []
    results = [o["result"] for o in outcomes if o.get("result") and o["result"]["retrieval_status"] == "retrieved"]
    entries = {_section(r["act_name"], r["section_number"]) for r in results if r.get("source_type") == "schedule"}
    leads = (state.get("discovery") or {}).get("leads") or []
    found = {_act(r["act_name"]) for r in results} | {
        _act(l["result"]["act_name"]) for l in leads if l.get("result") and l["result"].get("act_id")}
    expected = [a.act for a in case.acts if a.expected]
    core_got, useful, total = section_scores(case, [
        (r["act_name"], r["section_number"]) for r in results if r.get("source_type") != "schedule"])
    shown = [(e["act_name"], e["section"]) for d in (state.get("findings_diagnostics") or [])[-1:]
             for e in d["evidence"] if (e.get("shown_chars") or 0) > 0]

    texts = {_section(r["act_name"], r["section_number"]): _normalise(r["text"]) for r in results}
    questions = (state.get("findings") or {}).get("question_results") or []
    findings = [f for q in questions for f in q["findings"]]
    quotes = [(p["act_name"], p["section"], p["text"]) for f in findings for p in f.get("further_passages") or []]
    quotes += [(f["act_name"], f["section"], f["supporting_excerpt"]) for f in findings]
    groq = run.get("groq_requests")
    return Score(
        run=name, status=_status(state, run),
        fact_expected=case.fact_decision,
        fact_actual="clarify" if state["status"] == "needs_clarification" else "proceed" if state.get("plan") else None,
        acts_expected=expected, acts_found=[a for a in expected if _act(a) in found],
        core=[f"{a.act} s.{s}" for a in case.acts for s in a.core], core_retrieved=core_got,
        core_shown=section_scores(case, shown)[0], retrieved=total, useful=useful,
        schedules_needed=[f"{a.act}: {a.schedule}" for a in case.acts if a.schedule],
        schedules_found=[f"{a.act}: {a.schedule}" for a in case.acts if a.schedule and any(
            _section(a.act, e) in entries for e in a.schedule_entries)],
        quotes=len(quotes), quotes_exact=sum(_normalise(t) in texts.get(_section(a, s), "") for a, s, t in quotes),
        findings=len(findings), questions_answered=sum(bool(q["findings"]) for q in questions),
        questions=len((state.get("plan") or {}).get("research_questions") or []),
        calls=len(groq) if groq is not None else None,
        tokens=sum(g.get("total_tokens") or 0 for g in groq) if groq is not None else None,
        seconds=run.get("total_seconds"),
    )


def score_folder(folder: Path, cases: dict[str, Case]) -> list[Score]:
    scores = []
    for path in sorted(folder.glob("q*/attempt*/state.json")):
        case = cases.get(path.parts[-3])
        if case is not None:
            run = path.with_name("run.json")
            scores.append(score_run("/".join(path.parts[-3:-1]), json.loads(path.read_text()),
                                    json.loads(run.read_text()) if run.exists() else {}, case))
    return scores


def _of(part: int, whole: int) -> str:
    return f"{part}/{whole}" if whole else "-"


def _share(part: int, whole: int) -> str:
    return f"{part} of {whole} ({100 * part / whole:.0f}%)" if whole else "none"


def report(title: str, scores: list[Score]) -> str:
    rows = ["| Run | Status | Facts | Acts | Core retrieved | Core shown | Useful lookups | Quotes exact | Questions with findings | Calls | Tokens | Seconds |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in scores:
        facts = "not reached" if s.fact_actual is None else (
            "right" if s.fact_actual == s.fact_expected else f"wrong: should {s.fact_expected}")
        rows.append("| " + " | ".join(str(c) for c in (
            s.run, s.status, facts, _of(len(s.acts_found), len(s.acts_expected)), _of(len(s.core_retrieved), len(s.core)),
            _of(len(s.core_shown), len(s.core)), _of(s.useful, s.retrieved), _of(s.quotes_exact, s.quotes),
            _of(s.questions_answered, s.questions), "-" if s.calls is None else s.calls,
            "-" if s.tokens is None else s.tokens, "-" if s.seconds is None else s.seconds)) + " |")
    decided = [s for s in scores if s.fact_actual is not None]
    n = lambda f: sum(f(s) for s in scores)  # noqa: E731
    missed = {}
    for s in scores:
        for c in s.core:
            if c not in s.core_retrieved:
                missed.setdefault(c, []).append(s.run)
    return "\n".join([
        f"## {title}", "", *rows, "",
        f"- Finished: {_share(sum(s.status in ('completed', 'needs_clarification') for s in scores), len(scores))}",
        f"- Fact decision right: {_share(sum(s.fact_actual == s.fact_expected for s in decided), len(decided))}",
        f"- Expected Acts found: {_share(n(lambda s: len(s.acts_found)), n(lambda s: len(s.acts_expected)))}",
        f"- Core sections retrieved: {_share(n(lambda s: len(s.core_retrieved)), n(lambda s: len(s.core)))}",
        f"- Core sections shown to the model: {_share(n(lambda s: len(s.core_shown)), n(lambda s: len(s.core)))}",
        f"- Lookups that were useful: {_share(n(lambda s: s.useful), n(lambda s: s.retrieved))}",
        f"- Quotes exact: {_share(n(lambda s: s.quotes_exact), n(lambda s: s.quotes))}",
        f"- Needed Schedule entries found: {_share(n(lambda s: len(s.schedules_found)), n(lambda s: len(s.schedules_needed)))}",
        "- Core sections missed: " + ("; ".join(f"{c} ({', '.join(r)})" for c, r in missed.items()) or "none"), ""])


def main(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description="Score saved runs against evaluation/cases.")
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--save", type=Path, help="also write the report to this file")
    args = parser.parse_args(argv)
    cases = load_cases()
    unreviewed = [c.id for c in cases.values() if c.review_status != "reviewed"]
    text = "# Research quality scores\n\n"
    if unreviewed:
        text += (f"**Provisional.** The expected answers of {len(unreviewed)} of {len(cases)} cases have not been "
                 "reviewed by a qualified person. Whether findings are right in law is not scored.\n\n")
    text += "\n".join(report(str(f), score_folder(f, cases)) for f in args.folders)
    if args.save:
        args.save.write_text(text)
    return text


if __name__ == "__main__":
    print(main())
