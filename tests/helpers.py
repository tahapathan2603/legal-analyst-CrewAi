"""Shared helpers: write an answer as statements and quotes, send it as passage ids.

Tests read best when a finding names its Act, section and quote. The model now
returns passage ids, so to_answer() finds the passage(s) holding each quote. A quote
that stands in no passage becomes an id that does not exist: the only way left for
a model to "invent" evidence.
"""

import json
import re

from src.guardrails.research_findings import RecordedLookup, _normalise, lookup_key

UNKNOWN_ID = "E999"


def ids_for(evidence: list[RecordedLookup], act: str, section: str, quote: str) -> list[str]:
    wanted = _normalise(quote)
    for lookup in evidence:
        if lookup_key(act, section) not in lookup.names:
            continue
        # A quote may run over several passages: take every passage that overlaps it.
        hits = [p.evidence_id for p in lookup.passages if p.evidence_id and wanted in _normalise(p.text)]
        if hits:
            return hits[:1]
        inside = [p.evidence_id for p in lookup.passages if p.evidence_id and _normalise(p.text) in wanted]
        if inside and any(wanted in _normalise(run) for run in lookup.runs):
            return inside
    return [UNKNOWN_ID]


def to_answer(data: dict, evidence: list[RecordedLookup]) -> dict:
    """An old-style findings dict as the JSON the model returns today."""
    return {"question_results": [
        {
            "question_id": q["question_id"], "status": q["status"],
            "findings": [{"statement": f["statement"],
                          "evidence_ids": ids_for(evidence, f["act_name"], f["section"], f["supporting_excerpt"])}
                         for f in q["findings"]],
            "gap_type": q.get("gap_type", "none" if q["status"] == "answered" else "not_in_text_shown"),
            "gap": q.get("unanswered_reason"),
        } for q in data["question_results"]]}


def prompt_evidence(prompt: str) -> list[RecordedLookup]:
    """The numbered passages as they stand in a prompt (what a model would see)."""
    from types import SimpleNamespace
    from src.guardrails.research_findings import Passage

    material = prompt.split("RETRIEVED TEXT:")[-1].split("\n\nNOT RETRIEVED")[0].split("\n\nRules:")[0]
    lookups = []
    for block in re.split(r"\n\n(?=SECTION \d+: )", material.strip()):
        m = re.match(r"SECTION \d+: (.+?), s\. ([\w()-]+)", block)
        if not m:
            continue
        body = block.split("\n", 1)[1]
        passages = tuple(Passage(i, "", t.split("\n[not shown:")[0].strip())
                         for i, t in re.findall(r"\[(E\d+)\] (.*?)(?=\n\[E\d+\]|\Z)", body, re.DOTALL))
        text = "\n".join(p.text for p in passages)
        lookups.append(SimpleNamespace(names=frozenset({lookup_key(m[1], m[2])}), passages=passages, runs=(text,)))
    return lookups


def scripted_answer(data: dict):
    """A ScriptedLLM reply: `data` (statements with quotes) as the model would send it,
    citing the passage ids of the prompt it is given."""
    return lambda prompt: "Thought: done.\nFinal Answer: " + json.dumps(to_answer(data, prompt_evidence(prompt)))
