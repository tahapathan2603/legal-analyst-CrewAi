"""Write ANSWERS.md: every query with the answer the program gave, straight from the saved runs. Nothing is reworded.
Usage: write_answers.py   (uses the last attempt of each query)"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = HERE.parents[1] / "evaluation" / "cases"
QUERIES = {p.stem: json.loads(p.read_text())["query"] for p in sorted(CASES.glob("q*.json"))}
STATUS = {"answered": "answered", "partially_answered": "partly answered", "unanswered": "not answered"}


def source(act: str, section: str) -> str:
    return f"{act}, {'section ' + section if section[:1].isdigit() else section}"


def quote(text: str, act: str, section: str, part: str, url: str | None = None) -> list[str]:
    name = source(act, section)
    where = f"[{name}]({url})" if url else name
    return [*("> " + line for line in text.splitlines()), ">", f"> {where}" + (f", {part}" if part else ""), ""]


def answer(state: dict) -> list[str]:
    if state["status"] == "needs_clarification":
        return ["**The program did not research this. It asked for more facts:**", "", *(f"- {q}" for q in state["clarification"]["questions"]), ""]
    if not state.get("findings"):
        return [f"**No answer: the run ended as `{state['status']}`** in step `{state.get('failed_step')}`. {(state.get('failure') or {}).get('explanation', '')}", ""]
    findings, out = state["findings"], []
    for q in findings["question_results"]:
        out += [f"### {q['question_id']}. {q['question']}", "", f"*{STATUS[q['status']]}*", ""]
        for i, f in enumerate(q["findings"], 1):
            out += [f"**{i}. {f['statement']}**", ""]
            out += quote(f["supporting_excerpt"], f["act_name"], f["section"], f["source_part"], f["source_url"])
            for p in f["further_passages"]:
                out += quote(p["text"], p["act_name"], p["section"], p["part"])
            if f.get("conditions"):
                out += ["Depends on: " + "; ".join(f["conditions"]) + ".", ""]
            out += [line for n in f["notes"] for line in (f"⚠️ {n['message']}", "")]
        if q["unanswered_reason"]:
            out += [f"**Not covered:** {q['unanswered_reason']}", ""]
        out += [line for n in q["notes"] for line in (f"⚠️ {n['message']}", "")]
    if findings["withheld"]:
        out += ["### Withheld by the checks (not findings)", ""]
        out += [f"- {w['question_id']}: {w['statement']} Reason: {' '.join(w['reasons'])}" for w in findings["withheld"]] + [""]
    read = [source(p["act_name"], p["section"]) for p in findings["provisions"] if p["retrieval_status"] == "retrieved"]
    return out + ["**Law read:** " + "; ".join(read), "", "**Limits stated in the report**", "", *(f"- {x}" for x in findings["limitations"]), ""]


def main() -> None:
    out = ["# The ten queries and the program's answers", "",
           "Live runs with `openai/gpt-oss-120b` on Groq. The text below is what the program wrote, unchanged. "
           "**It has not been checked by a lawyer and is not legal advice.** Quotes are inserted by code from India Code; "
           "the bold statements are the model's reading of them. ⚠️ marks a warning from the program's own checks.", ""]
    for case, query in QUERIES.items():
        attempts = sorted((HERE / case).glob("attempt*/state.json"), key=lambda p: int(p.parent.name[7:]))
        out += [f"## {case.upper()}", "", f"**Query:** {query}", ""]
        out += answer(json.loads(attempts[-1].read_text())) if attempts else ["Not run yet.", ""]
    (HERE / "ANSWERS.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
