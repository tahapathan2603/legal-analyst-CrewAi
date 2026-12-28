"""Do the tests notice when a safety check is switched off? Offline.

For each mutation: copy the project's code to a temporary folder, switch one check
off there, run the test suite, and expect at least one failure.
    .venv/bin/python evaluation_runs/phase9/mutation_checks.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
F, R, E = "src/guardrails/research_findings.py", "src/guardrails/findings_review.py", "src/config/llm_errors.py"
S = "src/legislation/schedules.py"
Q, I = "src/tasks/retrieval_queue.py", "src/tools/india_code_index.py"
P, L = "src/tasks/section_picker.py", "src/flows/legal_research_flow.py"
K, C = "src/tasks/fact_check.py", "src/guardrails/conditions.py"
D = "src/config/llm_requests.py"
MUTATIONS = {
    "nothing changed (must pass)": (F, "", ""),
    "requests leave by another door": ("src/config/llm.py", "llm._client = llm._client.with_options(http_client=ModelClient())", "pass"),
    "saved answer used for a changed prompt": (D, 'url.encode() + b"\\n" + content', "url.encode()"),
    "cut-off answer saved": (D, 'choice["finish_reason"] == "stop" and', ""),
    "answer saved although the step failed": (E, "self._answers[key] = body  # saved only if the whole step works", "save_answers({key: body})"),
    "old answers never expire": (D, "if recent and usable", "if usable"),
    "request stored with the answer": (D, "run.answered(key, body)", "run.answered(key, body | {'request': request.content.decode()})"),
    "hidden repeats not counted": (E, "for _ in range(self._sent - 1)]", "for _ in range(0)]"),
    "limit not checked inside a step": (E, "if self.sent + self._sent >= self.max_calls:", "if False:"),
    "no spacing": (D, "if (seconds := pace.wait_for(len(request.content))) > 0:", "if (seconds := 0) > 0:"),
    "spacing without a limit": (E, "if self.waited + seconds <= self.max_wait:", "if True:"),
    "unknown passage id accepted": (R, "if unknown := [i for i in ids if i not in index]:", "ids = [i for i in ids if i in index] or list(index)[:1]\n    if unknown := []:"),
    "finding without a passage accepted": (R, "    if not ids:\n", "    ids = ids or list(index)[:1]\n    if not ids:\n"),
    "quotes not compared with the source": (F, "if not any(excerpt in _normalise(run) for run in cited.runs):", "if False:"),
    "unretrieved section may support a finding": (F, 'if cited.result.retrieval_status != "retrieved":\n        return', 'if False:\n        return'),
    "'...' in the middle of a quote ignored": (F, 'text = re.sub(r"^\\s*\\.{3,}|\\.{3,}\\s*$", " ", text)', 'text = re.sub(r"\\.{3,}", " ", text)'),
    "contradicted absence claim in a finding kept": (R, 'if found := contradiction(" ".join([answer.statement, *conditions]), lookups):', "if found := None:"),
    "contradicted absence claim in a gap kept": (R, "refused = contradiction(gap, about, evidence)", "refused = None"),
    "final evidence check skipped": ("src/tasks/legal_research.py", "if problems := find_evidence_problems(draft, plan, evidence, discovered):", "if problems := []:"),
    "invented source URL accepted": (F, "elif p.source_url != actual.source_url:", "elif False:"),
    "footnotes left out of the report": (F, "footnotes=list(shown.result.footnotes) if shown is not None else [],", ""),
    "daily quota retried": (E, "if failure.kind not in RETRYABLE or", "if failure.kind not in RETRYABLE | {'quota_exhausted'} or"),
    "error cause cycle followed forever": (E, "while current is not None and not any(current is seen for seen in chain):", "while current is not None and len(chain) < 10**7:"),
    "CrewAI's hidden retries left on": (E, "token = flag.set(True)", "token = flag.set(False)"),
    "no cap on requests": (E, "MAX_CALLS = 8", "MAX_CALLS = 600"),
    "no cap on waiting": (E, "if self.waited + wait > self.max_wait or", "if"),
    "insufficient facts ignored": ("src/flows/legal_research_flow.py", 'return "clarify" if stop else "research"', 'return "research"'),
    "partial repeal read as a replacement": (I, r're.search(r"\b(?:of|in|under|to)\s+(?:the\s+)?$", opening[:m.start()], re.IGNORECASE)', "False"),
    "later mention read as a repeal": (I, "maxsplit=1, flags=re.IGNORECASE)[0]", "maxsplit=1, flags=re.IGNORECASE) and text"),
    "one of several replacements chosen": ("src/tasks/provision_discovery.py", "if len(found) == 1 and", "if found and"),
    "wrong title no longer ranks last": (Q, 'support = {"verified": VERIFIED, "mismatch": WRONG_TITLE}.get(outcome, SUGGESTED_ONLY)', 'support = {"verified": VERIFIED}.get(outcome, SUGGESTED_ONLY)'),
    "unmatched Act left out of the report": (Q, "for name in reversed(unmatched.values()):", "for name in ():"),
    "failed name lookup stated as law": (Q, "This does not show that the Act does not exist or is not in force.", "The Act is not in force."),
    "analyst's form sent twice": ("src/tasks/query_analysis.py", "        response_model=ResearchPlan,\n", ""),
    "the word null taken as a section": ("src/schemas/research_plan.py", 'in ("", "null", "none", "n/a")', 'in ()'),
    "sections of the wrong Act counted": ("evaluation/score.py", "return _act(act), section.upper()", "return '', section.upper()"),
    "amending Act taken for the Act it amends": ("src/tools/india_code.py", 'if _meta(i, "dc.identifier.collection") == "ACT"]', "]"),
    "incomplete list from India Code accepted": ("src/tools/india_code.py", "if len(items) != total:", "if False:"),
    "close name matched": ("src/legislation/resolver.py", 'status="name_not_matched", candidates', 'status="matched" if close else "name_not_matched", act=titles[close[0]] if close else None, candidates'),
    "gap in a Schedule's numbering accepted": (S, 'elif re.match(r"\\d{1,3}\\. [A-Z]", line):', "elif False:"),
    "footnote read as law": (S, "if _FOOTNOTE.match(line):", "if False:"),
    "repeated headings read as law": (S, "if columns and (n :=", "if False and (n :="),
    "old copy not marked": ("src/legislation/store.py", 'update={"stale": True}', "update={}"),
    "Schedule not read, not reported": (Q, "for group in not_read.values():", "for group in ():"),
    "Schedule entry's origin lost": (F, 'origin = shown.result.selected_by', "pass"),
    "made-up section id accepted": (P, "if pick_id not in known or qid not in order:", "if pick_id.split('-')[0] not in {a.key for a in contents}:"),
    "section the user named not read": (P, "for i in sorted(user_explicit_leads(plan)):", "for i in ():"),
    "old Act's number used in its replacement": (P, "if act is None or lookup_key(act.plan_act, None) != lookup_key(act.name, None):", "if act is None:"),
    "one of two replacements chosen for the list": (P, "if len(found) == 1:", "if found:"),
    "sections over the limit not named": (P, "            skipped.append(SkippedLookup(act_name=p.act_name", "            [].append(SkippedLookup(act_name=p.act_name"),
    "failed choice stops the run": (L, "        except LLMStopped as stopped:\n            problem =", "        except ZeroDivisionError as stopped:\n            problem ="),
    "error while choosing stops the run": (L, "        except Exception as error:\n            problem =", "        except ZeroDivisionError as error:\n            problem ="),
    "failed choice not reported": (L, "+ self._picker_limitations()", ""),
    "unread Act not reported": (Q, "for name, why in picker.unread_acts.items() if name not in found]", "for name, why in ()]"),
    "shortened list not reported": (Q, "for title, total in picker.shortened.items()]", "for title, total in ()]"),
    "used-up day on SambaNova retried": (E, "or _day_used_up(chain) or", "or"),
    "key without a known prefix saved": (E, "for key in configured_keys():", "for key in ():"),
    "missing key falls back to Groq": ("src/config/settings.py", 'if not api_key or api_key.startswith("your_"):', "if False:"),
    "facts the user never stated accepted": (K, "and _wrote(w, written)]", "]"),
    "vague words taken for facts": (K, "if w not in _VAGUE and", "if"),
    "made-up topic accepted": (K, "if topic := _topic(facts.topic, query):", "if topic := telling_words(facts.topic, query):"),
    "who it is about taken for what happened": (K, "if len({*relationship, *event}) < 2:", "if False:"),
    "text lines shared out Act by Act": (P, "for rank, s in enumerate(rank_sections(sections, words)[:most]):", "for rank, s in [x for a in contents for x in enumerate(rank_sections(a.offered, words)[:most])]:"),
    "line chosen for one question only": (P, "asked.setdefault(id(s), []).extend(words)", "asked.setdefault(id(s), words)"),
    "title words choose the line shown": (P, "[w for w in words if w not in in_title[act.key]] or words", "words"),
    "word forms not matched": (P, "return list(dict.fromkeys(s if len(s) >= 5 else w for s, w in zip(short, words)))", "return list(words)"),
    "one condition mentioned, all taken as mentioned": (C, "if not any(mentions(s, c, text) for s in (said, *nearby)) and", "if not any(mentions(s, d, text) for s in (said, *nearby) for d in condition_clauses(text)) and"),
    "words of the rule counted for its proviso": (C, "words = [w for w in words if w not in rest] or words", "pass"),
    "time limit not looked for": (C, "    if _BEFORE_EXPIRY.match(clause):", "    if False:"),
    "changeable figure not flagged": (R, "if power := changeable_figure(quoted):", "if power := None:"),
    "'the law has no such rule' not flagged": (R, "if any(c.general and c.topic and _NAMES_LAW", "if any(False and _NAMES_LAW"),
    "made-up condition not flagged": (R, "if (words := telling(condition)) and not in_text.intersection(words):", "if False:"),
    "weak hits compete with strong ones": (Q, "for tier in ([c for c in candidates if c[3]], [c for c in candidates if not c[3]]):", "for tier in (list(candidates),):"),
}


def check(name: str) -> tuple[bool, str]:
    file, old, new = MUTATIONS[name]
    with tempfile.TemporaryDirectory() as folder:
        for part in ("src", "tests", "scripts", "evaluation", "evaluation_runs"):
            if (ROOT / part).exists():
                shutil.copytree(ROOT / part, Path(folder, part), ignore=shutil.ignore_patterns("__pycache__"))
        for part in ("pytest.ini", "pyproject.toml"):
            if (ROOT / part).exists():
                shutil.copy(ROOT / part, folder)
        source = Path(folder, file).read_text()
        try:
            compile(source.replace(old, new) if old else source, file, "exec")
        except SyntaxError as error:  # the tests would "notice" a file that cannot be read
            return False, f"BROKEN   {name}: the changed code is not valid Python: {error}"
        if old and source.count(old) != 1:
            return False, f"BROKEN   {name}: the code to change was found {source.count(old)} times"
        Path(folder, file).write_text(source.replace(old, new) if old else source)
        # Tests that mention the changed module first: they usually notice. If they do not, all tests run.
        near = [str(t.relative_to(folder)) for t in sorted(Path(folder, "tests").glob("test_*.py")) if Path(file).stem in t.read_text()]
        try:
            for tests in ([near] if old and near else []) + [[]]:
                out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:warnings", "-p", "no:cacheprovider", *tests],
                                     cwd=folder, capture_output=True, text=True, timeout=60)
                passed, last = out.returncode == 0, out.stdout.strip().split("\n")[-1]
                if out.returncode not in (0, 1):
                    return False, f"BROKEN   {name}: the tests did not run: {last}"
                if not passed:
                    break
        except subprocess.TimeoutExpired:
            passed, last = False, "stopped after 60 s (the freeze is back)"
    good = passed if not old else not passed
    return good, f"{'ok      ' if good else 'MISSED  '} {name}: {last}"


if __name__ == "__main__":
    with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) - 2)) as pool:  # two cores stay free
        results = list(pool.map(check, MUTATIONS))
    print("\n".join(line for _, line in results))
    print(f"\n{sum(g for g, _ in results)} of {len(results)} as expected")
    sys.exit(not all(g for g, _ in results))
