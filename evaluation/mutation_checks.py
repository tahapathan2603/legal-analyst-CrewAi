"""Do the tests notice when a safety check is switched off? Offline.

For each mutation: copy the project's code to a temporary folder, switch one check
off there, run the test suite, and expect at least one failure.
    .venv/bin/python evaluation/mutation_checks.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
F, R, E = "src/guardrails/research_findings.py", "src/guardrails/findings_review.py", "src/config/llm_errors.py"
S = "src/legislation/schedules.py"
N, I = "src/tasks/source_notes.py", "src/tools/india_code_index.py"
P, L = "src/tasks/section_picker.py", "src/flows/legal_research_flow.py"
K, C = "src/tasks/fact_check.py", "src/guardrails/conditions.py"
D = "src/config/llm_requests.py"
G, U = "src/ingestion/", "src/understanding/"
Q = "src/provisions/"
Y = "src/flows/document_understanding_flow.py"
T, V = "src/tasks/statute_structure.py", "src/tasks/evidence_selection.py"
M, W, A = "src/tasks/meaning_check.py", "src/understanding/meaning.py", "src/analysis/"
X, Z = "src/interpretation/", "src/flows/legal_interpretation_flow.py"
TALK, TALK_FLOW = "src/conversation/", "src/flows/conversation_flow.py"
MUTATIONS = {
    "nothing changed (must pass)": (F, "", ""),
    "requests leave by another door": ("src/config/llm.py", "llm._client = llm._client.with_options(http_client=ModelClient())", "pass"),
    "saved answer used for a changed prompt": (D, 'url.encode() + b"\\n" + content', "url.encode()"),
    "cut-off answer saved": (D, 'choice["finish_reason"] == "stop" and', ""),
    "answer saved although the step failed": (E, "self._answers[key] = body  # saved only if the whole step works", "save_answers({key: body})"),
    "old answers never expire": (D, "if recent and usable", "if usable"),
    "request stored with the answer": (D, "run.answered(key, body)", "run.answered(key, body | {'request': request.content.decode()})"),
    "hidden repeats not counted": (E, "for _ in range(self._sent - 1)]", "for _ in range(0)]"),
    "limit not checked inside a step": (E, "if self.used + self._sent >= self.max_calls:", "if False:"),
    "no spacing": (D, "if (seconds := pace.wait_for(len(request.content))) > 0:", "if (seconds := 0) > 0:"),
    "spacing without a limit": (E, "if self.waited + seconds <= self.max_wait:", "if True:"),
    "unknown passage id accepted": (R, "if unknown := [i for i in ids if i not in index]:", "ids = [i for i in ids if i in index] or list(index)[:1]\n    if unknown := []:"),
    "finding without a passage accepted": (R, "    if not ids:\n", "    ids = ids or list(index)[:1]\n    if not ids:\n"),
    "quotes not compared with the source": (F, "if not any(excerpt in _normalise(run) for run in cited.runs):", "if False:"),
    "unretrieved section may support a finding": (F, 'if cited.result.retrieval_status != "retrieved":\n        return', 'if False:\n        return'),
    "'...' in the middle of a quote ignored": (F, 'text = re.sub(r"^\\s*\\.{3,}|\\.{3,}\\s*$", " ", text)', 'text = re.sub(r"\\.{3,}", " ", text)'),
    "contradicted absence claim in a finding kept": (R, 'if found := contradiction(" ".join([answer.statement, *conditions]), lookups):', "if found := None:"),
    "contradicted absence claim in a gap kept": (R, "refused = contradiction(gap, about, evidence)", "refused = None"),
    "final evidence check skipped": ("src/tasks/legal_research.py", "if problems := find_evidence_problems(draft, plan, evidence):", "if problems := []:"),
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
    "failed name lookup stated as law": (N, "This does not show that the Act does not exist or is not in force.", "The Act is not in force."),
    "analyst's form sent twice": ("src/tasks/query_analysis.py", "        response_model=ResearchPlan,\n", ""),
    "the word null taken as a section": ("src/schemas/research_plan.py", 'in ("", "null", "none", "n/a")', 'in ()'),
    "sections of the wrong Act counted": ("evaluation/score.py", "return _act(act), section.upper()", "return '', section.upper()"),
    "amending Act taken for the Act it amends": ("src/legislation/registry.py", 'if kind == "ACT" and title and act_id:', "if title and act_id:"),
    "incomplete list from India Code accepted": ("src/tools/india_code.py", "if len(items) != total:", "if False:"),
    "close name matched": ("src/legislation/resolver.py", 'status="name_not_matched", candidates', 'status="matched" if close else "name_not_matched", act=titles[close[0]] if close else None, candidates'),
    "gap in a Schedule's numbering accepted": (S, 'elif re.match(r"\\d{1,3}\\. [A-Z]", line):', "elif False:"),
    "footnote read as law": (S, "if _FOOTNOTE.match(line):", "if False:"),
    "repeated headings read as law": (S, "if columns and (n :=", "if False and (n :="),
    "old copy not marked": ("src/legislation/store.py", 'update={"stale": True}', "update={}"),
    "Schedule not read, not reported": (N, "for group in not_read.values():", "for group in ():"),
    "Schedule entry's origin lost": (F, 'return result.selected_by', 'return "other"'),
    "made-up section id accepted": (P, "if pick_id not in known or qid not in order:", "if pick_id.split('-')[0] not in {a.key for a in contents}:"),
    "section the user named not read": (P, "for i in sorted(user_explicit_leads(plan)):", "for i in ():"),
    "old Act's number used in its replacement": (P, "if act is None or lookup_key(act.plan_act, None) != lookup_key(act.name, None):", "if act is None:"),
    "one of two replacements chosen for the list": (P, "if len(found) == 1:", "if found:"),
    "sections over the limit not named": (P, "            skipped.append(SkippedLookup(act_name=p.act_name", "            [].append(SkippedLookup(act_name=p.act_name"),
    "failed choice stops the run": (P, "    except LLMStopped as stopped:\n        problem =", "    except ZeroDivisionError as stopped:\n        problem ="),
    "failed choice not reported": (N, 'if picker.problem and picker.chosen_by == "words":', "if False:"),
    "choice by words passed off as the model's": (P, 'update={"chosen_by": "words", "problem": problem}', 'update={"problem": problem}'),
    "empty choice by the model accepted": (P, "        if run.results:\n            return run", "        return run"),
    "nothing could be read, not reported": (N, "    elif picker.problem:", "    elif False:"),
    "section never read reported as looked up": (F, "        if key not in recorded:\n", "        if False:\n"),
    "section that was read left out of the report": (F, "if not lookup.names & reported_lookups:", "if False:"),
    "analyst's guess taken for the user's section": (P, "for i in sorted(user_explicit_leads(plan)):", "for i in [i for i, l in enumerate(plan.provision_leads) if l.section]:"),
    "unread Act not reported": (N, "for name, why in picker.unread_acts.items() if name not in found]", "for name, why in ()]"),
    "shortened list not reported": (N, "for title, total in picker.shortened.items()]", "for title, total in ()]"),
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
    "reserve for the section choice back at 3,000": (P, "ANSWER_RESERVE = 1500", "ANSWER_RESERVE = 3000"),
    "section choice sent although too large": (P, "    shorten_lists(plan, contents, words)\n", ""),
    "nothing added to the model's choice": (P, "MAX_ADDED = 2", "MAX_ADDED = 0"),
    "sections added to a choice made by words": (P, 'if record.picked and record.chosen_by == "model" else []', "if record.picked else []"),
    "added sections passed off as the model's": (P, 'by = "section_picker" if by_model else "word_match"', 'by = "section_picker"'),
    "added sections not recorded": (P, 'record = record.model_copy(update={"added": added})', "pass"),
    "added sections fit one question only": (P, "points[id(s)] = points.get(id(s), 0) + 1 / (rank + 5)", "points[id(s)] = 1 / (rank + 5)"),
    "picker not told which Act was repealed": (P, "repeals=repeals.get(act_id, [])", "repeals=[]"),
    "researcher not told which Act was repealed": ("src/tasks/legal_research.py", "missing_leads(retrieval), searched)", "missing_leads(retrieval))"),
    "one of two replacements named to the researcher": ("src/tasks/legal_research.py", "if sum(o.old_act == r.old_act for o in found) == 1]", "]"),
    "definitions cut from the start": (T, "if definitions := _definition_blocks(units):", "if definitions := None:"),
    "examples in quotes read as definitions": (T, 'or defining[0] > 2 or units[defining[0]].kind == "illustration":', ":"),
    "definitions nobody asked about shown": (V, 'if defined and block.kind == "definition" and not scores[i]:', "if False:"),
    "no room kept for a definition": (V, "DEFINITION_CHARS = 2500", "DEFINITION_CHARS = 0"),
    "Act's name taken for a term asked about": (V, 'questions = _ACT_NAME.sub(" ", questions)', "pass"),
    "worker not found when the question says workman": (V, '_SAME_WORD = {"worker": r"work(?:er|m[ae]n)"}', "_SAME_WORD = {}"),
    "clause quoted without its opening words": (R, 'if passage.part.startswith("clause") and clause:', "if False:"),
    "opening words not used in the checks": (R, "reasoning_notes(f.statement, _with_opening_words([index[i] for i in f.evidence_ids]), f.conditions, nearby)", "reasoning_notes(f.statement, [index[i] for i in f.evidence_ids], f.conditions, nearby)"),
    "remedy the passage does not name not flagged": (R, "if says.search(statement) and not gives.search(quoted)]:", "if False]:"),
    "'employee' for 'worker' not flagged": (R, 'if (re.search(r"\\bemployees?\\b", statement, re.IGNORECASE) and', "if (False and"),
    "detail left to rules not flagged": (R, "if _DEFERS.search(quoted):", 'if _DEFERS.search(quoted) and "prescribed" not in said:'),
    "scanned page passed off as read": (G + "pdf.py", 'out.record.status = "not_read"', 'out.record.status = "extracted"'),
    "lost text not reported": (G + "pdf.py", "    if lost:\n", "    if False:\n"),
    "one bad page stops the document": (G + "pdf.py", "    except Exception as error:  # one bad page", "    except () as error:  # one bad page"),
    "citations taken for a footer": (G + "pdf.py", 'lambda m: f"#{int(m.group()) - number}"', 'lambda m: "#"'),
    "raised note number joined to an amount": (G + "pdf.py", r'r"^\g<0>"', r'r"\g<0>"'),
    "side notes read into the sentences": (G + "pdf.py", "beside = _beside(free, usual) if styled else []", "beside = []"),
    "missing pages not noticed": (G + "quality.py", "    _page_numbers(pages, warn)\n", ""),
    "OCR's doubts not reported": (G + "quality.py", "b.confidence < LOW_CONFIDENCE", "False"),
    "file type taken from its name": (G + "pipeline.py", "file_type = detect_type(data)", "file_type = Path(file_name).suffix[1:]"),
    "columns read across": (G + "layout.py", "        if cut is None:\n", "        if True:\n"),
    "Word's automatic numbers lost": (G + "word.py", "number = self.numbers.next(p, style) if text.strip() else None\n        level", "number = None\n        level"),
    "deleted text not kept": (G + "word.py", '                    if gone:\n', '                    if False:\n'),
    "ZIP bomb unpacked": (G + "files.py", "> MAX_UNPACKED_BYTES:", "> 10**15:"),
    "clause of a schedule put under the agreement": (G + "structure.py", "part, block.part_id, outline = block.block_id, None, Outline()", "part, block.part_id = block.block_id, None"),
    "place invented for a list that starts again": (G + "numbering.py", "elif seen or value != 1:", "elif False:"),
    "made-up value accepted": (U + "sources.py", 'if len(others) != 1:\n', 'if False:\n'),
    "made-up name accepted": (U + "sources.py", "if word.casefold() not in self.words:", "if False:"),
    "legal conclusion accepted": (U + "sources.py", "if stem not in said:", "if False:"),
    "sentence without a source accepted": (U + "sources.py", "        if not ids and not better:\n", "        if False:\n"),
    "part of a number taken for it": (U + "sources.py", r'(?<!\d[.,]){words}', r'{words}'),
    "block that was not shown accepted": (U + "sources.py", "if block_id in shown and block_id not in out:", "if block_id in self.blocks and block_id not in out:"),
    "wrong block corrected by guessing": (U + "sources.py", "(elsewhere, True) if len(elsewhere) == 1", "(elsewhere[:1], True) if elsewhere"),
    "type accepted without evidence": (U + "assemble.py", 'if category != "unknown" and not evidence:', "if False:"),
    "title that disagrees not flagged": (U + "assemble.py", "first.category != category:\n", "False:\n"),
    "party that is not in the document accepted": (U + "assemble.py", '                return self.withhold("party", name, a.block_ids, "this name is not in the cited blocks")', "                found = ids"),
    "inferred value passed off as stated": (U + "assemble.py", 'basis = "inferred" if a.inferred else "paraphrased"', 'basis = "stated"'),
    "blank reported as a value": (U + "assemble.py", "        if _only_blanks(value):\n", "        if False:\n"),
    "opposite roles not flagged": (U + "assemble.py", "            if pair <= roles:", "            if False:"),
    "unread blocks not reported": (U + "assemble.py", "    if unread:\n", "    if False:\n"),
    "unread pages passed off as complete": (U + "assemble.py", "for w in document.warnings if w.code in INCOMPLETE]", "for w in ()]"),
    "missing page not shown to the model": (U + "reading.py", "        while lost and block.page_number", "        while False and block.page_number"),
    "document text can end its own marks": (U + "reading.py", 'text = re.sub(r"<(/?)\\s*document"', 'text = re.sub(r"<(/?)nothing"'),
    "links in a document left whole": (U + "reading.py", 'text.replace("://", ":// ")', "text"),
    "unreadable document sent to the model": (Y, 'self.state.document.status == "unreadable" or not split_parts(self.state.document)', "False"),
    "parts read on after the allowance is used up": (Y, "if stopped.failure.kind in ENDS_THE_RUN or failed >= 2:", "if False:"),
    "cut-off answer asked for in the same length": (Y, 'if not splittable or stopped.failure.kind != "invalid_output":', "if True:"),
    "form read in columns": (G + "layout.py", "        if not _runs_on([r.text for r in side_rows]):", "        if False:"),
    "letters in boxes not joined": (G + "forms.py", "    if len(filled) < 2:", "    if True:"),
    "empty circle read as ticked": (G + "forms.py", "CHOSEN if dark >= TICKED else", "CHOSEN if dark >= 0 else"),
    "unclear mark passed off as empty": (G + "forms.py", "NOT_CHOSEN if dark <= EMPTY else UNCLEAR", "NOT_CHOSEN"),
    "unread picture not mentioned": (G + "pdf.py", "    if unread:\n", "    if False:\n"),
    "guessed picture words accepted": (G + "pdf.py", "(l.confidence or 0) >= PICTURE_SCORE and", ""),
    "year taken for a page number": (G + "pdf.py", "number.group(1) in repeated", "False"),
    "refusals use up the requests": (Y, "count_refused=False", "count_refused=True"),
    "refusals not counted for the research engine": ("src/config/llm_errors.py", "count_refused: bool = True", "count_refused: bool = False"),
    "no requests kept for the summary": (Y, "self.calls.max_calls += SUMMARY_CALLS", "self.calls.max_calls += 0"),
    "one wrong word costs the whole part": ("src/tasks/document_understanding.py", "return found[1] if found else None", "return None"),
    "skipped sections not named": (Y, "for b in blocks if b.content_type == \"heading\"", "for b in ()"),
    "label cut off from its value": (U + "reading.py", '" | ", block.text.strip()) if "\\t" in block.text', '" ", block.text.strip()) if "\\t" in block.text'),
    "wrong clause kept as the source": (U + "sources.py", "better, corrected = self.better_clause(text, ids, shown), False", "better, corrected = None, False"),
    "right given to the wrong party": (U + "assemble.py", "if len(blocks) == 1 and (missing := self.sources.parties_not_in(value, blocks)):", "if missing := None:"),
    "opening words of a list ignored": (U + "sources.py", "        if block.numbering:\n            before", "        if False:\n            before"),
    "summary about the wrong side accepted": (U + "assemble.py", "if not problem and (role := self.sources.another_party(text, support.block_ids, people)):", "if role := None:"),
    "guessed role passed on": (U + "assemble.py", 'for r in p.roles if r.basis == "stated")\n', "for r in p.roles)\n"),
    "guessed role against a stated one": (U + "assemble.py", "    _drop_conflicting_guesses(notes)\n", ""),
    "empty box taken for an answer": (U + "assemble.py", "(found and self.sources.not_ticked(value, found))", "False"),
    "empty boxes put into words": (U + "assemble.py", "(not found and self.sources.only_empty_boxes(value, ids))", "False"),
    "absence reported as unclear": (U + "assemble.py", "if _ABSENCE.search(item.text) and not _OPEN.search(item.text):", "if False:"),
    "copied clause reported as unclear": (U + "assemble.py", "if len(item.text.split()) >= COPIED_WORDS and", "if False and"),
    "schedule taken for a document": (U + "assemble.py", 'if category != "mixed" and not (ids and ids[0] in may_start - own):', "if False:"),
    "attached document not mentioned": (U + "assemble.py", "for i, name in others.items() if i not in starts}", "for i, name in others.items() if False}"),
    "attached document read with the wrong list": (U + "assemble.py", "PROFILES[part.profile if part else classification.profile]", "PROFILES[classification.profile]"),
    "own title taken for an attached document": (U + "assemble.py", "if i not in own and plain_name(title) != plain_name(kind or \"\")}", "}"),
    "place from elsewhere accepted in a summary": (U + "assemble.py", 'if not problem and kind != "uncertainty" and (word := self.sources.name_not_in(text, support.block_ids, parties)):', "if word := None:"),
    "sentence without a source placed anywhere": (U + "sources.py", "return best if fit >= GOOD_FIT else None", "return best"),
    "absence reported as a fact": (U + "assemble.py", "if not found and len(value) <= 160 and _ABSENCE.search(value):", "if False:"),
    "clause with titles to tick refused": (U + "sources.py", "if len(said) >= FIT_WORDS and len(said & _stems(", "if False and len(said & _stems("),
    "order reported as done in a summary": (U + "assemble.py", 'if kind != "uncertainty" and (block := self.sources.told_as_done(text, support.block_ids)):', "if block := None:"),
    "order reported as done in a fact": (U + "assemble.py", "elif block := self.sources.told_as_done(value, blocks):", "elif block := None:"),
    "duty left out of the notes": (U + "assemble.py", 'if f.basis == "stated" and (duty := self.sources.duty(f.value, f.source_block_ids[0])):', "if duty := None:"),
    "party's own name refused": (U + "sources.py", "for name in self._names(text) if name.casefold() not in there and", "for name in self._names(text) if True and"),
    "ordinary word taken for a name": (U + "sources.py", " and name.lower() not in self.small", ""),
    "law without its own source": (U + "sources.py", "                ids = [*ids, places[0]]", "                pass"),
    "listed laws called missing": (U + "assemble.py", 'have.add("legislation")', "pass"),
    "former name listed as another party": (U + "assemble.py", "    _other_names(notes)\n    # A", "    # A"),
    "misread figure taken for dollars": (U + "assemble.py", "                continue  # OCR reads", "                pass  # OCR reads"),
    "doubtful scan not marked": (U + "assemble.py", "block.confidence < HARD_TO_READ", "False"),
    "initials not recognised": (U + "sources.py", '                cited += f" {m[0]}"', "                pass"),
    "(i) always read as roman": (G + "numbering.py", 'found = [(f"{case} roman{wrap}", roman(token)), (f"{case} letter{wrap}", letters(token))]', 'found = [(f"{case} roman{wrap}", roman(token)), (f"{case} letter{wrap}", None if token == "i" else letters(token))]'),
    "made-up condition not flagged": (R, "if (words := telling(condition)) and not in_text.intersection(words):", "if False:"),
    "lost block not noticed": ("src/schemas/provisions.py", "if lost := [b.block_id for b in document.blocks if b.text.strip() and b.block_id not in used]:", "if lost := []:"),
    "provision with a made-up block accepted": ("src/schemas/provisions.py", "if unknown := [i for i in p.source_block_ids if i not in blocks]:", "if unknown := []:"),
    "changed text of a provision accepted": ("src/schemas/provisions.py", 'if p.original_text != "\\n".join(b.text for b in own):', "if False:"),
    "parent after its child accepted": ("src/schemas/provisions.py", "if other is not None and other not in seen:", "if False:"),
    "provisions not checked against the document": (Q + "boundaries.py", "    collection.check_against(document)\n", ""),
    "understanding of another document used": (Q + "boundaries.py", "if understanding and understanding.document_id != document.document_id:", "if False:"),
    "demand joined to an allegation": (Q + "boundaries.py", 'elif self.profile.category == "correspondence":\n            self._start(block)', 'elif False:\n            self._start(block)'),
    "schedule does not start a new count": (Q + "boundaries.py", "            self.schedule = self.under = self._start(block, \"schedule\", heading=block.clean_text)", "            self._start(block, \"schedule\", heading=block.clean_text)"),
    "lost page not told in the provision": (Q + "boundaries.py", "before[-1].incomplete = True", "pass"),
    "repeated number not marked": (Q + "boundaries.py", 'self._note(p, w.code, w.message)', "pass"),
    "heading alone decides the subject": (Q + "categories.py", "if confirmed := [k.key for k in named if k.words.search(text)]:", "if confirmed := [k.key for k in named]:"),
    "heading confirms itself": (Q + "categories.py", 'return text[len(heading):].lstrip(" :.-–—") if heading and text.startswith(heading) else text', "return text"),
    "made-up category kept": (Q + "engine.py", "c for c in given if c in known", "c for c in given"),
    "unsure answer shown as certain": (Q + "engine.py", 'basis="model", certain=answer.certain, note=note)', 'basis="model", certain=True, note=note)'),
    "forgotten provision not asked for again": (Q + "engine.py", "if (left := [i for i in wanted if i not in found]) else []", "if (left := []) else []"),
    "failed request not reported": (Q + "engine.py", "        self.collection.limitations.append(", "        str("),
    "powers under WHEREAS called background": (Q + "categories.py", "_OPERATIVE.search(p.original_text)", "False"),
    "AND in capitals not seen": (Q + "categories.py", ", part, flags=re.IGNORECASE))]", ", part))]"),
    "general subject passed on": (Q + "categories.py", "if TOO_GENERAL.intersection(parent.classification.categories):", "if False:"),
    "duty in a list takes its parent's subject": (Q + "categories.py", " and not (parent and _DUTIES.search(parent.original_text))", ""),
    "mere heading sent to the model": (Q + "engine.py", "and not self._fragment(p) and not only_heads(p, self.collection)]", "and not self._fragment(p)]"),
    "limit on requests ignored": (Q + "engine.py", "if n >= max_requests:", "if False:"),
    "a statement that was not compared counts as right": (M, 'found.get(key, Verdict("not_compared", why))', 'found.get(key, Verdict("same"))'),
    "an unknown verdict counts as right": (M, 'if word == "same":', 'if word not in ("different", "not_there"):'),
    "statements after a failed comparison count as right": (M, 'out[i] = Verdict("not_compared", why)', 'out[i] = Verdict("same")'),
    "a source too long to compare is not said": (M, '[Verdict("not_compared", "its source is too long for one request")]', '[Verdict("same")]'),
    "a misread fact is kept": (W, 'if verdict.result in ("same", "not_compared"):\n            fact', 'if True:\n            fact'),
    "a misread sentence stays in the summary": (W, 'if verdict.result in ("same", "not_compared"):\n            sentence', 'if True:\n            sentence'),
    "facts that were not compared are not mentioned": (Y, "if problem := not_compared(verdicts):", "if problem := None:"),
    "list items cut off from their sentence": (A + "passages.py", "return is_fragment(p, parent) or not", "return False and not"),
    "lost list items filed as having nothing": (A + "passages.py", "            if _lost_item(p, collection):\n", "            if False:\n"),
    "a clause the model skipped is not named": (A + "engine.py", 'self.result.not_analysed.update(dict.fromkeys(ids, "The model gave no answer for it."))', "pass"),
    "a clause with shall and no duty is not named": (A + "engine.py", "if i in self.passage_of and (_STRONG.search(self.provisions[i].original_text) or", "if i in self.passage_of and (False or"),
    "either party turned into both": (A + "engine.py", "if _BOTH_MAY.match(sentence) and", "if False and"),
    "the lists of the summary are not explained": ("src/tasks/contract_analysis.py", '"- termination: who can end it and how, and what follows. At most 6.\\n"', '""'),
    "a price the model skipped is not named": (A + "engine.py", "or amounts_in(self.provisions[i].original_text))]", ")]"),
    "a wrong figure in a duty accepted": (A + "engine.py", "problem = self.sources.support(sentence, blocks, blocks).problem", "problem = None"),
    "a duty that means something else is kept": (A + "engine.py", 'if verdict.result in ("different", "not_there"):', "if False:"),
    "a party the clause does not name is not marked": (A + "engine.py", 'doubts.append(f"The clause does not name the {who}.")', "pass"),
    "lessor and sub lessor not kept apart": (A + "engine.py", "if re.search(alone, said) and", "if False and"),
    "a clause the model was not shown accepted": (A + "engine.py", "if clause not in by_id:", "if clause not in by_id and False:"),
    "not said twice accepted": (A + "engine.py", "if says_not_twice(sentence):", "if False:"),
    "a clause that lost its list is not marked": (A + "engine.py", "if passage.provision_id in self.cut_short:", "if False:"),
    "lost list items not read with the sentence before": (A + "passages.py", "            joined.add(p.provision_id)\n", "            lost.clear()\n"),
    "an item joined to a page that is not read": (A + "passages.py", "and not _not_read(before, collection) and", "and"),
    "a list taken by its order is not marked": (A + "engine.py", "elif joined_by_order(passage):", "elif False:"),
    "a lost condition is not marked": (A + "engine.py", "(word := lost_condition(sentence, self._own_text(clause)))", "(word := None)"),
    "conditions in other words passed on as the clause's": (A + "engine.py", "return [i for i in given if copied(i, text)]", "return given"),
    "a condition of another list item asked for": (A + "engine.py", "for p in passage.provisions if p.provision_id in above)", "for p in passage.provisions)"),
    "a clause that only describes is skipped": (A + "passages.py", "|is|are|was|were|been|has|have|had|becomes?|", "|"),
    "an unclear clause is not marked": (A + "engine.py", "if passage.provision_id in self.unclear:", "if False:"),
    "words explained that are not in the clause": (A + "engine.py", "if copied(w.term, passage.words()) and", "if"),
    "a right for somebody the clause does not name": (A + "engine.py", 'or not re.search(rf"\\b{re.escape(_plain(towards))}", _plain(text))', ""),
    "different sums merged": (A + "engine.py", "and same_numbers(f.amounts, g.amounts)", ""),
    "a duty and a right merged": (A + "engine.py", "(f.party, f.kind, f.towards) == (g.party, g.kind, g.towards)", "(f.party, f.towards) == (g.party, g.towards)"),
    "opposite sentences merged": (A + "engine.py", 'and ("not" in words) == ("not" in other)', ""),
    "a total from two different rents": (A + "values.py", "if len(monthly) == 1:", "if monthly:"),
    "the year of a rate taken as a payment each year": (A + "values.py", '_RATE.sub("%", sentence)', "sentence"),
    "every figure is a sum to pay": ("src/schemas/contract_analysis.py", 'if f.pays else "only_mentioned",', 'if True else "only_mentioned",'),
    "a payer for a sum that is only mentioned": ("src/schemas/contract_analysis.py", 'f.party if f.pays and f.kind == "duty" else None', "f.party"),
    "a finding that does not exist in the summary": ("src/schemas/contract_analysis.py", "if unknown := [i for i in named if i not in known]:", "if unknown := []:"),
    "a deadline without a time limit in the summary": (A + "summary.py", "if i in known and FITS[key][1](known[i])]", "if i in known]"),
    "an empty section hides clauses without a result": (A + "summary.py", 'if missing else "")', 'if False else "")'),
    "a judgment read as a contract": (A + "engine.py", 'if category not in ("agreement", "mixed", "unknown"):', "if False:"),
    # Phase 5
    "an act from memory reaches the research": (X + "issues.py", "names_law = laws_named(a.question,", "names_law = [] and (a.question,"),
    "a reason that answers the question is passed on": (X + "issues.py", "NEUTRAL_REASON if asserts_verdict(a.reason) else", ""),
    "party names in the research query": (X + "issues.py", 'text = re.sub(rf"(?:\\bthe\\s+)?{re.escape(name)}", f"the {role}", text, flags=re.IGNORECASE)', "pass"),
    "a clause the user asked about is not examined": (X + "issues.py", "if not any(p.provision_ids[0] in i.provision_ids for i in issues):", "if False:"),
    "a sentence about the law without a passage": (X + "checks.py", "if needs_source and not sources:", "if False:"),
    "a law that was not found is named": (X + "checks.py", "if laws := laws_named(text, material):", "if laws := []:"),
    "court decisions from memory": (X + "checks.py", "if (m := _COURTS.search(text)) and", "if (m := _COURTS.search(text)) and False and"),
    "a figure from nowhere in an interpretation": (X + "checks.py", "if numbers := sorted(numbers_in(text) - numbers_in(material, source=True)):", "if numbers := []:"),
    "a verdict as if from a court": (X + "checks.py", "if conclusion and asserts_verdict(text):", "if False:"),
    "a misread statement of the law stays": (X + "interpret.py", 'if verdict.result in ("different", "not_there"):', "if False:"),
    "an analysis without a statement of the law": (X + "interpret.py", '    if kept["legal_position"]:\n', "    if True:\n"),
    "long clauses cut without saying so": (X + "interpret.py", 'limits.append("The clause is long,', '("The clause is long,'),
    "passages left out without saying so": (X + "interpret.py", "    if left:\n", "    if False:\n"),
    "a source that does not exist in a finding": ("src/schemas/legal_interpretation.py", "if i not in known]:", "if False]:"),
    "a sentence of the assistant without a clause": (TALK + "answers.py", "why = \"it names nothing it rests on\" if not ids else refusal(", "why = refusal("),
    "a figure or a law that the clause does not have": (TALK + "answers.py", "else refusal(text, [], f\"{words} {question}\", conclusion=not own_word, needs_source=False)", "else None"),
    "a verdict of the assistant": (TALK + "answers.py", "conclusion=not own_word", "conclusion=False"),
    "the contract's own word void": (TALK + "answers.py", "conclusion=not own_word", "conclusion=True"),
    "an unknown id in an answer": (TALK + "answers.py", "(i := _id(g)) in known))", "(i := _id(g))))"),
    "a law from memory in the question": (TALK + "answers.py", "question if not r.question.strip() or laws_named(r.question, said) else", "question if not r.question.strip() else"),
    "a clause id from nowhere": (TALK + "answers.py", "if (i := _id(g)) in by_id)),", "if (i := _id(g)))),"),
    "words that stand in the contract after all": (TALK + "answers.py", "if hits := with_word(words, clauses):", "if hits := {}:"),
    "an unread page when nothing is found": (TALK + "answers.py", 'if document.collection.status == "partial":', "if False:"),
    "whose duties a list shows": (TALK + "answers.py", "theirs = [f for f in findings if concerns(f)]", "theirs = findings"),
    "clauses without a result in a list": (TALK + "answers.py", "    if own:\n", "    if False:\n"),
    "a long history": (TALK + "answers.py", "return \"\\n\".join(reversed(_within(newest, HISTORY_TOKENS)))", "return \"\\n\".join(reversed(newest))"),
    "evidence larger than a request": (TALK + "answers.py", "if estimated_tokens(o) <= room), None)", "if True), None)"),
    "clauses that Phase 4 did not explain": (TALK + "clauses.py", "if p.provision_id in explained or not p.original_text.strip():", "if True:"),
    "a section of an Act taken for a clause": (TALK + "clauses.py", "if _OF_AN_ACT.match(question[m.end():]):", "if False:"),
    "sub-clauses of a clause": (TALK + "clauses.py", "return sorted(exact + below,", "return sorted(exact,"),
    "the clause the user named first": (TALK + "clauses.py", "return [clauses[i] for i in head + sorted((i for i in score if i not in head), key=lambda i: -score[i])]", "return [clauses[i] for i in sorted(clauses, key=lambda i: -score.get(i, 0))]"),
    "search in every document": (TALK + "vectors.py", '(("owner", owner), ("document_id", document_id))', '(("owner", owner),)'),
    "search in every owner's documents": (TALK + "vectors.py", '(("owner", owner), ("document_id", document_id))', '(("document_id", document_id),)'),
    "old vectors after a new analysis": (TALK + "vectors.py", "            self.delete(owner, document_id)\n            points", "            points"),
    "the end of a long clause in the index": (TALK + "vectors.py", "for p in pieces(text)]", "for p in pieces(text)[:1]]"),
    "a document of another owner": (TALK + "library.py", 'from documents where owner = ? and document_id = ?", owner, document_id)', 'from documents where (owner = ? or 1) and document_id = ?", owner, document_id)'),
    "a conversation of another owner": (TALK + "library.py", 'from conversations where owner = ? and conversation_id = ?"', 'from conversations where (owner = ? or 1) and conversation_id = ?"'),
    "conversations of a deleted document": (TALK + "library.py", "pragma foreign_keys = on", "pragma foreign_keys = off"),
    "results of two documents mixed": (TALK + "assistant.py", "        document.check()\n", ""),
    "vectors of a deleted document": (TALK + "assistant.py", "        self.index.delete(self.owner, document_id)\n", ""),
    "the older version of a contract": (TALK + "assistant.py", "            self.remove(replaces)\n", "            pass\n"),
    "vectors that are gone": (TALK + "assistant.py", "!= sum(len(texts_of(c)) for c in clauses):", "< 0:"),
    "a question that met the daily limit in the history": (TALK + "assistant.py", "if not flow.state.failure:", "if True:"),
    "law that is kept for the next question": (TALK + "assistant.py", "if flow.state.new_law:", "if False:"),
    "the second reading of an answer": (TALK_FLOW, 'if verdict.result in ("different", "not_there"):', "if False:"),
    "an answer from nothing": (TALK_FLOW, "if s.failure or not (s.shown or law):", "if s.failure:"),
    "the law part that is missing": (TALK_FLOW, 'if r.about == "mixed" and not any(e.kind != "clause" for e in evidence):', "if False:"),
    "the limits of the legal research": (TALK_FLOW, "            s.notes.append(LAW_LIMIT)\n", "            pass\n"),
    "a clause number that does not exist": (TALK_FLOW, "        if s.unknown_numbers:\n", "        if False:\n"),
    "the whole contract researched by accident": (TALK_FLOW, 'if r.about == "mixed" and whole and not r.law:', "if False:"),
    "what was left out of an answer": (TALK_FLOW, "        if gone:\n", "        if False:\n"),
    "a clause too long to read": (TALK_FLOW, "if left := [e for e in left", "if left := [e for e in []"),
    "the model fills in for failed research": (Z, "            return failure.explanation if failure.kind == \"quota_exhausted\" else None\n        finding.limitations += research_limits(finding.research)",
                                               "            return None\n        finding.limitations += research_limits(finding.research)"),
    "what the research could not read is not passed on": (X + "interpret.py", "            out.append(limit)\n", "            pass\n"),
    "issues beyond the limit vanish": (Z, "for i in s.issues[s.max_issues:]}", "for i in []}"),
    "a failed start looks like an all-clear": (Z, '"not_possible" if not s.issues and s.problems else', ""),
    "unread clauses are not mentioned": (Z, "if unread := [i for i, why in a.not_analysed.items()", "if unread := [i for i, why in {}.items()"),
    "the report hides that courts were not searched": (Z, "limitations=limits + ALWAYS", "limitations=limits"),
}


TIMEOUT = 240  # seconds; all tests together take about 60 while other checks run, and a run that is cut off proves nothing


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
                                     cwd=folder, capture_output=True, text=True, timeout=TIMEOUT)
                passed, last = out.returncode == 0, out.stdout.strip().split("\n")[-1]
                if out.returncode not in (0, 1):
                    return False, f"BROKEN   {name}: the tests did not run: {last}"
                if not passed:
                    break
        except subprocess.TimeoutExpired:
            passed, last = False, f"stopped after {TIMEOUT} s (right only for a rule against a freeze)"
    good = passed if not old else not passed
    return good, f"{'ok      ' if good else 'MISSED  '} {name}: {last}"


if __name__ == "__main__":
    with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) - 2)) as pool:  # two cores stay free
        results = list(pool.map(check, MUTATIONS))
    print("\n".join(line for _, line in results))
    print("\nLOOK AT THESE\n" + ("\n".join(line for good, line in results if not good or "stopped after" in line) or "none"))
    print(f"\n{sum(g for g, _ in results)} of {len(results)} as expected")
    sys.exit(not all(g for g, _ in results))
