"""Phase 4 in one call: ProvisionCollection (Phase 3) + DocumentUnderstanding (Phase 2) -> ContractAnalysis.

  1. passages        code    which clauses are read, each with the list that ends its sentence
  2. read            model   findings: one plain sentence each, with conditions and time limits copied from the clause
  3. accept          code    the clause exists, numbers and names are right, copied words are copied, must / may / must not
  4. compare         model   second reading: does the sentence mean what the clause says?
  5. put together    code    repeats merged, party names made one, amounts and totals, clause by clause
  6. summary         model   chooses the findings that matter most; code builds the sections (src/analysis/summary.py)

One agent, the Contract Analyst. A plain function and no CrewAI Flow: the steps always follow each
other, so there is nothing to route.

What a failure costs: the clauses of a request that failed are listed as not analysed, with the
reason. A sentence that fails a check is withheld, never repaired. Without the model's choice, fixed
rules choose for the summary.
"""

import re
from collections.abc import Callable, Sequence

from crewai.llms.base_llm import BaseLLM

from src.agents.contract_analyst import create_contract_analyst
from src.analysis.passages import LOST, Passage, batches, joined_by_order, passages
from src.analysis.summary import summarise
from src.analysis.values import amounts_in, calculate, frequency_of, pays, same_numbers, time_limit
from src.config.llm_errors import LLMCallBudget, LLMStopped, explain
from src.flows.document_understanding_flow import ENDS_THE_RUN, MAX_WAIT_PER_REQUEST
from src.schemas.contract_analysis import ClauseAnswers, ContractAnalysis, ContractFinding, ExplainedTerm, FindingAnswer, FindingKind, ProvisionAnalysis
from src.schemas.document import ExtractedDocument
from src.schemas.provisions import ProvisionCollection
from src.schemas.understanding import DocumentUnderstanding, WithheldItem
from src.tasks.contract_analysis import read_clauses_task
from src.tasks.document_understanding import ask
from src.tasks.meaning_check import Claim, Place, compare
from src.understanding.patterns import find_entities
from src.understanding.profiles import profile_of_title
from src.understanding.sources import Sources

MAX_REQUESTS = 45  # reading, comparing and choosing together, about one a minute on the free tier
SUMMARY_CALLS = 2
_MODAL = re.compile(r"\b(?:(?P<prohibition>(?:must|may|shall)\s+not)|(?P<right>may|need\s+not|does\s+not\s+have\s+to)|(?P<duty>must|shall))\b", re.IGNORECASE)
_CANNOT = re.compile(r"\bcan\s*not\b", re.IGNORECASE)  # only if there is no other: "if the parties cannot agree, the dispute must be referred"
_NOBODY = re.compile(r"\W*(?:neither|no|none|nobody)\b", re.IGNORECASE)
_EVERYONE = re.compile(r"(?:the\s+)?((?:either|each|both|neither)\s+part(?:y|ies)|parties)\b", re.IGNORECASE)
_BOTH_MAY = re.compile(r"(?:the\s+)?both\s+(?:the\s+)?parties\s+may\b(?!\s+not)", re.IGNORECASE)
_STRONG = re.compile(r"\b(?:shall|must|undertakes?|agrees?\s+to|entitled|liable)\b", re.IGNORECASE)
# Words that tie a duty or a right to something. A sentence that has lost them says too much.
_CONDITION = re.compile(r"\b(?:if|unless|except|provided\s+(?:that|however|also|further)|subject\s+to|in\s+the\s+event|in\s+case|without\s+(?:\w+\s+){0,6}?(?:consent|approval|permission)|"
                        r"on\s+(?:condition|failure|default|breach)|upon|when|where|after|until|only)\b", re.IGNORECASE)
_STRONG_CONDITION = re.compile(r"\b(?:if|unless|except|provided\s+(?:that|however|also|further)|subject\s+to|in\s+the\s+event|in\s+case|without\s+(?:\w+\s+){0,6}?(?:consent|approval|permission))\b", re.IGNORECASE)
_ARTICLES = re.compile(r"\b(?:the|an?)\s+", re.IGNORECASE)
_CONNECTIVE = re.compile(r"\s*(?:provided\s+that|if|unless|except|subject\s+to)\b", re.IGNORECASE)
_SENTENCES = re.compile(r"(?<!Rs)(?<!No)(?<!\bsq)(?<!\bft)[.;]\s+(?=[A-Z(\[])")


def kind_of(sentence: str) -> FindingKind:
    """The first must, may or must not decides. "Neither party may" forbids."""
    m = _MODAL.search(sentence)
    if m is None:
        return "prohibition" if _CANNOT.search(sentence) else "statement"
    return "prohibition" if _NOBODY.match(sentence) else next(k for k, v in m.groupdict().items() if v)


def says_not_twice(sentence: str) -> bool:
    """"Neither party must not be liable" says the opposite of what is meant."""
    m = _MODAL.search(sentence)
    return bool(m and m["prohibition"] and _NOBODY.match(sentence))


def _words(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def copied(words: str, clause: str) -> bool:
    """Do these words stand in the clause, one after the other? Dots may leave something out, and so may
    the start of a list: "provided that (i) no defect is open; (ii) the invoice ..." is two conditions."""
    words, clause = (_ARTICLES.sub("", t) for t in (words, clause))  # "the date of execution" for "the date of the execution"
    there = f" {_words(clause)} "
    start = _CONNECTIVE.match(words)
    if start and f" {_words(start[0])} " in there and len(words[start.end():].split()) >= 3:
        words = words[start.end():]
    parts = [p for p in map(_words, re.split(r"\.{3}|\u2026|\[\.\.\.\]", words)) if p]
    return bool(parts) and all(f" {p} " in there for p in parts)


def lost_condition(sentence: str, clause: str) -> str | None:
    """"if", where the sentence of the clause that this was taken from has it and this has nothing like it.
    "The tenant must pay the rent of the whole term" from "If the tenant leaves early, it shall pay ..."."""
    if _CONDITION.search(sentence):
        return None
    said = set(_words(sentence).split())
    source = max(_SENTENCES.split(clause), key=lambda s: len(said & set(_words(s).split())))
    m = _STRONG_CONDITION.search(source)
    return m[0] if m else None


def _bare(who: str) -> str:
    return re.sub(r"^(?:the|said)\s+", "", " ".join(who.split()), flags=re.IGNORECASE)


def _plain(text: str) -> str:
    """For comparing names: models write "Sub\u2011lessee" with a hyphen of their own."""
    return " ".join(re.sub(r"[-\u2010-\u2015]", " ", text.casefold()).split())


def party_doubts(who: str, sentence: str, clause: str) -> list[str]:
    """Reasons to check who has this duty or right."""
    said, names, doubts = _plain(clause), [_plain(w) for w in who.split("/")], []
    everyone = _EVERYONE.match(who) and re.search(r"\bpart(?:y|ies)\b", said)
    if not everyone and not any(re.search(rf"\b{re.escape(n.rstrip('s'))}", said) for n in names):
        doubts.append(f"The clause does not name the {who}.")
    opening = re.sub(r"^(?:if|when|where|after|upon|on|unless|during)\b[^,]*,\s*", "", _plain(sentence))
    if names[0] not in opening[:len(names[0]) + 20]:
        doubts.append(f"The sentence does not start with the {who}: who has this duty or right may be wrong.")
    for name in names:
        other = name.removeprefix("sub ") if name.startswith("sub ") else f"sub {name}"
        alone = rf"(?<!sub ){re.escape(other)}\b"  # "lessor" inside "sub lessor" is not the Lessor
        if re.search(alone, said) and re.search(rf"(?<!sub ){re.escape(name)}\b", said):
            doubts.append(f"The clause speaks of the {other.title()} and the {name.title()}: check which of them is meant.")
    return doubts


def clause_number(numbers: list[str]) -> str | None:
    """"2", "2.1", "(a)" -> "2.1 (a)": a number that holds the one above it is enough."""
    return " ".join(n for n, below in zip(numbers, [*numbers[1:], ""]) if not below.startswith(f"{n.rstrip('.')}.")) or None


class Analyst:
    def __init__(self, document: ExtractedDocument, collection: ProvisionCollection, understanding: DocumentUnderstanding | None):
        self.collection, self.understanding, self.sources = collection, understanding, Sources(document)
        self.provisions = {p.provision_id: p for p in collection.provisions}
        self.result = ContractAnalysis(document_id=collection.document_id, file_name=collection.file_name, document_type=collection.document_type, status="complete")
        for party in understanding.parties if understanding else []:
            for role in party.roles:
                if party.name and role.basis == "stated":
                    self.result.parties.setdefault(role.role.capitalize(), party.name)
        self.todo, self.result.not_analysed, self.result.without_content = passages(collection)
        order = [p.provision_id for p in collection.provisions]
        lost = {order[order.index(i) - 1] for i, why in self.result.not_analysed.items() if why == LOST}  # what stands before a lost item
        self.cut_short = {passage.provision_id for passage in self.todo if lost & {p.provision_id for p in passage.provisions}}
        self.passage_of = {p.provision_id: passage for passage in self.todo for p in passage.provisions}
        self.terms: dict[str, list[ExplainedTerm]] = {}  # by passage
        self.unclear: dict[str, str] = {}
        self.findings: list[ContractFinding] = []

    # --- Reading ---

    def read(self, calls: LLMCallBudget, agent, progress: Callable[[str], None]) -> None:
        todo, failed = batches(self.todo), 0
        for n, batch in enumerate(todo):
            progress(f"reading clauses, request {n + 1} of {len(todo)}: {len(batch)} clauses ...")
            try:
                self._read(calls, agent, batch)
                failed = 0
            except LLMStopped as stopped:
                failed += stopped.failure.kind != "invalid_output"
                ends = stopped.failure.kind in ENDS_THE_RUN or failed >= 2
                self._not_read([p for b in (todo[n:] if ends else [batch]) for p in b], explain(stopped.failure))
                if ends:
                    return

    def _read(self, calls: LLMCallBudget, agent, batch: list[Passage]) -> None:
        by_id = {p.provision_id: passage for passage in batch for p in passage.provisions}
        names = "; ".join(f"{role} = {name}" for role, name in list(self.result.parties.items())[:6])

        def left_out(answer: ClauseAnswers) -> list[str]:
            named = {i.strip("[] ") for i in [*answer.nothing, *(f.clause for f in answer.findings)]}
            left = [p.provision_id for p in batch if not any(q.provision_id in named for q in p.provisions)]
            return [f"no entry for {', '.join(left)}"] if left else []

        try:
            answer = ask(calls, "read_clauses", lambda fix: read_clauses_task(agent, batch, self.result.document_type, names, fix), left_out,
                         again_if_unreadable=len(batch) == 1)
        except LLMStopped as stopped:
            if stopped.failure.kind != "invalid_output" or len(batch) == 1:
                raise
            for half in (batch[:len(batch) // 2], batch[len(batch) // 2:]):  # cut off: ask for less at a time
                self._read(calls, agent, half)
            return
        for note in answer.notes:
            if passage := by_id.get(note.clause.strip("[] ")):
                known = [ExplainedTerm(term=w.term.strip(), meaning=w.meaning.strip()) for w in note.hard_words if copied(w.term, passage.words()) and w.meaning.strip()]
                self.terms.setdefault(passage.provision_id, []).extend(known[:2])
                if (note.unclear or "").strip():
                    self.unclear[passage.provision_id] = note.unclear.strip()
        for finding in answer.findings:
            self._accept(finding, by_id)
        nothing, used = {i.strip("[] ") for i in answer.nothing}, {f.provision_id for f in self.findings} | {i for w in self.result.withheld for i in w.cited_blocks}
        for passage in batch:
            ids = [p.provision_id for p in passage.provisions]
            if used.intersection(ids):
                continue
            if nothing.intersection(ids):
                self.result.without_content += ids
            else:
                self.result.not_analysed.update(dict.fromkeys(ids, "The model gave no answer for it."))

    def _not_read(self, left: Sequence[Passage], reason: str) -> None:
        ids = [p.provision_id for passage in left for p in passage.provisions]
        self.result.not_analysed.update(dict.fromkeys(ids, f"Not read: {reason}"))
        self.result.limitations.append(f"{len(ids)} clauses were not read ({ids[0]} to {ids[-1]}): {reason}")

    # --- Checking ---

    def _withhold(self, provision_id: str, sentence: str, reason: str) -> None:
        self.result.withheld.append(WithheldItem(kind="finding", text=sentence, cited_blocks=[provision_id], reason=reason))

    def _blocks(self, provision_id: str) -> list[str]:
        """Of the clause with its list, and of what it stands under."""
        own = [i for p in self.passage_of[provision_id].provisions for i in p.source_block_ids]
        return [i for p in self.collection.path(self.passage_of[provision_id].provision_id)[:-1] if p.kind != "opening" for i in p.source_block_ids] + own

    def _own_text(self, provision_id: str) -> str:
        """A list item with the words that lead to it, without the other items."""
        passage = self.passage_of[provision_id]
        above = {p.provision_id for p in self.collection.path(provision_id)} | {passage.provision_id}
        return " ".join([passage.above, *(" ".join(p.original_text.split()) for p in passage.provisions if p.provision_id in above)])

    def _accept(self, answer: FindingAnswer, by_id: dict[str, Passage]) -> None:
        clause, sentence, who = answer.clause.strip("[] "), answer.sentence.strip(), _bare(answer.who or "") or None
        if clause not in by_id:
            return self._withhold(clause, sentence, "it names a clause that the model was not shown")
        if not sentence:
            return self._withhold(clause, sentence, "it is empty")
        if says_not_twice(sentence):
            return self._withhold(clause, sentence, "it says \"not\" twice, so it is not clear what is forbidden")
        if _BOTH_MAY.match(sentence) and re.search(r"\beither\s+party\b", by_id[clause].words(), re.IGNORECASE):
            sentence, who = _BOTH_MAY.sub("Either party may", sentence), "Either party"  # the contract's word: each alone, not only together
        kind = kind_of(sentence)
        if who is None and (m := _EVERYONE.match(sentence)):
            who = m[1]
        if kind == "statement":
            who = None  # nobody has to do anything
        blocks = self._blocks(clause)
        problem = self.sources.support(sentence, blocks, blocks).problem
        if not problem and (name := self.sources.name_not_in(sentence, blocks, [*self.result.parties, *self.result.parties.values(), who or ""])):
            problem = f"the clause does not name \"{name}\""
        if problem:
            return self._withhold(clause, sentence, problem)

        passage, text = by_id[clause], " ".join(self.sources.texts[i] for i in blocks)
        check = party_doubts(who, sentence, text) if who else []
        check += [n.message for p in (passage.provisions[0], self.provisions[clause]) for n in p.notes if p is passage.provisions[0] or n.code != "parent_uncertain"]
        if passage.provision_id in self.cut_short:
            check.append("The list that follows it was not recognised as part of it, so this may be incomplete or wrong.")
        elif joined_by_order(passage):
            check.append("The list was taken as part of this clause because it follows it. The numbers do not show it.")
        if passage.provision_id in self.unclear:
            check.append(f"The clause is not clear: {self.unclear[passage.provision_id]}")

        def own_words(items: Sequence[str | None], what: str) -> list[str]:
            """The parts that were to be copied. What is not in the clause is left out and said."""
            given = [i.strip(" .,;") for i in items if i and i.strip(" .,;")]
            check.extend(f"A {what} was given that is not in the clause's words: \"{i[:120]}\"." for i in given if not copied(i, text))
            return [i for i in given if copied(i, text)]

        conditions, exceptions = own_words(answer.conditions, "condition"), own_words(answer.exceptions, "exception")
        if not conditions and not exceptions and (word := lost_condition(sentence, self._own_text(clause))):
            check.append(f"The clause says \"{word}\", and no condition is given here. It may be missing.")
        runs_from = next(iter(own_words([answer.runs_from], "start of the time limit")), None)
        amounts = amounts_in(sentence)
        times = [time_limit(t, runs_from) for t in own_words([answer.time], "time limit")]
        covered = " ".join([t.text for t in times] + [a.text for a in amounts if a.amount_type == "multiple"])
        times += [time_limit(f.value, None) for f in find_entities(sentence) if f.entity_type in ("date", "duration") and not copied(f.value, covered)]
        for t in times:
            if t.kind == "date":
                t.trigger = None  # a date runs from nothing
        towards = _bare(answer.to or "") or None
        if towards and (kind not in ("duty", "prohibition") or _plain(towards) == _plain(who or "") or not re.search(rf"\b{re.escape(_plain(towards))}", _plain(text))):
            towards = None
        self.findings.append(ContractFinding(
            finding_id=f"new{len(self.findings)}", provision_id=clause, number=clause_number([p.number for p in self.collection.path(clause) if p.number and p.kind != "schedule"]),
            kind=kind, party=self._role(who), towards=self._role(towards), sentence=sentence, conditions=conditions, exceptions=exceptions, times=times, amounts=amounts,
            frequency=frequency_of(sentence), pays=pays(sentence), source_block_ids=self.provisions[clause].source_block_ids,
            page_numbers=self.provisions[clause].page_numbers, check=list(dict.fromkeys(check))))

    def _role(self, who: str | None) -> str | None:
        """The contract's word for a party, and its role if the word is its name."""
        if who is None:
            return None
        known = next((role for role, name in self.result.parties.items() if _plain(who) in (_plain(role), _plain(name))), None)
        return known or who[:1].upper() + who[1:]

    def claims(self) -> list[Claim]:
        out = []
        for f in self.findings:
            passage = self.passage_of[f.provision_id]
            places = tuple(Place(p.provision_id, " ".join(p.original_text.split()), passage.above if not n else "") for n, p in enumerate(passage.provisions))
            out.append(Claim(f.sentence, f"{f.kind}{f' of the {f.party}' if f.party else ''}{f' owed to the {f.towards}' if f.towards else ''}", places))
        return out

    def compare(self, calls: LLMCallBudget, agent, progress: Callable[[str], None]) -> None:
        kept, verdicts = [], compare(agent, calls, self.claims(), self.result.document_type or "contract", progress=progress)
        for finding, verdict in zip(self.findings, verdicts, strict=True):
            if verdict.result in ("different", "not_there"):
                self._withhold(finding.provision_id, finding.sentence, f"compared with the clause, it does not mean the same: {verdict.reason}")
                continue
            finding.meaning = "compared" if verdict.result == "same" else "not_compared"
            kept.append(finding)
        self.findings = kept
        if left := [v.reason for v in verdicts if v.result == "not_compared"]:
            self.result.limitations.append(f"{len(left)} sentences were not compared with their clause: {'; '.join(dict.fromkeys(left))}.")

    # --- Putting together ---

    def _one_name(self) -> None:
        """"Sub-lessee" and "Sub Lessee/Tenant" are the Sub Lessee, if the contract also uses that word alone."""
        names: dict[str, str] = {}
        for party in [p for f in self.findings for p in (f.party, f.towards) if p]:
            if "/" not in party:
                names.setdefault(_plain(party), party)
        for f in self.findings:
            f.party, f.towards = (p and names.get(_plain(p.split("/")[0]), p) for p in (f.party, f.towards))

    def _merge_repeats(self) -> None:
        """A contract can say the same in two clauses. Merged only if party, kind, figures and conditions are the
        same and nearly every word is: two duties about one subject stay two."""
        kept: list[ContractFinding] = []
        for f in self.findings:
            words = set(_words(f.sentence).split())

            def same(g: ContractFinding) -> bool:
                other = set(_words(g.sentence).split())
                return ((f.party, f.kind, f.towards) == (g.party, g.kind, g.towards) and same_numbers(f.amounts, g.amounts) and [t.value or t.text for t in f.times] == [t.value or t.text for t in g.times]
                        and {*map(_words, f.conditions + f.exceptions)} == {*map(_words, g.conditions + g.exceptions)}
                        and len(words & other) >= 0.9 * len(words | other) and ("not" in words) == ("not" in other))
            if first := next(filter(same, kept), None):
                first.also_in.append(f.provision_id)
            else:
                kept.append(f)
        self.findings = kept

    def put_together(self) -> None:
        self._one_name()
        self._merge_repeats()
        calculate(self.findings)
        order = {p.provision_id: n for n, p in enumerate(self.collection.provisions)}
        self.findings.sort(key=lambda f: order[f.provision_id])
        for n, f in enumerate(self.findings, 1):
            f.finding_id = f"F{n:03d}"
        self.result.findings = self.findings
        refused = {i for w in self.result.withheld for i in w.cited_blocks if i in self.passage_of}
        for passage in self.todo:
            ids = {p.provision_id for p in passage.provisions}
            own = [f for f in self.findings if ids & {f.provision_id, *f.also_in}]
            first = passage.provisions[0]
            if not own:
                if ids & refused:
                    self.result.not_analysed.update({i: "What the model said about it did not pass the checks." for i in ids if i not in self.result.not_analysed})
                continue
            warnings = ["A sentence about this clause was refused by the checks, so something may be missing."] if ids & refused else []
            self.result.provisions.append(ProvisionAnalysis(
                provision_ids=[p.provision_id for p in passage.provisions], number=clause_number([p.number for p in self.collection.path(first.provision_id) if p.number and p.kind != "schedule"]),
                heading=next((p.heading for p in reversed(self.collection.path(first.provision_id)) if p.heading), None), categories=first.classification.categories,
                original_text="\n".join(p.original_text for p in passage.provisions), explanation=" ".join(f.sentence for f in own),
                terms=self.terms.get(passage.provision_id, []), finding_ids=[f.finding_id for f in own], ambiguity=self.unclear.get(passage.provision_id),
                warnings=warnings + list(dict.fromkeys(c for f in own for c in f.check)), page_numbers=sorted({n for p in passage.provisions for n in p.page_numbers})))

    def finish(self) -> ContractAnalysis:
        """A clause with "shall" or a sum of money in which nothing was found is named."""
        r = self.result
        for i in [i for i in r.without_content if i in self.passage_of and (_STRONG.search(self.provisions[i].original_text) or amounts_in(self.provisions[i].original_text))]:
            r.without_content.remove(i)
            r.not_analysed[i] = "The model found nothing in it, but its words suggest a duty, a right or a sum of money."
        if self.collection.status == "partial":
            r.limitations += self.collection.limitations
        missing = [i for i in r.not_analysed if self.provisions[i].attached_document is None]
        r.status = "nothing_found" if not r.findings else "partial" if r.limitations or missing else "complete"
        return r


def analyse_contract(document: ExtractedDocument, collection: ProvisionCollection, understanding: DocumentUnderstanding | None = None,
                     llm: BaseLLM | None = None, max_requests: int = MAX_REQUESTS, progress: Callable[[str], None] = lambda line: None) -> ContractAnalysis:
    """Everything of Phase 4. The text of the clauses goes to the configured model provider.
    `llm`: a scripted model for tests. `progress` is told before each request."""
    title = profile_of_title(collection.document_type or "")
    category = understanding.classification.category if understanding else title.category if title else "unknown"
    if category not in ("agreement", "mixed", "unknown"):
        return ContractAnalysis(document_id=collection.document_id, file_name=collection.file_name, document_type=collection.document_type, status="not_a_contract",
                                limitations=[f"This is a {collection.document_type or category}, not a contract, so it was not analysed as one."])
    analyst = Analyst(document, collection, understanding)
    agent = create_contract_analyst(llm=llm)
    calls = LLMCallBudget(max_calls=max_requests, max_wait=max_requests * MAX_WAIT_PER_REQUEST, count_refused=False)
    analyst.read(calls, agent, progress)
    analyst.compare(calls, agent, progress)
    analyst.put_together()
    result = analyst.finish()
    if result.findings:
        calls.max_calls += SUMMARY_CALLS  # whatever the reading has used up
        calls.max_wait += SUMMARY_CALLS * MAX_WAIT_PER_REQUEST
        progress("choosing the most important findings for the summary ...")
        result.summary = summarise(result, understanding, calls, agent)
    return ContractAnalysis.model_validate(result.model_dump())  # checks that every reference exists


def expected_requests(collection: ProvisionCollection) -> int:
    """Reading, a little more for comparing, and one for the summary."""
    return round(2.3 * len(batches(passages(collection)[0]))) + 1
