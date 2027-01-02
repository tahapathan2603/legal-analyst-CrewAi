"""Phase 4 in one call: ProvisionCollection (Phase 3) + DocumentUnderstanding (Phase 2) -> ContractAnalysis.

  1. passages         code    which clauses are read, each with the list that ends its sentence
  2. read_terms       model   one plain sentence for each duty, right and prohibition
  3. accept           code    the clause exists, its numbers and names are right, must / may / must not
  4. compare          model   second reading: does the sentence mean what the clause says?

A plain function and no CrewAI Flow: the steps always follow each other, so there is nothing to route.

What a failure costs: the clauses of a request that failed are listed as not analysed, with the
reason. A sentence that fails a check is withheld, never repaired.
"""

import re
from collections.abc import Callable, Sequence

from crewai.llms.base_llm import BaseLLM

from src.agents.document_analyst import create_document_analyst
from src.analysis.passages import LOST, Passage, batches, passages
from src.config.llm_errors import LLMCallBudget, LLMStopped, explain
from src.flows.document_understanding_flow import ENDS_THE_RUN, MAX_WAIT_PER_REQUEST
from src.schemas.contract_analysis import ContractAnalysis, ContractTerm, TermAnswer, TermAnswers, TermKind
from src.schemas.document import ExtractedDocument
from src.schemas.provisions import ProvisionCollection
from src.schemas.understanding import DocumentUnderstanding, WithheldItem
from src.tasks.contract_terms import contract_terms_task
from src.tasks.document_understanding import ask
from src.tasks.meaning_check import Claim, Place, compare
from src.understanding.patterns import find_entities
from src.understanding.profiles import profile_of_title
from src.understanding.sources import Sources

MAX_REQUESTS = 30  # reading and comparing together, about one a minute on the free tier
_MODAL = re.compile(r"\b(?:(?P<prohibition>(?:must|may|shall)\s+not)|(?P<right>may|need\s+not|does\s+not\s+have\s+to)|(?P<duty>must|shall))\b", re.IGNORECASE)
_CANNOT = re.compile(r"\bcan\s*not\b", re.IGNORECASE)  # only if there is no other: "if the parties cannot agree, the dispute must be referred"
_NOBODY = re.compile(r"\W*(?:neither|no|none|nobody)\b", re.IGNORECASE)
_EVERYONE = re.compile(r"(?:the\s+)?((?:either|each|both|neither)\s+part(?:y|ies)|parties)\b", re.IGNORECASE)
_STRONG = re.compile(r"\b(?:shall|must|undertakes?|agrees?\s+to|entitled|liable)\b", re.IGNORECASE)


def kind_of_term(sentence: str) -> TermKind | None:
    """The first must, may or must not decides. "Neither party may" forbids."""
    m = _MODAL.search(sentence)
    if m is None:
        return "prohibition" if _CANNOT.search(sentence) else None
    return "prohibition" if _NOBODY.match(sentence) else next(k for k, v in m.groupdict().items() if v)


def says_not_twice(sentence: str) -> bool:
    """"Neither party must not be liable" says the opposite of what is meant."""
    m = _MODAL.search(sentence)
    return bool(m and m["prohibition"] and _NOBODY.match(sentence))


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
        self.collection, self.sources = collection, Sources(document)
        self.provisions = {p.provision_id: p for p in collection.provisions}
        self.result = ContractAnalysis(document_id=collection.document_id, file_name=collection.file_name, document_type=collection.document_type, status="complete")
        for party in understanding.parties if understanding else []:
            for role in party.roles:
                if party.name and role.basis == "stated":
                    self.result.parties.setdefault(role.role.capitalize(), party.name)
        self.todo, self.result.not_analysed, self.result.nothing_found = passages(collection)
        order = [p.provision_id for p in collection.provisions]
        lost = {order[order.index(i) - 1] for i, why in self.result.not_analysed.items() if why == LOST}  # what stands before a lost item
        self.cut_short = {passage.provision_id for passage in self.todo if lost & {p.provision_id for p in passage.provisions}}
        self.passage_of = {p.provision_id: passage for passage in self.todo for p in passage.provisions}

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

        def left_out(answer: TermAnswers) -> list[str]:
            named = {i.strip("[] ") for i in [*answer.nothing, *(t.clause for t in answer.terms)]}
            left = [p.provision_id for p in batch if not any(q.provision_id in named for q in p.provisions)]
            return [f"no entry for {', '.join(left)}"] if left else []

        try:
            answer = ask(calls, "read_terms", lambda fix: contract_terms_task(agent, batch, self.result.document_type, names, fix), left_out,
                         again_if_unreadable=len(batch) == 1)
        except LLMStopped as stopped:
            if stopped.failure.kind != "invalid_output" or len(batch) == 1:
                raise
            for half in (batch[:len(batch) // 2], batch[len(batch) // 2:]):  # cut off: ask for less at a time
                self._read(calls, agent, half)
            return
        for term in answer.terms:
            self._accept(term, by_id)
        nothing, used = {i.strip("[] ") for i in answer.nothing}, {t.provision_id for t in self.result.terms} | {i for w in self.result.withheld for i in w.cited_blocks}
        for passage in batch:
            ids = [p.provision_id for p in passage.provisions]
            if used.intersection(ids):
                continue
            if nothing.intersection(ids):
                self.result.nothing_found += ids
            else:
                self.result.not_analysed.update(dict.fromkeys(ids, "The model gave no answer for it."))

    def _not_read(self, left: Sequence[Passage], reason: str) -> None:
        ids = [p.provision_id for passage in left for p in passage.provisions]
        self.result.not_analysed.update(dict.fromkeys(ids, f"Not read: {reason}"))
        self.result.limitations.append(f"{len(ids)} clauses were not read ({ids[0]} to {ids[-1]}): {reason}")

    # --- Checking ---

    def _withhold(self, provision_id: str, sentence: str, reason: str) -> None:
        self.result.withheld.append(WithheldItem(kind="term", text=sentence, cited_blocks=[provision_id], reason=reason))

    def _blocks(self, provision_id: str) -> list[str]:
        """Of the clause with its list, and of what it stands under."""
        own = [i for p in self.passage_of[provision_id].provisions for i in p.source_block_ids]
        return [i for p in self.collection.path(self.passage_of[provision_id].provision_id)[:-1] if p.kind != "opening" for i in p.source_block_ids] + own

    def _accept(self, answer: TermAnswer, by_id: dict[str, Passage]) -> None:
        clause, sentence, who = answer.clause.strip("[] "), answer.sentence.strip(), _bare(answer.who or "") or None
        if clause not in by_id:
            return self._withhold(clause, sentence, "it names a clause that the model was not shown")
        if who is None and (m := _EVERYONE.match(sentence)):
            who = m[1]
        kind = kind_of_term(sentence)
        if kind is None:
            return self._withhold(clause, sentence, "it does not say must, may or must not")
        if says_not_twice(sentence):
            return self._withhold(clause, sentence, "it says \"not\" twice, so it is not clear what is forbidden")
        blocks = self._blocks(clause)
        problem = self.sources.support(sentence, blocks, blocks).problem
        if not problem and (name := self.sources.name_not_in(sentence, blocks, [*self.result.parties, *self.result.parties.values(), who or ""])):
            problem = f"the clause does not name \"{name}\""
        if problem:
            return self._withhold(clause, sentence, problem)
        check = party_doubts(who, sentence, " ".join(self.sources.texts[i] for i in blocks)) if who else []
        passage = by_id[clause]
        check += [n.message for p in (passage.provisions[0], self.provisions[clause]) for n in p.notes]
        if passage.provision_id in self.cut_short:
            check.append("The list that follows it was not recognised as part of it, so this may be incomplete or wrong.")
        found = find_entities(sentence)
        known = next((role for role in self.result.parties if who and role.casefold() == who.casefold()), None)
        self.result.terms.append(ContractTerm(
            provision_id=clause, number=clause_number([p.number for p in self.collection.path(clause) if p.number and p.kind != "schedule"]),
            party=known or (who[:1].upper() + who[1:] if who else None), kind=kind, sentence=sentence,
            times=[f.value for f in found if f.entity_type in ("date", "duration")], amounts=[f.value for f in found if f.entity_type in ("amount", "percentage")],
            source_block_ids=self.provisions[clause].source_block_ids, page_numbers=self.provisions[clause].page_numbers, check=list(dict.fromkeys(check))))

    def claims(self) -> list[Claim]:
        words = {"duty": "duty", "right": "right", "prohibition": "prohibition"}
        out = []
        for t in self.result.terms:
            passage = self.passage_of[t.provision_id]
            places = tuple(Place(p.provision_id, " ".join(p.original_text.split()), passage.above if not n else "") for n, p in enumerate(passage.provisions))
            out.append(Claim(t.sentence, f"{words[t.kind]}{f' of the {t.party}' if t.party else ''}", places))
        return out

    def compare(self, calls: LLMCallBudget, agent, progress: Callable[[str], None]) -> None:
        kept, verdicts = [], compare(agent, calls, self.claims(), self.result.document_type or "contract", progress=progress)
        for term, verdict in zip(self.result.terms, verdicts, strict=True):
            if verdict.result in ("different", "not_there"):
                self._withhold(term.provision_id, term.sentence, f"compared with the clause, it does not mean the same: {verdict.reason}")
                continue
            term.meaning = "compared" if verdict.result == "same" else "not_compared"
            kept.append(term)
        self.result.terms = kept
        if left := [v.reason for v in verdicts if v.result == "not_compared"]:
            self.result.limitations.append(f"{len(left)} sentences were not compared with their clause: {'; '.join(dict.fromkeys(left))}.")

    def _one_name(self) -> None:
        """"Sub-lessee" and "Sub Lessee/Tenant" are the Sub Lessee, if the contract also uses that word alone."""
        names: dict[str, str] = {}
        for t in self.result.terms:
            if t.party and "/" not in t.party:
                names.setdefault(_plain(t.party), t.party)
        for t in self.result.terms:
            if t.party:
                t.party = names.get(_plain(t.party.split("/")[0]), t.party)

    def finish(self) -> ContractAnalysis:
        """A clause whose sentences were all refused is named. So is one with "shall" in which nothing was found."""
        self._one_name()
        r = self.result
        with_terms = {p.provision_id for t in r.terms for p in self.passage_of[t.provision_id].provisions}
        for w in r.withheld:
            for p in self.passage_of[w.cited_blocks[0]].provisions if w.cited_blocks[0] in self.passage_of else ():
                if p.provision_id not in with_terms:
                    r.not_analysed.setdefault(p.provision_id, "What the model said about it did not pass the checks.")
        for i in [i for i in r.nothing_found if i in self.passage_of and _STRONG.search(self.provisions[i].original_text)]:
            r.nothing_found.remove(i)
            r.not_analysed[i] = "The model found no duty or right in it, but its words suggest one."
        if self.collection.status == "partial":
            r.limitations += self.collection.limitations
        missing = [i for i in r.not_analysed if self.provisions[i].attached_document is None]
        r.status = "nothing_found" if not r.terms else "partial" if r.limitations or missing else "complete"
        return r


def analyse_contract(document: ExtractedDocument, collection: ProvisionCollection, understanding: DocumentUnderstanding | None = None,
                     llm: BaseLLM | None = None, max_requests: int = MAX_REQUESTS, progress: Callable[[str], None] = lambda line: None) -> ContractAnalysis:
    """Everything of Phase 4. The text of the clauses goes to the configured model provider.
    `llm`: a scripted model for tests. `progress` is told before each request."""
    title = profile_of_title(collection.document_type or "")
    category = understanding.classification.category if understanding else title.category if title else "unknown"
    if category not in ("agreement", "mixed", "unknown"):
        return ContractAnalysis(document_id=collection.document_id, file_name=collection.file_name, document_type=collection.document_type, status="not_a_contract",
                                limitations=[f"This is a {collection.document_type or category}, not a contract, so it was not read for the duties and rights of parties."])
    analyst = Analyst(document, collection, understanding)
    agent = create_document_analyst(llm=llm)
    calls = LLMCallBudget(max_calls=max_requests, max_wait=max_requests * MAX_WAIT_PER_REQUEST, count_refused=False)
    analyst.read(calls, agent, progress)
    analyst.compare(calls, agent, progress)
    return analyst.finish()


def expected_requests(collection: ProvisionCollection) -> int:
    """Reading, and about as much again for comparing."""
    return 2 * len(batches(passages(collection)[0]))
