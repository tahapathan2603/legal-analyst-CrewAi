"""Phase 3 in one call: ExtractedDocument (Phase 1) + DocumentUnderstanding (Phase 2) -> ProvisionCollection.

  1. find_provisions   code      where each begins and ends, its number, heading, parent, schedule
  2. by_code           code      the subject, where heading and words agree
  3. Clause Analyst    model     the subject of the rest, up to 20 provisions in a request
  4. from_parent       code      an item that only ends its parent's sentence has its parent's subject

Steps 1, 2 and 4 are free and send nothing. Step 3 runs only with `use_model`. A plain function and
no CrewAI Flow: the steps always follow each other, so there is nothing to route.

What a failure costs: the provisions of a request that failed stay unclassified, with the reason.
Finding them does not depend on the model, so none is lost.
"""

import re
from itertools import groupby
from typing import NamedTuple

from crewai.llms.base_llm import BaseLLM

from src.agents.clause_analyst import create_clause_analyst
from src.config.llm_errors import LLMCallBudget, LLMStopped, explain
from src.flows.document_understanding_flow import ENDS_THE_RUN, MAX_WAIT_PER_REQUEST
from src.provisions.boundaries import document_profile, find_provisions
from src.provisions.categories import MAX_CATEGORIES, OTHER, Kind, by_code, from_parent, is_fragment, kinds_for
from src.schemas.document import ExtractedDocument
from src.schemas.provisions import Provision, ProvisionAnswer, ProvisionAnswers, ProvisionClassification, ProvisionCollection
from src.schemas.understanding import DocumentUnderstanding
from src.tasks.document_understanding import ask
from src.tasks.provision_classification import Shown, batches, provision_classification_task, show
from src.understanding.profiles import PROFILES

MAX_REQUESTS = 12  # up to about 240 provisions, and about a minute each on the free tier
NOT_ASKED = "Its heading and words alone do not show the subject. The model was not asked."


class Batch(NamedTuple):
    """What goes into one request: provisions of one document, and the categories of that kind of document."""

    document_type: str | None
    kinds: tuple[Kind, ...]
    items: list[Shown]


class Classifier:
    """Fills in `classification` of every provision and schedule. Openings and signatures need none: their kind says it."""

    def __init__(self, document: ExtractedDocument, collection: ProvisionCollection, understanding: DocumentUnderstanding | None = None):
        self.collection = collection
        profile, name = document_profile(document, understanding)
        self.kinds: dict[str | None, tuple[Kind, ...]] = {None: kinds_for(profile.key, profile.category)}  # by attached document; None: the main one
        self.names: dict[str | None, str | None] = {None: name}
        for part in understanding.classification.parts if understanding else []:
            self.kinds[part.document_type] = kinds_for(part.profile, PROFILES[part.profile].category)
            self.names[part.document_type] = part.document_type
        self.to_do = [p for p in collection.provisions if p.kind in ("provision", "schedule")]

    def with_code(self) -> None:
        for p in self.to_do:  # parents come first
            p.classification = by_code(p, self.collection, self.kinds[p.attached_document]) or ProvisionClassification(note=NOT_ASKED)

    def undecided(self) -> list[Provision]:
        """What the model is asked. A fragment waits for its parent."""
        return [p for p in self.to_do if not p.classification.categories and not is_fragment(p)]

    def batches(self) -> list[Batch]:
        return [Batch(self.names[which], self.kinds[which], items)
                for which, group in groupby(self.undecided(), key=lambda p: p.attached_document)
                for items in batches([show(p, self.collection) for p in group])]

    def fragments(self) -> None:
        for p in self.to_do:
            if not p.classification.categories and is_fragment(p):
                p.classification = from_parent(p, self.collection) or p.classification

    def with_model(self, llm: BaseLLM | None, max_requests: int, verbose: bool = False) -> LLMCallBudget:
        todo = self.batches()
        most = 2 * min(len(todo), max_requests) + 2  # a request may be asked again
        calls = LLMCallBudget(max_calls=most, max_wait=most * MAX_WAIT_PER_REQUEST, count_refused=False)
        if not todo:
            return calls
        analyst = create_clause_analyst(llm=llm, verbose=verbose)
        why, failed = f"The limit of {max_requests} requests was reached before it.", 0
        for n, batch in enumerate(todo):
            if n >= max_requests:
                self._not_classified(todo[n:], why)
                break
            try:
                self._ask(calls, analyst, batch)
                failed = 0
            except LLMStopped as stopped:
                reason, failed = explain(stopped.failure), failed + (stopped.failure.kind != "invalid_output")
                if stopped.failure.kind in ENDS_THE_RUN or failed >= 2:
                    self._not_classified(todo[n:], reason)
                    break
                self._not_classified([batch], reason)
        return calls

    def _ask(self, calls: LLMCallBudget, analyst, batch: Batch) -> None:
        wanted = {i.provision_id: i for i in batch.items}
        found: dict[str, ProvisionAnswer] = {}

        def missing(answer: ProvisionAnswers) -> list[str]:
            """Ids that were not given are ignored; ids that were not answered are asked for again."""
            found.update({a.provision_id.strip("[] "): a for a in answer.items if a.provision_id.strip("[] ") in wanted and a.categories})
            return [f"no entry for {', '.join(left)}"] if (left := [i for i in wanted if i not in found]) else []

        missing(ask(calls, "classify_provisions", lambda fix: provision_classification_task(
            analyst, batch.items, batch.kinds, batch.document_type, self.collection.called, fix), missing))
        for provision_id, item in wanted.items():
            self.collection.get(provision_id).classification = accept(found.get(provision_id), batch.kinds, item.shortened)

    def _not_classified(self, left: list[Batch], reason: str) -> None:
        ids = [i.provision_id for batch in left for i in batch.items]
        for i in ids:
            self.collection.get(i).classification = ProvisionClassification(note=f"Not classified: {reason}")
        self.collection.limitations.append(f"{len(ids)} provisions were not classified ({ids[0]} to {ids[-1]}): {reason}")


def accept(answer: ProvisionAnswer | None, kinds: tuple[Kind, ...], shortened: bool = False) -> ProvisionClassification:
    """The model's words, put into the categories that exist. One it made up becomes 'other', with that word as subject."""
    if answer is None:
        return ProvisionClassification(note="Not classified: the model gave no answer for it.")
    known = {k.key for k in kinds}
    given = [re.sub(r"\W+", "_", c.strip().lower()).strip("_") for c in answer.categories]
    fits = list(dict.fromkeys(c for c in given if c in known))[:MAX_CATEGORIES]
    if fits:
        note = "The model was not sure." if not answer.certain else "Long: classified from its beginning and end." if shortened else None
        return ProvisionClassification(categories=fits, basis="model", certain=answer.certain, note=note)
    subject = (answer.subject or next((c.replace("_", " ") for c in given if c not in ("", OTHER)), "")).strip()[:60] or None
    return ProvisionClassification(categories=[OTHER], basis="model", certain=False, subject=subject, note="None of the known categories fits.")


def identify_provisions(document: ExtractedDocument, understanding: DocumentUnderstanding | None = None, use_model: bool = False,
                        llm: BaseLLM | None = None, max_requests: int = MAX_REQUESTS) -> ProvisionCollection:
    """Everything of Phase 3. With `use_model`, the text of undecided provisions goes to the configured model provider.
    `llm`: a scripted model for tests."""
    collection = find_provisions(document, understanding)
    classifier = Classifier(document, collection, understanding)
    classifier.with_code()
    if use_model:
        classifier.with_model(llm, max_requests)
    classifier.fragments()
    return collection
