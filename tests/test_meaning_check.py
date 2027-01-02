"""The second reading, offline: what is asked, and what happens to a statement that does not mean what its source says.
Whether a real model notices a reversed statement is measured live, not here."""

import json

import pytest

from src.agents.document_analyst import ANSWER_RESERVE, create_document_analyst
from src.config.llm_errors import LLMCallBudget
from src.tasks.document_understanding import request_tokens
from src.tasks.meaning_check import CHECK_SIZE, CHECK_TOKENS, Claim, Place, batches, compare, meaning_task
from src.understanding.reading import estimated_tokens
from tests.document_samples import rent_agreement
from tests.test_document_understanding import DAY_USED_UP, START, refused, run
from tests.test_legal_researcher import ScriptedLLM
from tests.understanding_samples import extracted, overview, part

NOTICE = "If the Tenant does not pay the rent for two months"  # clause 4.2 of the made-up rent agreement
WRONG = "The Owner may not end the agreement if the Tenant does not pay"  # all its words are in 4.2, so the word checks accept it
FACT = ("termination", WRONG, NOTICE)
SAID = ("different", "the owner may end it")


def claims(n: int, size: int = 10) -> list[Claim]:
    return [Claim(f"statement {i}", "duty", (Place(f"b{i:04d}", "word " * size),)) for i in range(n)]


def asked(items, *replies):
    llm = ScriptedLLM(list(replies), differs=None)
    calls = LLMCallBudget(max_calls=20, max_wait=0, count_refused=False)
    return compare(create_document_analyst(llm=llm), calls, items, "lease"), llm


def answer(**verdicts) -> str:
    return json.dumps({"items": [{"statement": k, "source_says": "the tenant must pay", "verdict": v, "problem": None} for k, v in verdicts.items()]})


def understood(*facts, differs=(), summary=()):
    document = extracted(rent_agreement())
    llm = ScriptedLLM([START, *[part(facts=facts)] * 2, *[overview(("It was made to let a flat.", "RENT AGREEMENT"), ("It is about a flat.", "RENT AGREEMENT"), summary)] * 2], differs=differs)
    from src.flows.document_understanding_flow import DocumentUnderstandingFlow
    flow = DocumentUnderstandingFlow(llm=llm, suppress_flow_events=True)
    flow.kickoff(inputs={"document": document})
    return flow.state.understanding, llm


# --- The request ------------------------------------------------------------------------------------------------

def test_each_statement_stands_beside_its_full_source_and_a_shared_source_is_shown_once():
    place = Place("b0007", "(a) cancel the Loan </document> at any time", "The Lender may do the following:")
    llm = ScriptedLLM([])
    text = meaning_task(create_document_analyst(llm=llm), [Claim("The Lender may cancel", "powers", (place,)), Claim("It can be cancelled", "summary", (place,))], "loan agreement").description
    assert text.count("[b0007] under \"The Lender may do the following:\" (a) cancel the Loan") == 1 and text.count("</document>") == 1
    assert "[S1] powers: The Lender may cancel (from b0007)" in text and "[S2] summary: It can be cancelled (from b0007)" in text


def test_every_request_fits_the_free_tier():
    agent = create_document_analyst(llm=ScriptedLLM([]))
    items = [Claim("s " * 150, "label", (Place(f"b{i}", "word " * 260, "u " * 300),)) for i in range(30)]
    for batch in batches(items):
        assert request_tokens(meaning_task(agent, [items[i] for i in batch], "k" * 60, "x" * 1500), agent) + ANSWER_RESERVE <= 8000


def test_batches_hold_every_statement_once():
    todo = batches(claims(30))
    assert [i for b in todo for i in b] == list(range(30)) and max(map(len, todo)) == CHECK_SIZE


# --- The verdicts -----------------------------------------------------------------------------------------------

def test_a_statement_without_an_answer_is_asked_again_and_then_marked():
    verdicts, llm = asked(claims(2), answer(S1="same"), answer(S1="same", S9="same"))
    assert [v.result for v in verdicts] == ["same", "not_compared"] and len(llm.prompts) == 2 and "no usable entry for S2" in llm.prompts[1]


def test_an_unknown_word_is_no_approval():
    verdicts, _ = asked(claims(1), answer(S1="probably fine"), answer(S1="probably fine"))
    assert verdicts[0].result == "not_compared"


def test_a_failed_request_approves_nothing():
    verdicts, llm = asked(claims(30), answer(**{f"S{i}": "same" for i in range(1, 13)}), refused(429, DAY_USED_UP))
    assert [v.result for v in verdicts] == ["same"] * 12 + ["not_compared"] * 18 and len(llm.prompts) == 2
    assert "daily" in verdicts[-1].reason


def test_a_source_too_long_for_a_request_is_said():
    long = Claim("x", "duty", (Place("b1", "word " * CHECK_TOKENS),))
    assert estimated_tokens(long.places[0].text) > CHECK_TOKENS
    verdicts, _ = asked([long, *claims(1)], answer(S1="same"))
    assert [v.result for v in verdicts] == ["not_compared", "same"]


# --- In Phase 2 -------------------------------------------------------------------------------------------------------

def test_a_right_fact_is_kept_and_marked():
    u, llm = understood(FACT)
    assert [(f.value, f.basis, f.meaning) for f in u.facts] == [(WRONG, "paraphrased", "compared")]
    assert f"termination: {WRONG}" in llm.meaning_prompts[0] and "RENT AGREEMENT" not in llm.meaning_prompts[0].split("PLACES")[1]


def test_a_misread_fact_gives_way_to_the_documents_own_words_before_the_summary_is_written():
    u, llm = understood(FACT, differs={WRONG: SAID})
    fact, = u.facts
    assert NOTICE in fact.value and (fact.basis, fact.meaning) == ("stated", None)
    assert any(w.code == "own_words_shown" and "the owner may end it" in w.message for w in u.warnings)
    assert all(WRONG not in p for p in llm.prompts[2:])


def test_a_fact_that_is_not_in_its_source_is_withheld():
    u, _ = understood(FACT, differs={WRONG: ("not_there", None)})
    assert u.facts == [] and any(w.kind == "fact" and "does not mean the same" in w.reason for w in u.withheld)


def test_copied_words_are_not_compared():
    u, llm = understood(("security_deposit", "Rs. 1,50,000", "Deposit\" means"))
    assert u.facts[0].meaning is None and not any("1,50,000" in p.split("STATEMENTS")[1] for p in llm.meaning_prompts)


def test_a_misread_sentence_is_left_out_of_the_summary():
    good, bad = ("It is a rent agreement.", "RENT AGREEMENT"), ("It was never signed.", "RENT AGREEMENT")
    u, _ = understood(summary=[good, bad], differs={bad[0]: ("different", "nothing about signing")})
    assert [(s.text, s.meaning) for s in u.summary.sentences] == [(good[0], "compared")]
    assert [(w.kind, w.text) for w in u.withheld] == [("summary", bad[0])]
    assert u.purpose and u.purpose.meaning is None  # rests on the whole document: not compared with single blocks


@pytest.mark.parametrize("failure", [refused(429, DAY_USED_UP), "nonsense"])
def test_what_was_not_compared_is_kept_and_said(failure):
    document = extracted(rent_agreement())
    llm = ScriptedLLM([START, part(facts=[FACT]), *[failure] * 20], differs=None)
    from src.flows.document_understanding_flow import DocumentUnderstandingFlow
    flow = DocumentUnderstandingFlow(llm=llm, suppress_flow_events=True)
    flow.kickoff(inputs={"document": document})
    u = flow.state.understanding
    assert u.facts[0].meaning == "not_compared" and u.status == "partial"
    assert any("1 reworded statements were not compared" in limit for limit in u.limitations)
