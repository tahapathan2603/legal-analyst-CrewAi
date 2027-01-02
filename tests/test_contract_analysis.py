"""Phase 4 offline: made-up contracts, and answers written by hand instead of a model. Tested is the
program: no clause is skipped silently, and a sentence with a wrong figure, party or clause is refused."""

import json
import re

import pytest

import scripts.analyse_contract as script
from src.agents.document_analyst import ANSWER_RESERVE, create_document_analyst
from src.analysis.engine import analyse_contract, clause_number, kind_of_term, party_doubts
from src.analysis.passages import PASSAGE_TOKENS, batches, passages
from src.provisions.engine import identify_provisions
from src.tasks.contract_terms import contract_terms_task
from src.tasks.document_understanding import request_tokens
from tests.document_samples import judgment, rent_agreement
from tests.provision_samples import supply_agreement
from tests.test_document_understanding import DAY_USED_UP, refused
from tests.test_legal_researcher import ScriptedLLM
from tests.understanding_samples import extracted, pdf

PAY = ("2.1 The Client", "Client", "The Client must pay half of the price within ten days of signing.")
LEAVE = ("4.1 Either party", "Either party", "Either party may terminate this Agreement by thirty days' notice.")
SECRET = ("5.1 The Contractor", "Contractor", "The Contractor must keep the Client's drawings secret.")
LATE = ("2.2 A payment", None, "A payment that is late must carry interest at 10 per cent a year.")


def terms(*items, nothing=True):
    """(words of the clause, who, sentence). The other clauses: nothing, or left out."""
    def reply(prompt: str) -> str:
        ids = re.findall(r"^\[(P\d+)\]", prompt, re.MULTILINE)
        at = {words: next((i for i, line in re.findall(r"^\[(P\d+)\](.*)$", prompt, re.MULTILINE) if words in line), None) for words, *_ in items}
        found = [{"clause": at[w], "who": who, "sentence": s} for w, who, s in items if at[w]]
        return json.dumps({"terms": found, "nothing": [i for i in ids if i not in {f["clause"] for f in found}] if nothing else []})
    return reply


def analysed(data, *replies, differs=(), **more):
    document = extracted(data)
    llm = ScriptedLLM(list(replies), differs=differs)
    return analyse_contract(document, identify_provisions(document), llm=llm, **more), llm


def supply(*items, **more):
    return analysed(supply_agreement(), *[terms(*items)] * 3, **more)


# --- What is read ----------------------------------------------------------------------------------------------------

def test_a_clause_is_read_with_the_list_that_ends_its_sentence():
    collection = identify_provisions(extracted(supply_agreement()))
    read, _, nothing = passages(collection)
    first = read[0]
    assert [p.number for p in first.provisions] == ["2.1", "(a)", "(b)", "(i)", "(ii)"] and first.above == "2 PAYMENT"
    words = {i: collection.get(i).original_text for i in nothing}
    assert any("SCHEDULE II" in w for w in words.values()) and not any("shall" in w for w in words.values())


@pytest.mark.parametrize("make", [supply_agreement, rent_agreement])
def test_every_clause_ends_in_exactly_one_list(make):
    document = extracted(make())
    collection = identify_provisions(document)
    r, _ = analysed(make(), *[terms()] * 9)
    read, left, nothing = passages(collection)
    once = [p.provision_id for passage in read for p in passage.provisions] + list(left) + nothing
    assert sorted(once) == sorted(p.provision_id for p in collection.provisions)
    assert {*r.nothing_found, *r.not_analysed} == set(once) and not set(r.nothing_found) & set(r.not_analysed)


def test_a_very_long_list_is_cut_between_its_items_and_keeps_its_sentence():
    items = "\n".join(f"({c}) the payment of charge {c} " + "and of every further sum that is due under it " * 20 + ";" for c in "abcdefghjklmnop")
    read, left, _ = passages(identify_provisions(extracted(pdf("LOAN AGREEMENT\n1. The Borrower shall be liable for:", items))))
    assert len(read) > 1 and not left and max(p.tokens() for p in read) <= PASSAGE_TOKENS
    assert all("The Borrower shall be liable for" in p.text() for p in read)


def test_every_request_fits_the_free_tier():
    agent = create_document_analyst(llm=ScriptedLLM([]))
    clauses = "\n".join(f"{n}. The Tenant shall " + "pay every sum that is due " * 30 + "." for n in range(1, 30))
    for batch in batches(passages(identify_provisions(extracted(pdf("RENT AGREEMENT", clauses))))[0]):
        assert request_tokens(contract_terms_task(agent, batch, "rental agreement", "x" * 300, "y" * 1500), agent) + ANSWER_RESERVE <= 8000


# --- What is accepted ------------------------------------------------------------------------------------------------------

def test_duties_and_rights_by_party_with_clause_page_and_time():
    r, llm = supply(PAY, LEAVE, SECRET, LATE)
    pay, = r.of("Client", "duty")
    assert (pay.number, pay.page_numbers, pay.times, pay.meaning) == ("2.1", [1], ["ten days"], "compared")
    assert r.of("Either party", "right")[0].times == ["thirty days"] and r.of(None, "duty")[0].amounts == ["10 per cent a year"]
    assert "(b) the other half when the Works are complete" in llm.meaning_prompts[0]  # compared with the whole clause
    assert "duty of the Client: The Client must pay" in llm.meaning_prompts[0]


@pytest.mark.parametrize("sentence, kind", [
    ("The Tenant must pay.", "duty"), ("The Tenant must not sublet.", "prohibition"), ("The Lender may sell it.", "right"), ("The Lender need not tell anyone.", "right"),
    ("The Tenant cannot assign it.", "prohibition"), ("The Tenant must pay, and may not wait.", "duty"), ("The rent is high.", None), ("If the parties cannot agree, the dispute must be referred.", "duty"),
    ("Neither party may terminate.", "prohibition")])
def test_the_kind_is_read_from_the_sentence(sentence, kind):
    assert kind_of_term(sentence) == kind


@pytest.mark.parametrize("numbers, shown", [(["2", "2.1", "(a)"], "2.1 (a)"), (["2", "21"], "2 21"), (["4.", "4.1"], "4.1"), ([], None)])
def test_a_clause_number_is_as_short_as_it_can_be(numbers, shown):
    assert clause_number(numbers) == shown


@pytest.mark.parametrize("who, sentence, clause, doubt", [
    ("Sub\u2011lessee", "The Sub\u2011lessee must pay.", "The Sub Lessee shall pay.", None),
    ("Sub Lessee/Tenant", "The Sub Lessee/Tenant must pay.", "The Tenant shall pay.", None),
    ("Both parties", "Both parties must not end it.", "Neither Party shall terminate it.", None),
    ("Lender", "If the Borrower defaults, the Lender may sell it.", "The Lender may sell it if the Borrower defaults.", None),
    ("Lender", "The Borrower must pay the Lender and the bank its costs.", "The Borrower shall pay the Lender.", "does not start with"),
    ("Client", "The Client must pay.", "The sum shall be paid.", "does not name the Client"),
    ("Sub Lessor", "The Sub Lessor must acquire it.", "The Sub Lessor may resume it and the Lessor shall acquire it.", "check which"),
    ("Lessor", "The Lessor must acquire it.", "The Sub Lessor may resume it and the Lessor shall acquire it.", "check which"),
    ("Sub Lessor", "The Sub Lessor may enter.", "The Sub Lessor may enter.", None)])
def test_when_to_check_who_is_meant(who, sentence, clause, doubt):
    doubts = party_doubts(who, sentence, clause)
    assert (doubts == []) if doubt is None else any(doubt in d for d in doubts)


def test_one_party_written_in_several_ways_is_listed_once():
    data = pdf("SUB-LEASE DEED", "1. The Sub Lessee shall pay the rent.", "2. The Sub-lessee shall insure the flat.", "3. The Sub Lessee/Tenant shall pay by cheque.", "4. NBCC/MoHUA may revise the charges.")
    r, _ = analysed(data, *[terms(("1. The", "Sub Lessee", "The Sub Lessee must pay the rent."), ("2. The", "Sub-lessee", "The Sub-lessee must insure the flat."),
                                  ("3. The", "Sub Lessee/Tenant", "The Sub Lessee/Tenant must pay by cheque."), ("4. NBCC", "NBCC/MoHUA", "NBCC/MoHUA may revise the charges."))] * 2)
    assert [t.party for t in r.terms] == ["Sub Lessee"] * 3 + ["NBCC/MoHUA"]


def test_either_party_is_somebody():
    r, _ = supply((LEAVE[0], None, LEAVE[2]))
    assert r.terms[0].party == "Either party"


@pytest.mark.parametrize("item, reason", [
    (("2.1 The Client", "Client", "The Client must pay half of the price within twenty days."), "do not say"),
    (("4.1 Either party", "Either party", "Either party may validly terminate this Agreement."), "legal conclusion"),
    (("4.1 Either party", "Ramesh Kumar", "Ramesh Kumar may terminate this Agreement."), "not in the document"),
    (("4.1 Either party", "Either party", "This Agreement ends by notice."), "must, may or must not"),
    (("4.1 Either party", None, "Neither party must not terminate this Agreement."), "twice"),
])
def test_a_wrong_sentence_is_refused_and_its_clause_is_named(item, reason):
    r, _ = supply(item)
    assert r.terms == [] and reason in r.withheld[0].reason
    assert "did not pass" in r.not_analysed[r.withheld[0].cited_blocks[0]]


def test_a_sentence_about_a_clause_that_was_not_shown_is_refused():
    r, _ = analysed(supply_agreement(), *[json.dumps({"terms": [{"clause": "P0999", "who": None, "sentence": "The Client must pay."}], "nothing": []})] * 4)
    assert r.terms == [] and "not shown" in r.withheld[0].reason and r.status == "nothing_found"


def test_a_sentence_that_means_something_else_is_refused_by_the_second_reading():
    wrong = "The Client must not pay half of the price within ten days of signing."
    r, _ = supply((PAY[0], "Client", wrong), LEAVE, differs={wrong: ("different", "the Client has to pay")})
    assert [t.party for t in r.terms] == ["Either party"] and "the Client has to pay" in r.withheld[0].reason
    assert r.status == "partial"


def test_a_party_the_clause_does_not_name_is_marked():
    r, _ = supply((LATE[0], "Client", "The Client must pay interest at 10 per cent a year on a late payment."))
    assert "does not name the Client" in r.terms[0].check[0]


# --- What is not hidden ------------------------------------------------------------------------------------------------------

def test_a_clause_with_shall_in_which_nothing_was_found_is_named():
    r, _ = supply(PAY)
    why = [w for i, w in r.not_analysed.items()]
    assert any("its words suggest one" in w for w in why) and r.status == "partial"


def test_a_clause_without_an_answer_is_asked_again_and_then_named():
    r, llm = analysed(supply_agreement(), *[terms(PAY, nothing=False)] * 4)
    assert "no entry for" in llm.prompts[1] and "The model gave no answer for it." in r.not_analysed.values()


def test_the_daily_limit_loses_no_clause_silently():
    r, _ = analysed(supply_agreement(), refused(429, DAY_USED_UP))
    assert r.terms == [] and r.status == "nothing_found" and "were not read" in r.limitations[0]


def test_what_could_not_be_compared_is_kept_and_marked():
    r, _ = analysed(supply_agreement(), terms(PAY), refused(429, DAY_USED_UP), differs=None)
    assert r.terms[0].meaning == "not_compared" and r.status == "partial" and any("not compared" in limit for limit in r.limitations)


def test_an_answer_that_was_cut_off_is_asked_for_in_halves():
    r, llm = analysed(supply_agreement(), "{\"terms\": [", terms(PAY), terms(LEAVE))
    assert len(llm.prompts) == 3 and {t.party for t in r.terms} == {"Client", "Either party"}


def test_a_judgment_is_not_read_as_a_contract():
    r, llm = analysed(judgment())
    assert r.status == "not_a_contract" and llm.prompts == [] and "not a contract" in r.limitations[0]


# --- The command ------------------------------------------------------------------------------------------------------------------

def test_a_dry_run_sends_nothing_and_the_output_is_plain(tmp_path, monkeypatch, capsys):
    file = tmp_path / "works.pdf"
    file.write_bytes(supply_agreement())
    monkeypatch.setattr("sys.argv", ["x", str(file), "--dry-run"])
    assert script.main() == 0 and "requests" in capsys.readouterr().out
    llm = ScriptedLLM([terms(PAY, LEAVE)] * 2)
    monkeypatch.setattr(script, "analyse_contract", lambda *a, **k: analyse_contract(*a, **{**k, "llm": llm}))
    monkeypatch.setattr("sys.argv", ["x", str(file), "--json", str(tmp_path / "out.json")])
    assert script.main() == 0
    shown = capsys.readouterr().out
    assert "CLIENT\n  MUST\n    - The Client must pay half" in shown and "READ THESE YOURSELF" in shown and "╭" not in shown
    assert json.loads((tmp_path / "out.json").read_text())["terms"][0]["party"] == "Client"


def test_items_whose_sentence_was_lost_are_named():
    """"3. Any claims by third party" counts from one again below 15.3, so Phase 3 does not know where it belongs."""
    text = ("RENT AGREEMENT\n15. INDEMNITY\n15.3 The Tenant shall indemnify the Owner against loss arising from:", "1. Any breach by the Tenant;\n2. Any damage to the flat;\n3. Any claims by third parties.")
    collection = identify_provisions(extracted(pdf(*text)))
    lost = [p for p in collection.provisions if any(n.code == "parent_uncertain" for n in p.notes)]
    _, left, nothing = passages(collection)
    r, _ = analysed(pdf(*text), *[terms(("15.3 The Tenant", "Tenant", "The Tenant must indemnify the Owner against loss."))] * 2)
    assert "may be incomplete" in r.terms[0].check[0]  # the clause that lost them says so
    assert lost and all("not recognised" in left[p.provision_id] for p in lost) and not {p.provision_id for p in lost} & set(nothing)
