"""Which Act repealed this one? Read from the Acts' own repeal sections. Offline: a mock
transport; the wordings are shortened from India Code's own text."""

import httpx
import pytest

from src.tools.india_code_index import IndexUnavailable, IndiaCodeIndex, names_as_repealed

IDA, IRC = "Industrial Disputes Act, 1947", "The Industrial Relations Code, 2020"
IRC_ID = "AC_CEN_6_0_00038_2020-35_1609825400"  # newer Acts have a hyphen in their id
IRC_S104 = ("(1) The following enactments are hereby repealed, namely:\n(a) the Trade Unions Act, 1926 (16 of 1926);\n"
            "(b) the Industrial Employment (Standing Orders) Act, 1946 (20 of 1946); and\n"
            "(c) the Industrial Disputes Act, 1947 (14 of 1947).\n(2) Notwithstanding such repeal, anything done stands.")
URL = "https://indiacode.gov.in/server/api/core/items/00000000-0000-0000-0000-00000000000"


def item(n: int, **meta) -> dict:
    names = {"act": "act_name", "act_id": "act_id", "number": "section_number", "text": "section_page_note"}
    metadata = {f"dc.identifier.{names[k]}": [{"value": v}] for k, v in meta.items() if k in names}
    metadata["dc.title"] = [{"value": meta["title"]}]
    return {"_embedded": {"indexableObject": {"uuid": URL.rsplit("/", 1)[1] + str(n), "metadata": metadata}}}


def index_answering(*items, status=200, log=None) -> IndiaCodeIndex:
    def handler(request):
        if log is not None:
            log.append(request.url.params["query"])
        body = {"_embedded": {"searchResult": {"page": {"totalElements": len(items)}, "_embedded": {"objects": list(items)}}}}
        return httpx.Response(status, json=body)
    return IndiaCodeIndex(httpx.Client(transport=httpx.MockTransport(handler)))


# --- Is this Act listed as repealed? -------------------------------------------------


@pytest.mark.parametrize("text, act", [
    (IRC_S104, IDA),
    ("(1) The Consumer Protection Act, 1986 (68 of 1986) is hereby repealed.", "Consumer Protection Act, 1986"),
    ("(1) The Indian Penal Code (45 of 1860) is hereby repealed.\n(2) Notwithstanding", "Indian Penal Code, 1860"),
])
def test_an_act_listed_as_repealed_is_recognised(text, act):
    assert names_as_repealed(text, act)


@pytest.mark.parametrize("text, act", [
    # Competition Act s. 66 and ANRF Act s. 27: named after the operative words, not repealed
    ("(1) The Monopolies Act, 1969 is hereby repealed.\nProvided that notwithstanding anything contained in the "
     "Industrial Disputes Act, 1947 (14 of 1947)", IDA),
    ("(1) The Old Act, 1950 is repealed.\n(2) Cases under the Industrial Disputes Act, 1947 continue.", IDA),
    # Benami Act s. 56: one section of an Act is repealed, not the Act
    ("(1) Section 66 of the Code of Civil Procedure, 1908 (5 of 1908) and section 281A of the Income-tax Act, 1961 "
     "(43 of 1961), are hereby repealed.", "Income-tax Act, 1961"),
    ("(1) The Consumer Protection Act, 1986 (68 of 1986) is hereby repealed.", "Consumer Protection Act, 2019"),
    ("(1) This Act extends the Industrial Disputes Act, 1947.", IDA),
])
def test_an_act_only_mentioned_is_not_taken_as_repealed(text, act):
    assert not names_as_repealed(text, act)


# --- The question to India Code -----------------------------------------------


def test_replacements_come_from_the_repeal_sections():
    log = []
    found = index_answering(
        item(1, act=IRC, act_id=IRC_ID, number="104", title="Repeal and savings.", text=IRC_S104),
        item(2, act="The Competition Act, 2002", act_id="AC_X", number="66", title="Repeal and saving.",
             text="(1) The Monopolies Act is repealed. Provided that notwithstanding the Industrial Disputes Act, 1947"),
        log=log).replacements(IDA)
    assert [(r.old_act, r.new_act, r.new_act_id, r.repeal_section) for r in found] == [(IDA, IRC, IRC_ID, "104")]
    assert len(log) == 1 and "CENTRAL" in log[0] and "industrial disputes act" in log[0].lower()


def test_no_answer_is_not_the_answer_no():
    with pytest.raises(IndexUnavailable):
        index_answering(status=503).replacements(IDA)
