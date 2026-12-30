"""The one word that is meant, for a word the model chose freely. Code only, no guessing: a word that is not
known becomes "unknown"."""

import re

_KINDS = {
    "individual": "person people human man woman natural_person",
    "company": "organisation organization firm business corporation corporate bank insurer partnership llp trust society ngo entity body_corporate "
               "legal_entity association institution lender nbfc",
    "government": "government_body government_agency authority public_authority state ministry department regulator public_body statutory_body municipality",
    "court": "tribunal forum commission",
    "address": "place location city town office",
    "property": "vehicle asset land building flat plot premises goods object",
    "other": "",
    "unknown": "none null n_a unspecified",
}
_CATEGORIES = {
    "agreement": "contract deed contractual",
    "judicial": "judgment judgement order court court_document litigation",
    "correspondence": "letter notice legal_notice",
    "other_legal": "other legal statutory form declaration affidavit government",
    "mixed": "multiple several",
    "not_legal": "non_legal nonlegal",
    "unknown": "none null unclear",
}
_CERTAINTIES = {"clear": "certain sure high definite", "likely": "probable medium moderate", "unclear": "uncertain low unknown none doubtful"}


def _plain(word: str | None) -> str:
    return re.sub(r"[^a-z]+", "_", (word or "").lower()).strip("_")


def _meant(word: str | None, table: dict[str, str], otherwise: str) -> str:
    word = _plain(word)
    return next((meant for meant, others in table.items() if word == meant or word in others.split()), otherwise)


def kind_of(word: str | None) -> str:
    """individual, company, government, court, address, property, other or unknown."""
    return _meant(word, _KINDS, "unknown")


def category_of(word: str | None) -> str:
    return _meant(word, _CATEGORIES, "unknown")


def certainty_of(word: str | None) -> str:
    return _meant(word, _CERTAINTIES, "unclear")
