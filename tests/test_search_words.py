"""The words each Act is matched with come only from the parts of the plan about it. Offline."""

import itertools
import re

import pytest

from src.guardrails.research_plan import names_act
from src.schemas.research_plan import ResearchPlan
from src.tasks.search_words import MAX_TERMS, act_question_words, act_terms
from tests.acts import FIXTURES, ICA, RERA, lead

# Made-up Acts and vocabulary, so nothing here depends on real sections.
FISH, KITES, BELLS = "Fisheries Licensing Act, 1950", "Kite Safety Act, 1960", "Bell Foundry Act, 1970"


def question(n, text, issue="I1"):
    return {"question_id": f"Q{n}", "question": text, "related_issue_ids": [issue], "priority": "high",
            "source_types": ["statute"]}


@pytest.fixture
def three_issue_plan(plan_data) -> ResearchPlan:
    plan_data["provision_leads"] = [
        lead(FISH, reason="Trawler permits and netting quotas."),
        lead(KITES, reason="Glass-coated string injuring cyclists."),
        lead(BELLS, "12", "analyst_suggestion", reason="Bronze casting standards."),
    ]
    plan_data["research_questions"] = [
        question(1, "Does the Fisheries Licensing Act limit trawler tonnage?"),        # names its Act
        question(2, "What penalty follows when coated string wounds a pedestrian?"),   # names none: shares KITES' words
        question(3, "Which alloy ratios are allowed in bronze casting?"),              # names none: shares BELLS' words
    ]
    plan_data["key_concepts"] = ["netting seasons", "string manufacturers", "casting moulds",
                                 "wrongful dismissal", "quotas on bronze"]  # last two: no Act / two Acts equally
    return ResearchPlan.model_validate(plan_data)


def terms_of(plan) -> dict[str, list[str]]:
    return {l.act: act_terms(plan, l.act, max_terms=50) for l in plan.provision_leads}


def test_each_act_gets_only_its_own_vocabulary(three_issue_plan):
    terms = {act: set(t) for act, t in terms_of(three_issue_plan).items()}
    assert {"trawler", "netting", "tonnage", "season"} <= terms[FISH]
    assert {"string", "cyclist", "pedestrian", "manufacturer"} <= terms[KITES]
    assert {"bronze", "casting", "alloy", "mould"} <= terms[BELLS]
    for a, b in itertools.combinations(terms.values(), 2):
        assert not a & b


def test_concepts_of_no_act_or_of_several_are_left_out(three_issue_plan):
    everything = set(itertools.chain(*terms_of(three_issue_plan).values()))
    assert not {"wrongful", "dismissal"} & everything
    fish, bells = terms_of(three_issue_plan)[FISH], terms_of(three_issue_plan)[BELLS]
    assert "bronze" not in fish and "quota" not in bells  # "quotas on bronze" fits both equally


def test_another_issues_text_cannot_change_an_acts_terms(three_issue_plan):
    """Add a whole unrelated issue (Act, question, concept): the other Acts' terms stay the same."""
    before = terms_of(three_issue_plan)
    data = three_issue_plan.model_dump()
    data["provision_leads"].append(lead("Beekeeping Act, 1980", reason="Hive inspections and honey labels."))
    data["research_questions"].append(question(4, "Does the Beekeeping Act require hive inspections every spring?"))
    data["key_concepts"].append("honey labels")
    after = terms_of(ResearchPlan.model_validate(data))
    assert {act: after[act] for act in before} == before


def test_terms_do_not_depend_on_the_order_of_issues(three_issue_plan):
    data = three_issue_plan.model_dump()
    for key in ("provision_leads", "research_questions", "key_concepts"):
        data[key].reverse()
    after = terms_of(ResearchPlan.model_validate(data))
    assert {a: set(t) for a, t in after.items()} == {a: set(t) for a, t in terms_of(three_issue_plan).items()}


def test_a_question_naming_two_acts_serves_both(three_issue_plan):
    data = three_issue_plan.model_dump()
    data["research_questions"].append(question(4, "Do the Fisheries Licensing Act and the Kite Safety Act cover harbours?"))
    plan = ResearchPlan.model_validate(data)
    ids = {l.act: list(act_question_words(plan, l.act)) for l in plan.provision_leads}
    assert ids == {FISH: ["Q1", "Q4"], KITES: ["Q2", "Q4"], BELLS: ["Q3"]}


@pytest.mark.parametrize("text,act,named", [
    ("rights under RERA", RERA, True),
    ("RERA (Real Estate (Regulation and Development) Act, 2016)", RERA, True),
    ("damages under the ICA", ICA, True),
    ("damages under the ICA", RERA, False),
    ("rights under RERA", ICA, False),
    ("the Indian Contract Act", ICA, True),
    ("consumer rights under CPA", "Consumer Protection Act, 2019", True),
    ("INDIA is a country; USE care", ICA, False),
])
def test_acts_are_recognised_by_name_or_acronym(text, act, named):
    assert names_act(text, act) is named


def test_words_are_telling_and_without_the_acts_name(rera_plan):
    terms = act_terms(rera_plan, RERA)
    assert terms == act_terms(rera_plan, RERA) and len(terms) <= MAX_TERMS
    assert {"refund", "interest", "possession"} <= set(terms)
    assert all(re.fullmatch(r"[a-z0-9]{3,40}", t) for t in terms)
    assert not {"real", "estate", "regulation", "development", "act", "the", "2016"} & set(terms)


def test_the_words_most_texts_use_come_first():
    plan = ResearchPlan.model_validate_json((FIXTURES / "research_plan_pune_phase6.json").read_text())
    assert act_terms(plan, RERA)[:4] == ["refund", "delay", "interest", "possession"]


def test_an_act_the_plan_does_not_name_has_no_words(rera_plan):
    assert act_terms(rera_plan, "Bell Foundry Act, 1970") == [] and act_question_words(rera_plan, "Bell Foundry Act, 1970") == {}
