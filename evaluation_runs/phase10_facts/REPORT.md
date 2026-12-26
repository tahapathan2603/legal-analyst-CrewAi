# Phase 10.4: are there enough facts to research?

26 December 2026. **Provisional:** the expected decisions were written by Claude, before the rule and the prompt existed.

## What changed

The analyst no longer rates the facts. It quotes the user's words for three things: how the people involved are connected, what happened, and the legal topic asked about. Code checks the quotes and decides (`src/tasks/fact_check.py`). If something is missing, the run stops and asks for exactly that.

## Result so far: 25 of 32 queries asked

| | Right |
|---|---|
| Rule as first written, first 20 queries | 19 of 20 |
| After the first correction, on 5 queries it had not seen | 4 of 5 |
| After the second correction, all 25 | 25 of 25 |
| Baseline: counting the query's telling words, no model | 24 of 25 |

- **The 25 of 25 is measured on cases the rule was corrected with.** The 4 of 5 is the fairer figure, and it is a small sample.
- All ten original queries are decided as expected. q09 now asks; the other nine go ahead.
- First correction (v02): "I have a problem with a company" went ahead, because "company" counted both as who and as what happened.
- Second correction (v10): "We had an agreement and the other side did not follow it" went ahead with the topic "agreement". A lease, a job and a sale are all agreements, so "agreement", "contract" and "deal" alone no longer count as a topic.
- The model does put words in the user's mouth. For "My landlord is causing me trouble" it quoted the topic "tenant rights". Code ignored it.
- **The rule is not shown to be better than the baseline by much.** The baseline's word list and threshold were fitted to these same queries, and it cannot say what is missing. That is why the quotes were chosen.
- Live run of the whole Flow with q09, once: it stopped after one request (4,121 tokens, 4.7 s), asked three questions and looked nothing up. Saved in `phase10_live/q09`.

## Not finished

- 7 of 32 queries were not asked (s05, s07 to s12): Groq's daily allowance of 200,000 tokens was used up. Continue with `python -m evaluation.check_facts --ask run1`; saved plans are kept. All seven are queries that should go ahead, so they test whether the rule asks too often.
- No live run of the whole Flow, with this change, on a query that should go ahead.

## Known limits

- The word lists are English only. A query in Hindi, or in Hindi written with Latin letters, has not been tried.
- A misspelt word counts as telling, so a vague query with typing errors may go ahead.
- `--proceed-anyway` still works, and the report says that the facts were not enough.

## Cost

No extra step in the Flow. 25 queries took 27 requests and 127,104 tokens (about 5,100 per query). 20 were asked through OpenRouter, with Groq as the host, and 5 through Groq directly.

24 took one request; q08 took three, of which our own record shows one. The likely cause, reproduced offline: when the model's answer is empty, CrewAI asks again by itself, first without the required form and then once more to get it. The worst case is four requests with one recorded. q08's raw answers were not saved, so this is not proven for that run. `tests/test_llm_failures.py` shows the behaviour; a fix is proposed for Phase 10.6.
