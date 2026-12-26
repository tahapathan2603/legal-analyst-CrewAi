# Phase 10.4: are there enough facts to research?

26 December 2026. **Provisional:** the expected decisions were written by Claude, before the rule and the prompt existed.

## What changed

The analyst no longer rates the facts. It quotes the user's words for three things: how the people involved are connected, what happened, and the legal topic asked about. Code checks the quotes and decides (`src/tasks/fact_check.py`). If something is missing, the run stops and asks for exactly that.

## Result: all 32 queries asked

| | Right |
|---|---|
| Rule as first written, first 20 queries | 19 of 20 |
| After the first correction, on 5 queries it had not seen | 4 of 5 |
| After the second correction, on the last 7, not seen before | 6 of 7 |
| **Unseen queries together** | **10 of 12** |
| Final rule, all 32 (some were used to correct it) | 31 of 32 |
| Baseline: counting the query's telling words, no model | 30 of 32 |

- All ten original queries are decided as expected. q09 now asks; the other nine go ahead.
- First correction (v02): "I have a problem with a company" went ahead, because "company" counted both as who and as what happened.
- Second correction (v10): "We had an agreement and the other side did not follow it" went ahead with the topic "agreement". A lease, a job and a sale are all agreements, so "agreement", "contract" and "deal" alone no longer count as a topic.
- **Still wrong (s11):** "Is an oral agreement valid?" The model quoted nothing at all, so the run asks for facts that a general question does not need. Not corrected: the rule would then be fitted to every miss. The user can go on with `--proceed-anyway`.
- The model does put words in the user's mouth. For "My landlord is causing me trouble" it quoted the topic "tenant rights". Code ignored it.
- **The rule is not shown to be better than the baseline by much.** The baseline's word list and threshold were fitted to these same queries, and it cannot say what is missing. That is why the quotes were chosen.
- Whole Flow, live: q09 stopped after one request and asked; q08 went ahead and finished. See `phase10_live/REPORT.md`.

## Known limits

- The word lists are English only. A query in Hindi, or in Hindi written with Latin letters, has not been tried.
- A misspelt word counts as telling, so a vague query with typing errors may go ahead.
- `--proceed-anyway` still works, and the report says that the facts were not enough.

## Cost

No extra step in the Flow. 32 queries took 34 requests and 159,850 tokens (about 5,000 per query). 20 were asked through OpenRouter, with Groq as the host, and 12 through Groq directly.

31 took one request; q08 took three, of which our own record shows one. The likely cause, reproduced offline: when the model's answer is empty, CrewAI asks again by itself, first without the required form and then once more to get it. The worst case is four requests with one recorded. q08's raw answers were not saved, so this is not proven for that run. `tests/test_llm_failures.py` shows the behaviour; a fix is proposed for Phase 10.6.
