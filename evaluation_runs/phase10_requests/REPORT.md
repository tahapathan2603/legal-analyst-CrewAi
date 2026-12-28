# Phase 10.6: one door for every model request

28 December 2026. Groq directly, `openai/gpt-oss-120b`.

## What changed

Every request now leaves through one HTTP client of ours (`src/config/llm_requests.py`). There, and only there:

- **Reuse.** An identical request answered before gets the saved answer. The key covers address, model, settings, prompt and form, so a change in any of them, or in the text of an Act, asks again. A stopped run started again pays only for the steps that did not finish.
- **Spacing.** The run waits for room in the per-minute allowance, using the provider's own headers.
- **Counting.** CrewAI repeats an empty answer by itself, up to four requests where we used to record one. All are now recorded ("repeated") and count towards the limit of 8 per run.

A used-up day now says from about what time to try again, if the provider said so.

## Saved answers

- Kept in `.cache/model_answers`, which git ignores, for 30 days. Only answers of steps that succeeded are saved.
- Neither the API key nor the request is stored. **The answers can repeat what the user asked.** `python -m scripts.saved_answers` lists them, `--clear` deletes them.
- `LLM_CACHE` is `on` (default), `fresh` or `off`; the two research scripts have `--fresh`. The live evaluation scripts use `off`, so a live test is never a replay.

## Live check: Q05 twice

| Run | Needed sections | Quotes exact | Requests sent (refused) | Tokens | Seconds |
|---|---|---|---|---|---|
| q05/attempt1 | 3 of 3 | 5 of 5 | 4 (1) | 10,651 | 27.8 |
| q05/attempt2 | 3 of 3 | 5 of 5 | **0** | **0** | **0.75** |

Plan and findings of the two runs are identical.

## How long to wait

A refusal costs no tokens, but after three on one step the run fails. A script replayed the 14 requests of the saved Phase 10 runs that followed another one (script and records are in the history at commit `11d9776`):

| | Refusals | Refused twice | Waiting |
|---|---|---|---|
| No spacing, as it was | 17 | 6 | 301 s |
| Prompt + 500 tokens (**used**) | 9 | 2 | 297 s |
| Prompt + 3,300 tokens (Groq's worst case) | 1 | 0 | 447 s |

500 was chosen on these same 14 requests, and the replay assumes that Groq would have accepted at the moment it named. The live run still had one refusal. **Spacing makes failed runs less likely. It does not make a run faster.**

## Not built

- **Settings per role.** `get_llm()` already takes them per call. Only the section picker uses its own (temperature 0, low reasoning effort); the analyst and the researcher share the defaults, and no result so far asks for a change. Low reasoning effort for the analyst could save tokens, but needs its own scored test.
- **Resuming inside a run.** Not needed: asking again reuses the finished steps.
