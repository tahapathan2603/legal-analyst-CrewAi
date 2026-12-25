# Phase 9: controlled live validation

Run on 25 December 2026, 22:33 IST. Source code unchanged throughout (checksum compared before and after). Nothing injected: the real analyst, discovery, title checks and retrieval ran.

**Result: incomplete. Q01 stopped when Groq's daily token limit ran out. Q05 and Q09 were not started, following the rule to stop on quota exhaustion.** No findings were produced, so the new guardrails have not yet been tested on a live answer.

## Measurements

| | Q01 | Q05 | Q09 |
|---|---|---|---|
| Final status | failed: `quota_exhausted` | not run | not run |
| Kind of failure | API, not legal research | | |
| Seconds | 10.8 | | |
| Groq requests | 2 (one answered, one refused) | | |
| Tokens | 7,539 (3,868 in, 3,671 out) | | |
| India Code requests | 17, all HTTP 200 | | |
| Retries | 0 | | |
| Findings accepted, withheld, warnings | none: no answer was received | | |
| HTTP errors | one 429 | | |

Original error, organisation removed: *Rate limit reached for model openai/gpt-oss-120b ... on tokens per day (TPD): Limit 200000, Used 196665, Requested 3716. Please try again in 2m44.592s.*

## Q01: contract breach and RERA

| Question | Result |
|---|---|
| 1. Query split correctly? | Yes. Both parts were separated: two issues on contract, two on RERA, five research questions. |
| 2. Relevant sections retrieved? | Mostly. Contract Act 73 and 74, RERA 18 and 19. The fifth lookup, RERA 15, is about transferring a project and is not relevant. Nothing covers Q5, the RERA complaint procedure. |
| 3. Complete evidence sent? | The operative text of all five sections was in the request. RERA 18 was whole. RERA 19 lacked only sub-section (9), on joining an allottees' association. Contract Act illustrations were mostly left out. Groq refused the request, so the model never read it. |
| 4. Quotations accurate? | Partly tested. All 23 passages prepared for citing match the retrieved text exactly. No finding quoted one. |
| 5. Bad finding withheld, good ones kept? | Not tested live |
| 6. Withheld findings explained? | Not tested live |
| 7. Questions answered? | No. There is no report. |

What the run did show:

- **The failure was clean.** One refused request, no retry, a clear failure report, retrieved sections kept. In Phase 8 a quota error froze the program.
- **Title checks worked on live data.** RERA 12 and 20 were flagged as being about something else, and neither used a lookup.
- **Title checks also misjudge.** RERA 18 and 19 are the right sections but were marked as mismatches, because their titles do not share words with the analyst's reasons. They were still retrieved, third and fourth.
- **The prompt estimate looks sound.** We estimated 3,847 tokens. Groq counted 3,716.
- **The analyst now costs more.** Its prompt grew from about 3,450 to 3,868 tokens, and this run used 7,539 of the 8,000 allowed per minute.

## Q05 and Q09

Not run. Nothing can be said about the Section 5 interpretation, the Schedule notice, the three-year rule, the clarification questions or `--facts` on live output. Offline tests cover the mechanisms only.

## Issues found, not fixed

1. **A short quota wait is treated as final.** Groq asked for 165 seconds, which fits the run's 180-second limit. The app stops on any daily limit, and its message says retrying cannot work. Here one retry after the wait would probably have been accepted. Suggested change: say when to resume, and offer to continue.
2. **A stopped run cannot be resumed.** Running Q01 again pays about 7,500 tokens for a new plan, although the plan and evidence were saved.
3. **Footnotes are lost.** A code comment says they are in the report. They are not. See the test migration report.

## Quota needed to finish

Groq's own figures imply the allowance refills at about 8,300 tokens an hour. That is an inference from one message. Expected need is about 38,000 tokens: 15,000 each for Q01 and Q05, and 7,500 for Q09. If both researched queries need a second answer, it is about 55,000. So wait roughly 4 to 7 hours with nothing else using the key.

## Assessment

Phase 9 is **not validated live**. Failure handling and retrieval behaved well in one run. The main change, judging each finding separately, is untested on live output. The full ten-query evaluation should wait until these three queries have finished.
