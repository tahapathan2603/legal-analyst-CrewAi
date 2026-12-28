# Phase 10.5: findings that keep their conditions

The raw records of these runs were removed in the clean-up of 28 December 2026. They are in the repository's history at commit `11d9776`.

28 December 2026. Groq directly, `openai/gpt-oss-120b`. **Provisional:** read by Claude, not by a lawyer.

## What changed

- The researcher must list the conditions each finding depends on. The report prints them under the finding.
- Code reads the conditions out of the cited text, clause by clause, and warns with the clause itself if no finding of that question on the same passages mentions it (`src/guardrails/conditions.py`). Before, one "provided" or "if" anywhere in the statement switched the check off.
- New warning when the Act lets the government set another figure. It always stays, because rules are not read.
- New warning when a finding says that the law has no such provision. The cited passages cannot show that.
- Fewer false alarms: "the prescribed period" in the Limitation Act is not a detail left to rules, and "1 crore" is "one crore".

These are warnings. None of them withholds a finding.

## Live runs

| Run | Version | Needed sections | Quotes exact | Requests (refused by the minute limit) | Tokens | Seconds |
|---|---|---|---|---|---|---|
| q05/attempt1 | first | 3 of 3 | 5 of 5 | 4 (1) | 11,068 | 21.1 |
| q08/attempt1 | first | 3 of 3 | 23 of 23 | 7 (4) | 13,665 | 64.0 |
| q03/attempt1 | second | **1 of 4** | 27 of 27 | 6 (3) | 17,293 | 91.8 |
| q05/attempt2 | third | 3 of 3 | 5 of 5 | 5 (2) | 11,435 | 43.3 |
| q08/attempt2 | third | 3 of 3 | 13 of 13 | 6 (3) | 12,449 | 49.1 |

After the third version only code checks changed (the "no such provision" warning and two false alarms), not the prompt or the form. Those were tested offline on the saved answers, not live.

## Did it help?

Conditions in the cited text, each counted once per question, and how many a finding mentions (`python -m evaluation.check_conditions`):

| | Before (phase10_live) | Last runs |
|---|---|---|
| q05 | 1 of 4 | 2 of 3 |
| q08 | 6 of 10 | 8 of 10 |

- The two faults that started this phase are gone in both new runs of each query: q05 says that an acknowledgment or payment must come before the period expires, and the one crore limit in q08 carries a warning ([rules of 2021](https://pib.gov.in/PressReleasePage.aspx?PRID=1786342) lowered it to fifty lakh).
- **The numbers are small, and the answers differ from run to run.** The check also counts shared words, not shared meaning. Read this as a good sign, not as proof.

## Tried and removed

The model was asked to label each finding "stated" (the Act says it) or "interpretation". All 29 findings of three runs came back "stated". A label that never changes tells the reader nothing, so it is gone. Whether a second model request could judge this was not tried.

## Still wrong

- **q03 did not find section 39 of the Consumer Protection Act**, which covers replacement and refund, the main point of the query. Its title is "Findings of District Commission", so the contents list gives no hint. Sections 35 and 59 were chosen but fell outside the limit of eight. Known since 10.3; not touched here.
- q08/attempt2 shows section 17 as the first source for filing with a commission. That section is about complaints to the District Collector or the Central Authority. The statement also cites section 35, which does support it. No check notices.
- q05/attempt2 marks a question as answered with "There are no special limitation provisions for informal loans", from one article. It now gets a warning, but its status stays "answered".
- A correct paraphrase in other words can still be reported as a missing condition.
- The model lists some things as conditions that are not, for example "maintains list of cases handled".
- Conflicts between provisions, named in the plan for this phase, were not built. No live run has shown one yet.
