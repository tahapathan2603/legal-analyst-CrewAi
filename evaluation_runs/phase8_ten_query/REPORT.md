# Phase 8: ten-query evaluation

Ten different legal questions, run live (Groq `openai/gpt-oss-120b`, India Code), with the code as it stood before Phase 9. Every number comes from the saved files in this folder. q02 and q05 were run twice, so there are twelve attempts.

**Result: 3 of 10 queries produced a report. None fully answered its question.** Statute retrieval worked. The step that turns statutes into findings is where runs failed.

PARTIAL means a report with some questions answered. UNSUPPORTED means the run ended properly but the law needed is outside what the system can read. No legal correctness is claimed for any result: nobody qualified has reviewed them.

## Results

| Query | Topic | Result | What stopped it | Questions answered | Seconds |
|---|---|---|---|---|---|
| q01 | Contract breach and RERA delay | FAIL | Three answers refused by the guardrail | 0 of 5 | 159 |
| q02 | Delayed possession | attempt 1 FAIL, attempt 2 PARTIAL | Attempt 1: request too large (413) | 2 of 5 | 31, 39 |
| q03 | Faulty refrigerator | FAIL | Two answers refused, then 413 | 0 of 4 | 99 |
| q04 | Dismissal without notice | PARTIAL | Main Act not on India Code | 1 of 6, 1 partly | 79 |
| q05 | Old unpaid loan | FAIL twice | Attempt 1: 413. Attempt 2: two answers refused, then a freeze | 0 of 4 | 49, stopped by hand |
| q06 | Seller refuses to sell land | FAIL | 413 | 0 of 4 | 16 |
| q07 | Developer delay and extra charges | FAIL | One answer refused, then 413 | 0 of 6 | 68 |
| q08 | Filing a consumer complaint | FAIL | 413 | 0 of 7 | 52 |
| q09 | "Someone treated me unfairly" | FAIL | One answer refused, daily quota used up, then a freeze | 0 of 5 | stopped by hand |
| q10 | Dismissal, unknown sector | UNSUPPORTED | Only one section found | 0 of 5 | 19 |

## Query by query

**q01, contract breach and RERA.** Good retrieval: RERA 18 and 19, Contract Act 73 and 74, Consumer Protection Act 18. The first answer had five sound findings and two quotes stitched together with "...". The two bad quotes discarded all seven. Later answers were refused for true statements, for example that RERA s.19(4) does not give the interest rate.

**q02, delayed possession.** Attempt 1 failed on size, and the retry had cut RERA s.18(1), the provision that mattered most. Attempt 2 described s.18(1) in line with its text. It also said that Contract Act s.74 lets the injured party claim an increased interest rate as compensation. The section says such a stipulation *may be a penalty* and caps recovery at reasonable compensation. No check caught this. Two lookups went to a mortgage section and a weak Consumer Protection Act section.

**q03, faulty refrigerator.** Suitable sections for the sale (Sale of Goods Act 13 and 16) and remedies (Consumer Protection Act 39). One refusal came from India Code's own typography (`^1***`, `.repudiated`). An answer also dropped a condition from Sale of Goods Act s.13(2), unnoticed.

**q04, dismissal.** Three of five lookups went to the Industrial Disputes and Payment of Gratuity Acts, which India Code no longer lists as central Acts. The system did not say that newer Codes name them as repealed. Only general breach-of-contract findings were left.

**q05, limitation.** Sections 18 and 19 (acknowledgment and part payment) were found. The basic period for a loan is in the Act's Schedule, which India Code offers without readable text. The answers said this honestly and were refused for it.

**q06, sale of land.** Specific Relief Act s.10, on when specific performance is available, was suggested by the analyst but never looked up. A mortgage section (Transfer of Property Act 69) took a lookup instead. No answer was ever received.

**q07, several issues.** Reasonable sections, but RERA s.18 was skipped. One true, limited statement was refused, then every retry was too large.

**q08, procedure.** Poor retrieval: sections 58, 47 and 12 of the Consumer Protection Act and two Civil Procedure sections on foreign and other courts' decrees. The complaint and appeal sections (34, 35, 41) were not found. The analyst recalled numbers from the repealed 1986 Act.

**q09, too few facts.** The system should have asked what happened. It researched five guesses instead. Five of six refusals were correct: stitched quotes.

**q10, unknown employer.** Only Contract Act s.73 was found. The report answered nothing and said so, which is the right behaviour given that evidence.

## Why answers were refused

Each of the 23 refusal reasons was compared with the exact text the model had been shown.

| Class | Count | Where |
|---|---|---|
| Correct: two fragments joined as one quote | 9 | q01 (2), q05 (2), q09 (5) |
| Wrong: the statement was true and properly limited | 11 | q01 (3), q03 (2), q05 (5), q07 (1) |
| Formatting only | 2 | q03, q09 |
| Our fault: we had cut the text needed | 1 | q01 |
| Unclear | 0 | |

No quote was invented. Every stitched fragment exists in the source. An earlier count of 16 left out q05's second attempt.

## Failure patterns

1. **Request size.** Six of twelve attempts ended on a 413. Groq appears to count the prompt plus the length of a recent answer against 8,000 tokens. That is inferred from our logs and not documented.
2. **All or nothing.** One bad sentence discarded a whole report.
3. **A word check used as a truth check.** "Does not state" was refused without looking at whether it was true.
4. **Copying.** The model spent much of each answer copying quotes, URLs and questions. That caused the quote errors and used up tokens.
5. **Freezes.** Two attempts never ended. An error that CrewAI marks as its own cause sent our size check round in circles.
6. **Retries that could not work.** Used-up daily quota was retried.

## Weaknesses in the design

- The analyst recalls section numbers from memory, and nothing checked them before a lookup was spent.
- Nothing asked the user for missing facts.
- Text was cut to fit without regard to what the question needed most.
- No check can tell whether a statement reads the law correctly.

## Law the system cannot reach

- Schedules, such as the limitation periods in the Limitation Act
- State Acts, such as Shops and Establishments Acts
- Rules and notifications, such as RERA interest rates
- Court decisions
- Repealed Acts and earlier versions of sections

## Recommendations, most useful first

The first six are what Phase 9 implemented. They have been tested offline only.

1. Have the model cite passages by number, and let code insert the quotes.
2. Judge each finding separately and keep the good ones.
3. Recognise each kind of request failure, limit retries, and never cut evidence to make a request fit.
4. Check claims that something is missing against the whole section.
5. Ask for facts when there are too few to choose the law.
6. Check suggested sections against official titles, and follow repealed Acts.
7. Improve search wording, so that q08 finds the complaint and appeal sections.
8. Raise the limit of five lookups, once live token use has been measured. RERA s.18 in q07 needs this.
9. Read Schedules, then rules, then state Acts.
10. Have a lawyer review a sample of findings. Nothing else measures correctness.

## Note on the files

`coverage/hang_repro.py` reproduced the freeze using a function that Phase 9 removed, so it no longer runs. `tests/test_llm_failures.py` now covers the same case.
