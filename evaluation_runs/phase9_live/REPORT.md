# Phase 9: controlled live validation

Q01 was first tried on 25 December 2026 and stopped on Groq's daily limit. On 26 December, Q09, Q05 and Q01 were run in that order, one at a time, with the original queries and the real Query Analyst. Nothing was injected. Source code was the same for all three (checksum `ca1cca976c33`) and was not changed.

**Result: all three runs finished, but only Q01 gave a useful answer.**

| Query | Program | Legal research | Verdict |
|---|---|---|---|
| Q01 contract and RERA | completed | useful, mostly complete | **Pass, with gaps** |
| Q05 limitation | completed | nothing answered, relevant Act never fetched | **Fail** |
| Q09 insufficient facts | completed | guessed instead of asking | **Fail** |

## Measurements

| | Q01 (attempt 2) | Q05 | Q09 |
|---|---|---|---|
| Final status | completed | completed | completed |
| Report outcome | WARNING | WARNING | WARNING |
| Seconds (of which waiting) | 65.0 (53) | 78.5 (70) | 21.7 (6) |
| Groq requests (answered + refused) | 4 (2 + 2) | 4 (2 + 2) | 3 (2 + 1) |
| Tokens: analyst + researcher | 6,404 + 4,895 = 11,299 | 6,028 + 3,817 = 9,845 | 6,285 + 5,256 = 11,541 |
| India Code requests (all HTTP 200) | 17 | 10 | 26 |
| Retries | 2, per-minute limit | 2, per-minute limit | 1, per-minute limit |
| Findings accepted | 7 | 0 | 5 |
| Findings withheld | 0 | 0 | 0 |
| Warnings on findings and questions | 2 | 0 | 6 |
| HTTP errors | two 429 | two 429 | one 429 |

Total: 32,685 tokens, 11 Groq requests, 53 India Code requests. Every 429 was the per-minute limit. Each was retried once after the wait Groq asked for, and each retry succeeded. The retried researcher requests were identical to the refused ones, so no evidence was cut.

Two of the five refusals (the analyst's, in Q05 and Q01) happened because the runs followed each other closely. The other three are built in: the analyst and researcher together need more than 8,000 tokens within a minute.

All 40 quoted passages (14 in Q01, 26 in Q09) match the retrieved text exactly.

## Q01: contract breach and RERA

| Criterion | Result |
|---|---|
| 1. Query split correctly | **Yes.** Two questions on contract, two on RERA. |
| 2. Relevant sections retrieved | **Yes.** Contract Act 73 and 74, RERA 18 and 19. RERA 13 (advance payments) was also fetched and is not relevant. |
| 3. Complete evidence reached the researcher | **Yes.** RERA 18, 19 and 13 were shown whole. Only illustrations were left out of Contract Act 73 and 74. |
| 4. Quotations accurate | **Yes.** All 14 passages. |
| 5. Bad finding withheld, good ones kept | **Not exercised.** Nothing was withheld. |
| 6. Withheld findings explained | **Not exercised.** |
| 7. Original questions answered | **Mostly.** Compensation, refund and monthly interest are covered. |

Findings (all accepted):

- **Q1 and Q2:** compensation under section 73, not for remote loss; reasonable compensation up to the stipulated sum under section 74. Warning on both: court decisions were not searched. The two questions largely repeat each other.
- **Q3:** refund with prescribed interest and compensation (RERA 19(4)); refund on demand, or interest for each month of delay if the buyer stays (RERA 18(1)).
- **Q4:** partly answered. The rate is left to rules, which the system does not read. It did not invent a rate.

Weak points:

- The title check caught two wrong suggestions (RERA 20 and 21) but again wrongly flagged RERA 18, which got the fifth and last lookup. One more candidate ahead of it would have lost the main refund section.
- The Q4 "finding" mostly says what the text lacks. That belongs in the gap.
- Specific performance and the RERA complaint procedure are not mentioned. The plan did not ask about them this time.

## Q05: limitation

| Criterion | Result |
|---|---|
| 1. Limitation Act identified | **By name only.** None of it was fetched. |
| 2. Wrong reading of section 5 detected | **No.** The analyst said section 5 is about when a claim arises. It is about late appeals and applications. The check never ran, because the Act was not found. The error did not reach the findings. |
| 3. Sections 18 and 19 retrieved | **No.** |
| 4. Schedule limitation acknowledged | **No.** Only the Contract Act's Schedule was mentioned, which is not relevant. |
| 5. No invented three-year rule | **Yes.** |
| 6. Retrieved and unavailable material distinguished | **Partly.** All three questions say the Limitation Act was not retrieved, but not why, and the Schedule is not named. |

**Cause: a defect in this program, not an API failure.** The analyst wrote the Act as "Limitation Act, 1963 (India)". The lookup needs an exact title and does not remove "(India)". A direct check confirmed it: with the suffix, sections 5, 18 and 19 are not found; without it, all three are retrieved.

The app also recorded a false reason: "India Code does not list this Act among the central Acts in force". The Act is there. A reader could conclude it was repealed.

The two lookups it did make were Contract Act 73 and Contract Act 18 (misrepresentation). Neither is about limitation. The researcher used neither, and all three questions were left unanswered.

## Q09: insufficient facts

| Criterion | Result |
|---|---|
| 1. Missing facts identified | **Yes.** Six, including the relationship between the parties and what happened. |
| 2. Up to three useful clarification questions | **No.** None. |
| 3. Unnecessary research avoided | **No.** 26 India Code requests and 5,256 researcher tokens on five Acts it guessed. |
| 4. Clean termination | **Yes.** |
| 5. User can continue with `--facts` or `--proceed-anyway` | **Not exercised live**, because the run never stopped to ask. Offline tests cover it. |
| 6. No endless loop | **Yes.** |

**Cause:** the analyst rated the facts "partially sufficient" while listing the relationship and the events as unknown. Its instructions say that combination should be "insufficient". Code relies on the rating and did not notice the contradiction.

The report covers contract, consumer and limitation law without knowing whether any applies. One finding also goes too far without a warning: it says the Consumer Protection Act lets a consumer file a complaint, citing section 39, which is about the orders a Commission can make.

One part worked well: the Industrial Disputes Act was recognised as repealed, and its replacement, the Industrial Relations Code, 2020, was searched instead.

## Consolidated assessment

**Confirmed live**
- Exact quotes inserted by code: 40 of 40.
- Rate-limit handling: 5 of 5 recovered, with evidence unchanged.
- No crash, freeze or loop, and no invented rate or limitation period.
- Wrong section guesses caught by title, and a repealed Act followed to its replacement.

**Not confirmed live**
- Withholding a bad finding while keeping good ones. No finding failed the integrity checks.
- The clarification stop and the two ways to continue.
- The Limitation Act checks that Q05 was chosen for.

**Defects found, not fixed**

| Priority | Defect | Suggested fix |
|---|---|---|
| 1 | "(India)" after an Act's name makes the whole Act unfindable | If the exact title fails, retry without a trailing country note |
| 2 | "Not found" is recorded as "not among the central Acts in force" | Say the name was not matched, and show it in the report |
| 3 | Too few facts are still rated "partially sufficient" | Ask the analyst two yes/no facts (relationship known? event known?) and let code decide |
| 4 | The analyst sometimes writes the word "null" as a section number | Treat it as "no section given" |
| 5 | The title check wrongly flags RERA 18 | Do not rank a section last when its own text supports the analyst's reason |

**Recommendation: do not start the ten-query evaluation yet.** Fix 1 to 4 first, then repeat Q05 and Q09, at a cost of about 20,000 tokens. Each query ran successfully only once, and the analyst's plan changes between runs, so one pass does not prove reliability.

## Earlier attempt: Q01, 25 December

Stopped after 10.8 s with `quota_exhausted` (196,665 of 200,000 daily tokens used). One answered Groq request (7,539 tokens), one 429, 17 India Code requests, no findings. An API failure, not a research failure. Records are in `q01/attempt1/`.

---

# Addendum: Q05 after Phase 10.1 and 10.2 (26 December 2026)

One live run (`q05/attempt2`) of the changed code: analyst form sent once, Act names resolved, Schedule articles
used as evidence. One run only; plans vary between runs.

| | Attempt 1 (before) | Attempt 2 (after) |
|---|---|---|
| Status | completed, 0 findings | completed, 3 findings |
| Questions with a finding | 0 of 3 | 3 of 4 |
| Limitation Act matched | no, "(India)" after the name | yes (this time the analyst wrote the name without "(India)") |
| Needed sections retrieved (3, 18, 19) | 0 of 3 | 2 of 3 (section 3 missed) |
| Schedule article 19 | not read | read, shown and cited |
| Quotes exact | none given | 6 of 6 |
| Analyst prompt | 3,840 tokens | 1,942 tokens |
| All tokens | 9,845 | 8,597 |
| Requests refused for rate (429) | 2 | 0 |
| Time | 78.5 s | 10.8 s |

What is still wrong:

- The analyst described three of its four suggested sections wrongly (for example "section 24 specifies a three-year
  limitation period") and the fourth, section 6, only partly rightly. They used three of the five lookups. No finding
  rests on them.
- Question 4 (what happens if the claim is out of time) was left unanswered. Section 3, which bears on it, was not
  retrieved. The report states the gap and does not guess.
- Of the five Schedule articles shown, 13 and 63 were not relevant.

The findings have not been reviewed by a lawyer.
