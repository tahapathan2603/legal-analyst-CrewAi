# Phase 10.7, second part: the ten queries live

28 December 2026, evening. Groq directly, `openai/gpt-oss-120b`, commit `11d9776`, one run per query, no saved answers used. The code was not changed between runs.

**Not complete yet: Q05 and Q08 are waiting for Groq's daily allowance.** The queries with the program's full answers are in [ANSWERS.md](ANSWERS.md).

**Read by Claude, not by a lawyer.** The lists of needed sections are Claude's draft too.

## Result

| Query | Verdict | Needed sections read | Sections chosen by | Tokens | Seconds (waiting) |
|---|---|---|---|---|---|
| Q01 contractor and delayed flat | **Good** | 4 of 4 | model | 17,021 | 88 (77) |
| Q02 delayed flat, refund and interest | **Useful, with gaps** | 2 of 3 | word matching | 11,433 | 39 (30) |
| Q03 broken refrigerator | **Main point missing** | 3 of 4 | model | 15,118 | 62 (52) |
| Q04 dismissed without notice | **Weak** | none defined | word matching | 10,551 | 47 (35) |
| Q05 old loan | waiting | | | | |
| Q06 land sale refused | **Good** | 3 of 3 | model | 13,851 | 56 (47) |
| Q07 delay, extra charges, no refund | **Poor** | 1 of 4 | model | 17,282 | 88 (77) |
| Q08 consumer complaint | waiting | | | | |
| Q09 too few facts | **Right: it asked** | not researched | | 4,476 | 5 (0) |
| Q10 removed from job, law unknown | **Weak, but honest** | none defined | word matching | 10,139 | 40 (30) |

- **Needed sections: 13 of 18 (72%).** The plan's target is 85%. In the last saved answers the same five queries had 14 of 18, so this is not a new drop. It is the real level on these queries.
- **Quotes: 122 of 122 exact.** No finding was withheld.
- **No crash.** All eight runs that got past the start finished. Q05's first try was refused at the start, because the day's allowance was used up.
- **Four of these seven answers leave the main point open, fully or in part** (Q03, Q04, Q07, Q10).

## Three causes explain most of it

*Corrected later the same day, after every saved answer was replayed offline. Cause 1 is now proven, cause 2 was partly wrong. What was changed since is at the end.*

### 1. Groq refused the section-choice request as too large (Q02, Q04, Q10)

We reserved room for 3,000 tokens of answer. Groq adds to the prompt the length of a recent answer, but never more than that reserve. For Q02 the prompt was 5,047 tokens, and the two sizes Groq refused were 8,028 (5,047 + 2,981) and 8,047 (5,047 + 3,000), against a limit of 8,000 a minute. Trying again cannot help, so word matching chose the sections, and the report said so.

The longest answer this step ever gave was 828 tokens. **The reserve was far too large.** With 1,500, all three requests stay under the limit.

**It cost Q04 and Q10 their main point.** Section 70 of the Industrial Relations Code requires one month's written notice, or pay instead, before a worker with a year's service is retrenched. It was in the list that Groq refused, and the model chose it for both queries in earlier saved answers.

### 2. The model does not pick the needed section (Q07, and part of Q03)

The first version of this report blamed the limit of ten sections. That is the smaller part. For Q07 the limit did drop RERA section 18, which the model had marked only "supporting". But section 19 was never chosen, and over the saved answers to these queries the model finds only 59 of 72 needed sections even without any limit. It sees mostly titles, and a title often does not say what the section gives.

Matching the words of the questions with the sections' full text ranks most of the missed ones high. The program did not use that when the model had answered.

### 3. The line shown for a section stops too early (Q03)

Section 39 of the Consumer Protection Act lets the Commission order replacement or a refund. The model saw its title, "Findings of District Commission", and a line that ends just before those words. The fix made earlier today chose the right line but cut it too short. **The Q03 fix is not enough.** It did bring in section 59 of the Sale of Goods Act, which was missing before.

## Each query

### Q01: contractor and delayed flat. Good

- Covers compensation for loss, agreed sums (sections 73 and 74), and under RERA a refund with interest, or monthly interest for a buyer who stays.
- Says that the interest rate is in rules it does not read, and does not invent one.
- Weak: one finding on damages with an injunction (Specific Relief Act 40) has little to do with the query. Three of its five warnings only say that court decisions were not searched.

### Q02: delayed flat, refund and interest. Useful, with gaps

- Refund with interest is right and rests on sections 18 and 19.
- Monthly interest for a buyer who stays is only in the quoted text and a warning, not in a finding.
- **Missing: where to complain** (RERA 31). Nothing was found under the Consumer Protection Act, and the report says so.
- "What interest is payable" is marked "answered", although the rate is not given.

### Q03: broken refrigerator. Main point missing

- **"What remedies: replacement, repair, refund?" is unanswered.** The report says the passages do not cover it and that this does not mean no such right exists. That is honest, but it is the user's main question.
- Good: how to file, laboratory test, two-year limit, implied quality, and claiming damages or a lower price.
- The one crore limit carries the warning that the government may have changed it.

### Q04: dismissed without notice. Weak

- Good: the Industrial Disputes Act was recognised as repealed and its replacement was read. Reinstatement by a Tribunal and the two-year limit were found.
- **Missing: the notice rule itself** (cause 1).
- **Overstated:** it says "an employee" can get these remedies. The text says "worker", which leaves some employees out. No check warned.
- Wrong section number: gratuity is given as "section 86(g)", but the quote is from section 154. The program did warn about that.

### Q06: land sale refused. Good

- Specific performance, its conditions (being ready and willing to perform, no bar under section 14 or 16) and compensation under section 73.
- Hard to read: each question has a single, very long finding.

### Q07: delay, extra charges, no refund. Poor

- **"What does RERA provide for delayed possession?" is unanswered**, although sections 18 and 19 say it (cause 2).
- **Misleading:** it offers "interest on unpaid purchase money" as a remedy for the buyer. The quoted clause (Transfer of Property Act 55(4)(b)) gives that right to the seller. The quote is exact, and no check noticed that it is about the other side.
- **Not supported by its quote:** a refund is said to follow from section 55 of the Contract Act. The quoted text says only that the contract becomes voidable.

### Q09: too few facts

Stopped after one request, researched nothing, and asked who the other person is, what happened, and when. That is what it should do.

### Q10: removed from job, law unknown. Weak, but honest

- Finds that a Tribunal can reinstate a worker and grant interim relief.
- Four of six questions are unanswered, including notice (cause 1) and whether the person counts as a worker. State law is named as not searched.
- The program does not mislead here, but it does not help much either.

## What the run shows

**Holding up**
- Exact quotes, and Acts matched to the right record in every run.
- Repealed Acts followed to their replacements.
- Gaps are stated, not filled with guesses.
- The backup kept three runs going.

**Not holding up**
- **Choosing sections**, mainly when a query touches several Acts.
- **Meaning.** Several findings in Q04 and Q07 go further than their quotes, and no check warned. Code that compares words cannot see this.

## What was changed since

The results below are offline, on saved answers. **The live test on 29 December did not confirm them for section choice:** 14 of 24 needed sections were read (58%, target 85%). See [the live report](../phase10_after_fixes/REPORT.md).

| Problem | Change | Offline result |
|---|---|---|
| Section choice refused (Q02, Q04, Q10) | Reserve of 1,500 tokens, and long lists of titles are shortened until the request fits | Largest request with its reserve: 7,649 of 8,000 tokens, over 47 saved plans |
| Needed sections not picked (Q03, Q07) | The model's ten stay, and up to two sections that share the most words with the questions are added. The run record marks them as chosen by words | Needed sections, original queries: 64 to 71 of 78. Unseen queries: 64 to 65 of 66. Live runs: 11 to 14 of 15. These count section 70 for Q04 and Q10 |
| Replaced Act not named to the models (Q04, Q10) | Both prompts say which Act repealed which | In the rebuilt Q10 prompt |
| "Am I a worker?" (Q10) | Lists of definitions are split by term, and the terms the questions use are shown | The definition of "worker" is in the rebuilt Q10 prompt |
| Seller's right shown as the buyer's (Q07) | A cited clause brings its opening words, here "The seller is entitled" | All 12 saved clause quotes that could be rebuilt |
| Finding names a remedy its quote does not (Q01, Q04, Q07) | New warning | 4 of 162 saved findings, all rightly |
| "Employee" where the Act says "worker" (Q04) | New warning | 1 of 162, rightly |
| "Answered", although the detail is in rules (Q02) | The warning no longer stays away when the finding says "prescribed" | 33 of 162 findings carry it |

Limits of these numbers: the two added sections were chosen as a rule on these same queries. Six new queries that touch several Acts were written before the change (`evaluation/held_out_cases.json`, m01 to m06) and have not been asked yet. The warnings compare words. They do not tell whether a statement reads the law correctly.
