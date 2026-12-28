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

### 1. Groq refused the section-choice request as too large (Q02, Q04, Q10)

We reserve room for 3,000 tokens of answer. Groq adds that to the prompt, and the total came to between 8,025 and 8,113 against a limit of 8,000 a minute. Trying again cannot help, so word matching chose the sections, and the report said so.

The largest answer this step gave in any saved Phase 10 run was 682 tokens. **The reserve is far too large.** Reserving 1,500 would have let all three through.

**It cost Q04 and Q10 their main point.** Section 70 of the Industrial Relations Code requires one month's written notice, or pay instead, before a worker with a year's service is retrenched. It was in the list that Groq refused, and the model chose it for both queries in earlier saved answers.

### 2. The limit of ten sections drops the wrong ones (Q07)

The query touched five Acts, and the model named 18 sections. RERA section 18, "Return of amount and compensation", was marked only "supporting" and fell out. Section 19 was not chosen. In their place the researcher read, for example, what makes an agreement unlawful.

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

## What to do next

| Order | Change | Why | Can it be tested without tokens? |
|---|---|---|---|
| 1 | Reserve 1,500 tokens instead of 3,000 for the section choice | Three of seven runs lost the model's choice | Partly: the sizes are known. Then Q02, Q04 and Q10 again live |
| 2 | Show more of a section when its title says little | Q03 | The text shown, yes. The model's reaction, no |
| 3 | Look for a fairer way to fill the ten places, for example by following references: RERA 71, which the model chose for Q07, itself points to sections 18 and 19 | Q07 | Yes, on saved answers |
| 4 | A check on who a rule is for: buyer or seller, worker or employee | Q04, Q07 | Not decided. May need a second model request |

Changes 2 and 3 would be tuned on the same ten queries, so they also need testing on new ones.
