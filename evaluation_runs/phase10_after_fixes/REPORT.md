# Live test after the Phase 10 fixes

29 December 2026. Groq directly, `openai/gpt-oss-120b`, one run per query, no saved answers used. The code was not changed between runs. It was commit `bf127ab` plus the changes listed at the end of [the ten-query report](../phase10_ten_query/REPORT.md).

**The test failed its main target.** 14 of 24 needed sections were read (58%). The target was 85%.

**Read by Claude, not by a lawyer.** The lists of needed sections are Claude's draft too.

## What was tested against the plan

| Condition | Result | |
|---|---|---|
| At least 85% of needed sections read | 14 of 24 (58%) | **Failed** |
| No query worse than on 28 December | Q02 the same; Q01, Q06 and Q07 lower; Q03 the same count | **Failed** |
| The notice rule (section 70) read for Q04 and Q10 | Read in both, chosen by the model | Passed |
| All quotes exact | 151 of 151 | Passed |
| Nothing crashes | 10 of 10 finished | Passed |

## Result per query

| Query | Needed sections read | Missed | Tokens | Seconds (waiting) |
|---|---|---|---|---|
| Q01 contractor and delayed flat | 3 of 4 | Contract Act 74 | 22,312 | 112 (96) |
| Q02 delayed flat, refund and interest | 2 of 3 | RERA 31 | 17,411 | 64 (52) |
| Q03 broken refrigerator | 3 of 4 | Sale of Goods Act 59 | 17,128 | 74 (63) |
| Q04 dismissed without notice | none defined | | 16,912 | 92 (81) |
| Q05 old loan | 2 of 3 | Limitation Act 3 | 14,101 | 55 (46) |
| Q06 land sale refused | 1 of 3 | Specific Relief Act 16, Contract Act 73 | 13,360 | 52 (44) |
| Q07 delay, extra charges, no refund | 0 of 4 | RERA 18, 19, 31, Contract Act 73 | 20,029 | 104 (90) |
| Q08 consumer complaint | 3 of 3 | | 14,330 | 68 (54) |
| Q09 too few facts | asked for facts, as it should | | 4,547 | 4 (0) |
| Q10 removed from job, law unknown | none defined | | 15,930 | 66 (54) |

- On the five queries that can be compared (Q01, Q02, Q03, Q06, Q07), 9 of 18 needed sections were read. On 28 December it was 13 of 18.
- The six unseen queries that touch several Acts, section choice only: 17 of 26 (65%). Matching words alone finds 10 of 26.
- The whole test used about 180,000 tokens.

## What the fixes did

**Worked**
- **Groq's refusals at section choice are gone.** The model chose the sections in all nine researched queries. On 28 December word matching had to do it for three of seven.
- **Q04 and Q10 now answer the notice question**, from section 70 of the Industrial Relations Code. They were the two weakest answers before.
- **Q03 reaches section 39 of the Consumer Protection Act** through the two added sections, so repair and replacement are answered. The refund is still reported as not addressed.
- The new remedy warning appeared on Q04, Q07 and Q10.

**Did not work**
- **The two added sections.** Over the whole test they brought one needed section, in Q03. On the six unseen queries they brought none: 17 of 26 with them and without them.

## Why it failed

1. **The model picks differently each time.** The size of its input was unchanged and no answer was cut off. One run per query cannot separate a worse program from an unlucky run, in either direction. The 72% of 28 December has the same weakness.
2. **The model names too many sections, and the limit then drops needed ones.** For Q07 it named 26 sections, 20 of them as "core". Only ten are read, so RERA 18 and Contract Act 73 fell away. In Q01 it named section 74 as "supporting", which also fell away.
3. **The offline replay was too optimistic.** It predicted 71 of 78 on the original queries. The setting had been chosen on those same saved answers. The new multi-Act queries were written to check that, and only a live run could show it.
4. **Matching words misses other words for the same thing.** The questions say "termination", the Act says "retrenchment". Section 70 ranks only 21st and 29th by words.

## Problems in the answers

- **Q07 is still poor.** It does not mention the refund and interest for delay under RERA 18.
- **Q04 and Q10 present section 70 as the notice rule for any termination.** It covers retrenchment. Dismissal for misconduct is a different case, and no warning says so.
- **Q04 writes "Retraining may not be effected"** where the Act says retrenchment. The quote beside it is right, the sentence is not.
- **Q04 does not answer whether the person is a "workman".** It treats the old Act's definition as missing, although the new Code defines "worker".

## Files

- `q01` to `q10`: each run in full. `state.json` holds the answer.
- `section_choice/q04.json`: the first request, sent alone to see whether Groq accepts it.
- [The six unseen queries](../phase10_picker/held_out_multi_act).
