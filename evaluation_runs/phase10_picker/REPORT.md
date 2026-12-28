# Phase 10.3: choosing sections from the Act's contents list

26 December 2026. **Provisional:** the needed sections were chosen by Claude, not by a qualified person. This measures whether the right sections are *found*, not whether the answers are right in law.

## Result

| Test | Needed | Old queue (5 lookups) | Picker, titles only (up to 8) | Picker, titles and text lines (up to 8) |
|---|---|---|---|---|
| Nine original cases | 24 | 14 | **18** | **18** |
| Eight new cases | 22 | not run | 20 | **22** |

- The picker beats the old queue on the original cases, also at equal limits: 16 against 14 at five sections, 19 against 15 at ten. The stop condition of the plan is not met.
- The new cases (`evaluation/held_out_cases.json`) were written, with their needed sections, before the model was asked about them. They are easier than the original ones: one Act each, correctly named.
- "Text lines": up to 12 sections are shown with one line of their text, for titles that say little ("Disposal of request" is the time limit for an answer).
- **Text lines did not help on the original cases** (18 either way; at five sections 17 against 16, at ten 19 both). They found two more sections on the new cases. Each version was asked once, and answers vary between runs, so this is weak evidence. They are kept for vague titles and cost about 600 tokens a run.
- Still missed with text lines: Contract Act s.74 (q01), Consumer Protection Act s.39 and Sale of Goods Act s.59 (q03), Specific Relief Act s.16 (q06), RERA s.19 and s.31 (q07).

## Provider

Groq's daily allowance ran out during run2. q01 to q04 of run2, run1 and the held-out runs were asked at Groq directly; q05 to q08 and q10 of run2 through OpenRouter, limited to Groq as the host. Same model, prompts and settings. The five requests took 19,800 tokens in, 3,200 out, with no failures or waits.

## Live run of the whole Flow

One run, Q05: `evaluation_runs/phase10_live/REPORT.md`.

## Not done

- The old queue was not run on the new cases. It needs an analyst's plan, and they have none.
- Each case was asked once per version. Repeats would show how much the choice varies.

## Choices

- **At most 8 sections.** All share 9,000 characters of prompt. In run1, going from 8 to 10 finds one more needed section (19), but the needed sections shown whole fall from 14 to 9.
- **Shortlist for long Acts.** Lists over 6,000 characters are cut to the best word matches. The new cases showed that this lost Companies Act s.168, "Resignation of director", because the user wrote "quits". The sections next to the ten best matches are now kept too. This was fixed before the model was asked.
- **Not added:** giving "core" picks more of the prompt than "supporting" ones. It changed nothing measurable.

## Cost

One more request per run: 2,800 to 6,200 tokens on the original cases, 1,500 to 2,200 on the new ones. The Flow's limit on requests went from 6 to 8.

## 28 December 2026: hints from all Acts together (run3)

The 12 text lines are now shared over all Acts of a question, and word endings no longer matter when they are chosen. Asked at Groq, once per case.

| Test | Needed | run2 | run3 |
|---|---|---|---|
| Nine original cases, found | 24 | 18 | **19** |
| Nine original cases, useful of picked | | 47 | 49 of 69 |
| Eight new cases, found (`held_out_hints2`) | 22 | 22 | 22 |

**This did not solve q03.** In a live run of the whole Flow (28 December, second q03 run in `evaluation_runs/phase10_reasoning/REPORT.md`) 2 of 4 needed sections were found, against 1 before. Consumer Protection Act s.39 and Sale of Goods Act s.59 are still missed, so the report still says that replacement and refund are not covered by the passages. One more section in one run is within normal variation.

### Why q03 missed them

In the last live run the model did choose both. Section 59 was "core", section 39 "supporting", and our limit of 8 dropped them (places 10 and 12).

- **The model's order is not a ranking.** In 61 of 88 questions with three or more core picks it follows the numbers of the contents list. Cutting at 8 therefore drops needed sections by accident.
- **Section 39 was shown with a poor line of its text**, "of the value of such defective goods sold ...", chosen because "consumer" and "goods" occur in it.

### What changed

- **Up to 10 sections and 11,000 characters of text**, instead of 8 and 9,000. Replayed on the 59 saved answers:

| Saved answers | Needed sections shown, before | after | Text of needed sections shown, before | after |
|---|---|---|---|---|
| New cases, 3 runs | 64 of 66 | 64 of 66 | 86% | 93% |
| Original cases, 3 runs | 55 of 72 | **58 of 72** | 61% | 61% |
| Live runs | 21 of 26 | **24 of 26** | 80% | 92% |

  run3 alone: 20 of 24, and all 4 for q03.

  **Corrected on 28 December.** This table first said 65% for the original cases. That left out our second limit: a request over 4,500 estimated tokens gets less text. With it, the original cases gain three needed sections but no more of their text overall, and some single queries (q01, q02, q07, q08) show slightly less. The other two rows were right. The second limit also keeps every request under Groq's 8,000 tokens a minute.
- **The line shown for a section** is chosen with the words of every question the section matches, without the words of the Act's own title. Section 39 no longer gets the poor line in any saved plan. Of the other needed sections, the line got better for four and worse for three, by reading them.

### Tried and dropped

- Ordering the picks by how well their text matches the question: finds fewer (51 of 72 on the original cases).
- Moving a "supporting" section up if its text matches best: helps one live q03 run, costs a section elsewhere.
- Leaving out the title's words when choosing which sections get a line: 12 of 24 needed sections had one, instead of 14.
- Choosing the line by its rarest words: shows odd exceptions instead of the main rule.

**Not proven yet:** the new lines change the request, so saved answers cannot show how the model reacts to them. The settings were chosen on these same cases.

## Files

`run1`: original cases, titles only. `run2`: original cases with text lines. `held_out_titles`, `held_out_hints`: the new cases both ways. Score them offline with `python -m evaluation.compare_pickers [--held-out] [--cap N]`. The old queue was removed in Phase 10.7 (`evaluation_runs/phase10_cleanup/REPORT.md`), so only its results are left, in the first table.
