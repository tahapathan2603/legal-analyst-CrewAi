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

**This did not solve q03.** In a live run of the whole Flow (`evaluation_runs/phase10_reasoning/q03/attempt2`) 2 of 4 needed sections were found, against 1 before. Consumer Protection Act s.39 and Sale of Goods Act s.59 are still missed, so the report still says that replacement and refund are not covered by the passages. The cause was not investigated further; this is parked. One more section in one run is within normal variation.

## Files

`run1`: original cases, titles only. `run2`: original cases with text lines. `held_out_titles`, `held_out_hints`: the new cases both ways. Score them offline with `python -m evaluation.compare_pickers [--held-out] [--cap N]`.
