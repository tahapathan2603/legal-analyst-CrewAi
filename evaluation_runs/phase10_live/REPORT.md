# Phase 10.3: live run of the whole Flow

26 December 2026, Q05 (time limit to recover a loan). OpenRouter with Groq as the only host, `openai/gpt-oss-120b`. One run.

| | Before 10.2 | After 10.2 | With the section picker |
|---|---|---|---|
| Needed sections found | 0 of 3 | 2 of 3 | **3 of 3** |
| Quotes exact | - | 6 of 6 | 13 of 13 |
| Questions with findings | 0 of 3 | 3 of 4 | 3 of 4 |
| Model requests | 4 | 2 | 3 |
| Tokens | 9,845 | 8,597 | 12,071 |
| Seconds | 78.5 | 10.8 | 8.9 |

Tokens by step: analyst 4,096, picker 3,403, researcher 4,572. No failed requests and no waiting. The Acts came from the local store, so India Code was not asked.

## Read by hand, not by a lawyer

- Right: three years for money lent, from when the loan is made (Schedule, article 19).
- **Overstated: the findings on acknowledgment (s.18) and part payment (s.19) leave out a condition.** Both sections apply only "before the expiration of the prescribed period". The findings say the period restarts, without that limit, so a reader could think an expired claim revives. The full text was shown to the model, the quotes are exact, and no check warned.
- Weak: section 5 is listed as a way to extend the time for recovering a loan. The finding says it covers appeals and applications, but not that a suit is outside it.

This is the problem planned for Phase 10.5 (conditions stated with each finding). Finding the right sections does not fix it.

# Phase 10.4: q09, a query without enough facts

26 December 2026, Groq directly, one run. The Flow stopped with `needs_clarification` after one request (4,121 tokens, 4.7 s). It asked who the other person is to the user, what happened, and when. India Code was not asked and no findings were written. Before this change q09 went on to research five guessed Acts.
