# Phase 10.3: live run of the whole Flow

The raw records of these runs were removed in the clean-up of 28 December 2026. They are in the repository's history at commit `11d9776`.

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

# Phase 10.4: q08, a query with enough facts

26 December 2026, Groq directly, one run, on commit e528513. Completed.

| | |
|---|---|
| Needed sections found and shown | 3 of 3 (34, 35, 41) |
| Quotes exact | 12 of 12 |
| Questions with findings | 4 of 4, all marked partly answered |
| Tokens | 12,517 (analyst 4,102, picker 3,296, researcher 5,119) |
| Requests | 5: 3 answered, 2 refused by the per-minute limit and repeated |
| Seconds | 49.1, of which 40 were waiting |

## Read by hand, not by a lawyer

- Right and useful: where to file (s.35), appeal to the State Commission within 45 days (s.41) and to the National Commission within 30 days (s.51).
- **Out of date in practice, without a warning.** The report says the District Commission hears complaints up to one crore rupees, "subject to any other value prescribed by the Central Government" (s.34). Rules of 30 December 2021 lowered this to fifty lakh ([press release](https://pib.gov.in/PressReleasePage.aspx?PRID=1786342)). The quote is exact and the Act does say one crore, but the platform reads Acts, not rules. The check for details left to rules looks for "prescribed", not "prescribe", and stays silent when the finding itself mentions prescribing.
- Missing: appeal from the National Commission. The picker did not choose s.67. The report says for revision, but not for this, that something was not found.
- Weak: question 4 (other forums) is answered with how mediation cells are set up.
- One false alarm: "forty-five", written with a special hyphen, was read as 40 and 5.
