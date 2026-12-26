# Research quality scores

**Provisional.** The expected answers of 10 of 10 cases have not been reviewed by a qualified person. Whether findings are right in law is not scored.

## evaluation_runs/phase8_ten_query

| Run | Status | Facts | Acts | Core retrieved | Core shown | Useful lookups | Quotes exact | Questions with findings | Calls | Tokens | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| q01/attempt1 | failed: findings rejected | right | 2/2 | 4/4 | 4/4 | 4/5 | - | 0/5 | 11 | 31379 | 159.38 |
| q02/attempt1 | failed: provider | right | 1/1 | 1/3 | 1/3 | 3/5 | - | 0/5 | 9 | 6173 | 31.02 |
| q02/attempt2 | completed | right | 1/1 | 1/3 | 1/3 | 3/5 | 3/3 | 2/5 | 5 | 16171 | 38.82 |
| q03/attempt1 | failed: provider | right | 2/2 | 2/4 | 2/4 | 5/5 | - | 0/4 | 16 | 23726 | 99.15 |
| q04/attempt1 | completed | right | 0/1 | - | - | 1/2 | 2/2 | 2/6 | 8 | 12351 | 79.2 |
| q05/attempt1 | failed: provider | right | 1/1 | 2/3 | 2/3 | 2/5 | - | 0/4 | 8 | 6005 | 49.25 |
| q05/attempt2 | stopped (hung) | right | 1/1 | 2/3 | 2/3 | 2/5 | - | 0/4 | - | - | - |
| q06/attempt1 | failed: provider | right | 2/2 | 1/3 | 1/3 | 3/5 | - | 0/4 | 7 | 5706 | 16.18 |
| q07/attempt1 | failed: provider | right | 2/2 | 2/4 | 2/4 | 5/5 | - | 0/6 | 12 | 14331 | 68.04 |
| q08/attempt1 | failed: provider | right | 1/1 | 0/3 | 0/3 | 2/5 | - | 0/7 | 8 | 6221 | 51.6 |
| q09/attempt1 | stopped (hung) | wrong: should clarify | - | - | - | 0/4 | - | 0/5 | - | - | - |
| q10/attempt1 | completed | right | 0/1 | - | - | 1/1 | - | 0/5 | 3 | 11513 | 18.68 |

- Finished: 3 of 12 (25%)
- Fact decision right: 11 of 12 (92%)
- Expected Acts found: 13 of 15 (87%)
- Core sections retrieved: 15 of 30 (50%)
- Core sections shown to the model: 15 of 30 (50%)
- Lookups that were useful: 31 of 52 (60%)
- Quotes exact: 5 of 5 (100%)
- Needed Schedule entries found: 0 of 2 (0%)
- Core sections missed: Real Estate (Regulation and Development) Act, 2016 s.19 (q02/attempt1, q02/attempt2); Real Estate (Regulation and Development) Act, 2016 s.31 (q02/attempt1, q02/attempt2, q07/attempt1); Consumer Protection Act, 2019 s.35 (q03/attempt1, q08/attempt1); Sale of Goods Act, 1930 s.59 (q03/attempt1); Limitation Act, 1963 s.3 (q05/attempt1, q05/attempt2); Specific Relief Act, 1963 s.10 (q06/attempt1); Specific Relief Act, 1963 s.16 (q06/attempt1); Real Estate (Regulation and Development) Act, 2016 s.18 (q07/attempt1); Consumer Protection Act, 2019 s.34 (q08/attempt1); Consumer Protection Act, 2019 s.41 (q08/attempt1)

## evaluation_runs/phase9_live

| Run | Status | Facts | Acts | Core retrieved | Core shown | Useful lookups | Quotes exact | Questions with findings | Calls | Tokens | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| q01/attempt1 | failed: provider | right | 2/2 | 4/4 | 4/4 | 4/5 | - | 0/5 | 2 | 7539 | 10.75 |
| q01/attempt2 | completed | right | 2/2 | 4/4 | 4/4 | 5/5 | 14/14 | 4/4 | 4 | 11299 | 65.0 |
| q05/attempt1 | completed | right | 0/1 | 0/3 | 0/3 | 0/2 | - | 0/3 | 4 | 9845 | 78.5 |
| q05/attempt2 | completed | right | 1/1 | 2/3 | 2/3 | 2/5 | 6/6 | 3/4 | 2 | 8597 | 10.81 |
| q09/attempt1 | completed | wrong: should clarify | - | - | - | 0/5 | 26/26 | 3/5 | 3 | 11541 | 21.68 |

- Finished: 4 of 5 (80%)
- Fact decision right: 4 of 5 (80%)
- Expected Acts found: 5 of 6 (83%)
- Core sections retrieved: 10 of 14 (71%)
- Core sections shown to the model: 10 of 14 (71%)
- Lookups that were useful: 11 of 22 (50%)
- Quotes exact: 46 of 46 (100%)
- Needed Schedule entries found: 1 of 2 (50%)
- Core sections missed: Limitation Act, 1963 s.3 (q05/attempt1, q05/attempt2); Limitation Act, 1963 s.18 (q05/attempt1); Limitation Act, 1963 s.19 (q05/attempt1)
