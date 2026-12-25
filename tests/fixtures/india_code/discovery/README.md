# India Code discovery fixtures

Real responses from India Code's public REST API
(`https://indiacode.gov.in/server/api/discover/search/objects`, DSpace 9),
captured on 2026-12-25 during the Phase 7 investigation. Curation only:
the result list is cut to the first N objects and `_links` blocks (navigation
URLs our code never reads) are removed. Metadata values are unchanged.

| File | Query (abridged) | What it shows |
|---|---|---|
| `act_search_rera.json` | ACT, CENTRAL, `dc.title:"real estate regulation and development act"` | One central Act; act_id `AC_CEN_17_19_00033_201616_1517807328405` |
| `sections_rera_refund_or.json` | SECTION in RERA's act_id, `refund OR return OR interest OR possession OR withdraw OR delay` | Relevance order: s.18, s.19, s.12, s.4, s.17 (31 matches). Full text included; `hitHighlights` empty |
| `sections_rera_refund_interest_possession.json` | SECTION in RERA's act_id, `refund OR interest OR possession` (Step 3 live run, all 10 results kept) | s.19, s.2, s.18, s.13, s.11, s.17, s.46, s.40, s.10, s.14 (29 matches). Ranking regression: s.18 (#3) must beat s.40 (#8, "interest" in its title) |
| `sections_rera_refund_only.json` | SECTION in RERA's act_id, `refund` | Vocabulary gap: only s.19 and s.2. s.18 ("return the amount ... with interest") never says "refund" |
| `act_search_consumer_protection.json` | ACT, CENTRAL, `dc.title:(consumer protection)` | One central Act: The Consumer Protection Act, 2019 |
| `sections_cpa_complaint_or.json` | SECTION in the Consumer Protection Act, 2019, `deficiency OR refund OR complaint OR compensation OR service` | s.39, s.2 (Definitions), s.85, s.35, s.38 (41 matches) |
| `act_search_repealing_amending.json` | ACT, CENTRAL, `dc.title:"repealing and amending act"` | 19 central Acts share the name (some titles repeat), i.e. ambiguous without a year |
| `error_422_unbalanced_quote.json` | A query containing an unbalanced `"` | India Code rejects malformed query syntax with HTTP 422 |

`../search_empty.json` (Phase 4) is a real empty result.
