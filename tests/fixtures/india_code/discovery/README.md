# India Code section search, recorded

A real response from India Code's public REST API
(`https://indiacode.gov.in/server/api/discover/search/objects`, DSpace 9),
captured on 2026-12-25. tests/acts.py reads the Act's sections from it. Curation only: `_links` blocks (navigation
URLs our code never reads) are removed. Metadata values are unchanged.

| File | Query (abridged) | What it shows |
|---|---|---|
| `sections_rera_refund_interest_possession.json` | SECTION in RERA's act_id, `refund OR interest OR possession` (Step 3 live run, all 10 results kept) | s.19, s.2, s.18, s.13, s.11, s.17, s.46, s.40, s.10, s.14 (29 matches), each with its full text |
