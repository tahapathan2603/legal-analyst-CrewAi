# Phase 10.7, first part: removing the old search

28 December 2026. Offline: no request was sent to the model. The second part, the ten queries live, has not been run.

## Result

| | Before (`b534549`) | After |
|---|---|---|
| Lines in `src/` | 7,135 | **5,684** |
| Tests, all passing | 757 | 508 |
| Safety checks that the tests notice when switched off | 73 of 73 | 74 of 74 |
| Needed sections found by the model, saved choices (run3) | 20 of 24 | 20 of 24 |
| The same, eight newer cases | 22 of 22 | 22 of 22 |

Both requests to the model, and the notes in the report, were built with the old and the new code for 17 saved cases. **They are identical**, so a normal run asks the model exactly what it asked before.

## What was removed

The search by keywords that ran before Phase 10.3 and stayed as a fallback: `india_code_discovery.py`, `provision_discovery.py`, `retrieval_queue.py`, `section_check.py`, `schemas/discovery.py`, two Flow steps, and the options `--old-search` and `--no-discovery`.

What the rest still needs moved to `src/tasks/search_words.py` (the telling words of a plan) and `src/tasks/source_notes.py` (what the report says about Acts that were not read, replaced or shortened).

## What happens now if the model cannot choose sections

Code ranks the Acts' own lists of sections by the words they share with each question and reads the best four per question, up to ten in all. The report says so, and that relevant sections are more likely to be missing.

| Needed sections found | Original cases | Newer cases |
|---|---|---|
| Model | 20 of 24 | 22 of 22 |
| Code, new fallback | 14 of 24 | 16 of 22 |
| Code, old search | 14 of 24 | not measured |

## Behaviour that changed

- **A program error while choosing sections stops the run**, with a report of what was done. Before, the old search took over and hid the error. An Act that cannot be read, or a model that does not answer, still does not stop the run.
- **Section numbers suggested by the analyst are never read.** The old search used them as candidates. With the picker they were already ignored.
- **The warning "this title does not fit the analyst's reason" is gone**, because it was about those suggestions.
- A run can name two new origins for a section: `word_match` replaces `india_code_discovery`; `schedule_match` and `analyst_suggestion` no longer occur.

## Tests

Every removed test is listed in [REMOVED_TESTS.md](REMOVED_TESTS.md): 191 test functions, of which 53 have a successor on the new code. The other 138 tested only the old search.

Flow tests now run on India Code's recorded text of two Acts, read by the real store code (`tests/acts.py`). Runs saved in Phase 8 are still replayed; the sections the old search found are treated as chosen.

Switched-off checks (`evaluation_runs/phase9/mutation_checks.py`): five were removed with their code, about replacements, wrong titles, unmatched Acts, weak hits and errors while choosing. Six were added, about the new fallback and about what may be reported as read.

## Limits

- The tests hold a floor under the model's saved choices (20 of 24). The fallback's 14 of 24 is not held by a test, because it needs the full text of the Acts. `python -m evaluation.compare_pickers` measures it.
- The needed sections are provisional: no qualified person has reviewed them.
- These old scripts import removed code and run only at commit `b534549`: `phase8_ten_query/coverage/probe.py`, `phase8_stage3/discovery_compare.py`, `phase9/queue_replay.py`, and the two `verify_report.py` in `phase8_stage2_controlled` and `phase8_stage3`.

## Next

The ten queries live, with a full daily allowance. That also has to show whether the q03 fix works.
