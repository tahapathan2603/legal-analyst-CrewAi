# Phase 9 test migration

The test files as they stood before Phase 9 were rebuilt from the editor's saved history and compared with today's. Before: 461 test cases. Now: 569. The one file without saved history, `test_act_scopes_and_provenance.py`, had two tests edited and none removed.

**25 test functions no longer exist under their old names.** My earlier summary understated this. 21 have a direct replacement or are covered elsewhere, 2 are weaker, and 2 have lost coverage.

Other tests kept their names but had expected values changed. Most changes are the new prompt headings, the answer format or the text budget.

## Lost

| Old test | What is no longer protected |
|---|---|
| `test_footnotes_are_kept_when_text_is_cut` | Amendment footnotes reached the model. Now they are in neither the prompt nor the report. They remain only in the saved run state. **This is a real loss of information, and a code comment wrongly says otherwise.** |
| `test_statutory_leads_identified_and_marked_unverified` | The prompt labelled the analyst's suggestions as unverified. The prompt no longer lists them, so the label has no place. Low risk. |

## Weaker

| Old test | Now |
|---|---|
| `test_unsupported_absence_claim_about_a_partial_section_is_rejected` | Before, any unlimited "the section does not say" was refused if part was unseen. Now it is refused only if an unseen part uses the same words, and otherwise kept with a warning. Intended, because the old rule caused 11 wrong refusals. A false claim in different words can now pass. |
| `test_the_saved_wrong_absence_claim_is_now_rejected` | Checked three saved claims (Q3, Q4, Q5). Its replacement checks Q3. Replaying all three by hand: Q3 and Q4 are still refused. Q5, on procedure, is kept. |

## Replaced or covered elsewhere

| Old test | Covered now by |
|---|---|
| `test_unanswered_reason_cannot_say_the_law_is_silent_...` | `test_unanswered_reason_cannot_deny_what_an_unseen_part_says` |
| `test_oversized_request_is_trimmed_before_sending` | `test_oversized_request_is_fitted_before_sending` |
| `test_one_413_is_followed_by_a_smaller_request_and_recorded` | `test_a_413_repeats_the_same_request_with_all_its_evidence` (behaviour reversed on purpose) |
| `test_retry_answers_are_checked_as_strictly_as_the_first` | `test_the_retry_is_checked_as_strictly_as_the_first` |
| `test_task_2_material_labels_provenance` | `test_provenance_is_kept_for_the_report_not_sent_to_the_model` |
| `test_failed_discovery_reason_reaches_task_2` | `test_failed_discovery_is_named_to_task_2_and_explained_in_the_report` |
| `test_text_budget_is_unchanged_with_discovery` | `test_text_budget_holds_with_discovery` |
| `test_invented_text_is_rejected_and_corrected_end_to_end` | `test_a_finding_without_real_evidence_is_refused_and_corrected_end_to_end` |
| `test_misreported_metadata_is_caught_in_task_2` | `test_the_model_cannot_misreport_a_url_or_status` |
| `test_retry_after_413_sends_less` | Behaviour removed on purpose; the same-request test above |
| `test_truncated_text_is_labelled_incomplete` | `test_truncated_text_is_labelled` |
| `test_complete_text_has_no_incomplete_label` | `test_complete_text_is_labelled_whole` |
| `test_act_only_leads_are_listed_as_not_attempted` | `test_act_only_leads_are_listed_as_not_retrieved` |
| `test_lookups_with_invented_sections_are_ignored` | `test_lookups_with_invented_sections_are_left_out` |
| `test_partially_answered_rule_is_stated_up_front` | `test_status_rules_are_stated_up_front` |
| `test_request_too_large_is_recognised` | `test_llm_failures.py` |
| `test_oversized_task2_is_retried_once_with_less_text` | The same-request test above |
| `test_second_413_fails_instead_of_looping` | `test_repeated_413s_stop_with_the_evidence_kept` |
| `test_other_errors_are_not_retried` | `test_errors_retrying_cannot_fix_are_not_retried`. Server errors are now retried, at most twice. |
| `test_flow_makes_the_researcher_report_s73` | `test_s73_is_reported_even_if_the_researcher_ignores_it` |
| `test_flow_fails_if_the_researcher_keeps_skipping_s73` | The same test: code now writes the list, so it cannot be skipped |

## Independent check

Twenty safety checks were switched off one at a time, and a test failed every time (`evaluation_runs/phase9/mutation_checks.txt`). That covers those twenty checks, not everything the old tests touched. It did not reveal the footnote loss.

## Update: footnotes restored

After the Q01 live run, footnotes were added to the report, next to each section, with tests. They still do not go to the model. The "Lost" entry above describes the state before that fix.

## Suggested follow-up

1. Done: footnotes are in the report and tested.
2. Add the saved Q4 claim to the tests.
3. Add a test that records the known limit: a false "not stated" claim in different words is kept.
