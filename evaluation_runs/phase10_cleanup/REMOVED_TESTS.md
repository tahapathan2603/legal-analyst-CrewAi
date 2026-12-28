# Every test removed in Phase 10.7

191 test functions are gone. 53 of them have a successor that checks the same promise on the new code; it is named after the arrow. The other 138 tested only the old search, which no longer exists. "x6" means a test ran with six sets of values. All of them can be read at commit `b534549`.

## test_act_scopes_and_provenance.py

- `flow_explains_every_origin_correctly_despite_the_model` → `the_flow_explains_every_origin_correctly_despite_the_model`
- `a_held_back_candidate_is_still_explained_as_discovered`
- `only_the_acts_own_terms_are_sent_to_india_code`

## test_evaluation.py

- `the_queue_finds_no_fewer_core_sections_than_it_did` → `the_picker_finds_no_fewer_needed_sections_than_it_did`

## test_findings_reliability.py

- `flow_findings_carry_code_provenance_despite_the_model` → `the_flow_explains_every_origin_correctly_despite_the_model`
- `model_cannot_supply_provenance` → `the_model_has_no_field_to_explain_provenance_in`
- `provenance_is_set_by_code` → `an_act_and_an_unknown_section_get_their_own_origin`
- `bar_scales_with_the_number_of_terms`
- `duplicates_are_recorded_as_decisions`
- `filtering_frees_lookups_and_respects_the_budget`
- `relevance_rules` x6
- `relevant_rera_candidates_survive`
- `weak_candidates_are_held_back_with_reasons`

## test_flow_discovery.py

- `everything_stays_unverified` → `the_flow_explains_every_origin_correctly_despite_the_model`
- `explicit_section_is_not_retrieved_twice` → `the_section_the_user_named_is_always_read_first`
- `explicit_subsection_counts_as_the_section` → `a_named_subsection_is_its_section_and_is_read_once`
- `failed_discovery_is_named_to_task_2_and_explained_in_the_report` → `the_researcher_sees_text_and_no_records`
- `flow_continues_when_discovery_fails` → `an_act_that_cannot_be_read_is_reported_and_the_rest_is_used`
- `flow_discovers_retrieves_and_reports_section_18` → `the_flow_reads_the_named_section_first_then_the_chosen_ones`
- `guardrail_accepts_a_retrieved_discovered_provision` → `honest_findings_pass`
- `guardrail_rejects_a_section_discovery_did_not_find` → `findings_cannot_claim_a_section_that_was_not_read`
- `guardrail_rejects_discovered_section_without_discovery` → `findings_cannot_claim_a_section_that_was_not_read`
- `guardrail_still_checks_quotes_of_discovered_sections` → `quote_checks_are_unchanged`
- `provenance_is_kept_for_the_report_not_sent_to_the_model` → `the_researcher_sees_text_and_no_records`
- `provenance_survives_the_handoff` → `the_state_can_be_saved_and_loaded`
- `same_act_twice_is_discovered_once` → `an_act_is_offered_once_however_often_the_plan_names_it`
- `search_terms_are_generated_from_the_plan` → `words_are_telling_and_without_the_acts_name`
- `search_terms_for_the_phase6_plan` → `the_words_most_texts_use_come_first`
- `text_budget_holds_with_discovery` → `the_text_budget_holds_for_many_sections`
- `the_researcher_does_not_choose_sections` → `researcher_has_no_tools`
- `act_only_rera_lead_discovers_section_18`
- `crashing_discover_is_recorded`
- `discovered_provisions_are_queued_after_explicit_leads`
- `discovery_failure_is_recorded_not_raised` x2
- `explicit_leads_use_the_budget_first`
- `explicit_only_flow_makes_no_discovery_search`
- `flow_continues_when_discovery_crashes`
- `flow_never_makes_more_than_five_lookups`
- `flows_do_not_share_discovery_state`
- `lookups_never_exceed_the_limit`
- `no_discovery_when_explicit_leads_fill_the_budget`
- `plan_without_act_only_leads_needs_no_discovery`
- `search_terms_ignore_raw_query_text`
- `wrong_llm_provenance_is_not_a_guardrail_concern`

## test_india_code_discovery.py

- `accepts_a_validated_request`
- `act_record_without_act_id_is_malformed`
- `act_without_year_is_noted`
- `all_section_records_unusable_is_malformed`
- `ambiguous_act`
- `candidates_keep_act_metadata_and_request`
- `consumer_protection_discovery`
- `definitions_is_demoted_not_excluded`
- `everything_is_unverified` x5
- `generic_titles` x10
- `hits_from_other_acts_are_dropped`
- `incomplete_and_duplicate_records_are_skipped`
- `invalid_requests` x5
- `make_snippet_word_boundaries_and_fallback`
- `malformed_responses` x8
- `no_candidates`
- `original_india_code_ranks_are_kept`
- `query_built_only_from_validated_terms`
- `raw_user_text_is_rejected`
- `record_with_bad_uuid_is_skipped`
- `rejected_act_query_is_invalid_input`
- `rejected_section_query_is_invalid_input_not_outage` x2
- `repealed_act_is_noted`
- `rera_live_regression_section_18_outranks_section_40`
- `rera_refund_discovery_finds_sections_18_and_19`
- `result_round_trips_through_json`
- `server_rank_breaks_ties`
- `snippet_contains_the_match`
- `snippets_are_verbatim_and_bounded` x2
- `source_unavailable` x8
- `source_urls_are_india_code_items`
- `specific_titles` x5
- `synonym_terms_close_the_gap`
- `term_matches_word_prefix_only`
- `title_weight_outranks_a_weak_server_rank`
- `unknown_act`
- `unsafe_act_id_from_india_code_is_not_inserted`
- `unsafe_terms_never_reach_india_code` x8
- `vocabulary_gap_single_term_misses_section_18`

## test_india_code_index.py

- `a_failed_replacement_check_is_reported` → `an_unknown_name_is_never_called_repealed`
- `a_replacement_already_in_the_plan_is_searched_once` → `an_act_is_offered_once_however_often_the_plan_names_it`
- `a_section_the_user_named_is_looked_up_whatever_its_title` → `the_section_the_user_named_is_always_read_first`
- `no_replacement_leaves_the_act_not_found` → `an_unknown_name_is_never_called_repealed`
- `one_replacement_is_searched_and_labelled` → `one_replacement_is_read_but_the_old_section_number_is_not_used_in_it`
- `several_replacements_are_reported_and_none_is_chosen` → `no_choice_is_made_between_two_replacements`
- `a_contradicted_number_waits_behind_an_unchecked_one`
- `a_flow_with_its_own_india_code_never_goes_live`
- `a_second_strong_section_goes_before_another_acts_weak_one`
- `an_unavailable_index_is_recorded_and_changes_nothing_else`
- `an_unsafe_act_id_is_never_sent`
- `checked_titles_decide_the_order_of_suggestions`
- `hyphenated_act_ids_are_accepted`
- `known_limit_consumer_complaint_sections_are_still_missed`
- `saved_plans_ask_for_better_sections_than_before`
- `section_titles_are_one_request_and_only_for_this_act`
- `title_support` x5

## test_legal_research_flow.py

- `missing_plan_is_rejected_by_the_research_step`

## test_legal_researcher.py

- `findings_task_gets_real_tool_results_built_by_code` → `findings_task_gets_the_text_that_was_read`
- `source_unavailable_end_to_end` → `an_act_that_cannot_be_read_end_to_end`

## test_legislation.py

- `a_flow_with_its_own_india_code_never_opens_the_live_store`

## test_researcher_budget_and_leads.py

- `act_only_leads_are_listed_as_not_retrieved` → `an_act_that_was_not_read_is_listed_as_not_retrieved`
- `act_only_leads_are_never_queued_for_lookup`
- `lookups_with_invented_sections_are_left_out`

## test_retrieval_priority.py

- `a_consistent_suggestion_keeps_the_combined_boost_and_a_mismatch_loses_it`
- `a_mismatched_candidate_stays_eligible_after_plain_discovered_ones`
- `acts_the_analyst_added_rank_after_the_users_acts`
- `consistency_is_unknown_without_a_title_or_a_usable_reason`
- `deduplication_is_preserved`
- `discovery_searches_the_users_act_first`
- `fair_allocation_still_gives_every_act_one_lookup`
- `half_the_reason_words_in_the_snippet_count_as_consistent`
- `only_suggested_sections_fill_what_is_left_users_act_first_then_confidence`
- `priority_key_order`
- `stage_3_consistency_checks`
- `stage_3_rera_s20_no_longer_jumps_ahead_of_s19`
- `user_explicit_sections_still_come_first`

## test_retrieval_queue.py

- `duplicate_plan_leads_are_retrieved_once` → `an_act_is_offered_once_however_often_the_plan_names_it`
- `explicit_ica_73_is_retrieved_before_discovered_candidates` → `the_flow_reads_the_named_section_first_then_the_chosen_ones`
- `failed_lookup_is_recorded_and_later_lookups_still_run` → `an_act_that_cannot_be_read_is_reported_and_the_rest_is_used`
- `findings_cannot_claim_a_lookup_that_was_not_made` → `findings_cannot_claim_a_section_that_was_not_read`
- `findings_provenance_separates_user_analyst_and_discovery` → `the_flow_explains_every_origin_correctly_despite_the_model`
- `findings_that_leave_out_retrieved_s73_are_rejected` → `findings_that_leave_out_a_section_that_was_read_are_rejected`
- `five_lookup_limit_is_enforced` → `what_goes_over_the_limit_is_named`
- `flow_checks_the_real_query_not_the_models_copy` → `the_flow_checks_the_real_query_not_the_models_copy`
- `flow_findings_carry_code_provenance` → `the_flow_explains_every_origin_correctly_despite_the_model`
- `flow_hands_the_real_retrieved_text_to_task_2` → `the_flow_reads_the_named_section_first_then_the_chosen_ones`
- `flow_reports_a_failed_lookup_and_keeps_the_rest` → `an_act_that_cannot_be_read_is_reported_and_the_rest_is_used`
- `flow_requests_each_provision_from_india_code_once` → `the_acts_are_read_once_even_if_the_answer_is_refused`
- `guardrail_uses_recorded_results_without_network_requests` → `the_acts_are_read_once_even_if_the_answer_is_refused`
- `offline_s73_is_the_recorded_live_result` → `the_offline_acts_are_the_recorded_text`
- `recorded_result_is_the_truth_even_if_india_code_differs_now` → `claiming_retrieval_that_failed_is_flagged`
- `retrieval_failure_stops_the_flow_before_the_researcher` → `an_error_while_choosing_stops_the_flow_before_the_researcher`
- `s73_is_reported_even_if_the_researcher_ignores_it` → `the_list_of_provisions_does_not_depend_on_the_model`
- `the_models_label_alone_does_not_make_a_section_user_explicit` → `the_models_label_alone_does_not_make_a_section_the_users`
- `a_duplicate_does_not_use_up_an_act_s_first_slot`
- `a_later_act_is_not_starved_by_an_earlier_one`
- `a_mismatch_warns_in_the_flow_but_keeps_the_section`
- `a_section_both_suggested_and_discovered_goes_first_and_once`
- `an_act_that_cannot_get_a_lookup_is_not_searched_and_says_why`
- `crashing_lookup_is_recorded_and_later_lookups_still_run`
- `discovered_copy_of_an_explicit_lead_is_retrieved_once`
- `discovered_rera_18_is_retrieved_afterwards_with_its_provenance`
- `discovered_section_may_be_reported_under_the_plan_s_act_name`
- `discovery_runs_for_an_act_with_only_analyst_suggestions`
- `each_act_gets_one_section_before_any_gets_a_second`
- `explicit_leads_still_fill_the_queue_first`
- `one_section_reached_by_two_act_names_is_reported_once`
- `same_india_code_section_under_another_name_is_queued_once`
- `section_title_check` x5
- `suggestions_compete_after_every_act_had_a_turn`
- `the_stage_1_plan_no_longer_starves_rera`
- `tool_usage_limit_backs_up_the_queue`
- `two_acts_are_discovered_and_shared_end_to_end`
- `user_named_first_then_suggestions_by_confidence`
- `without_discovery_act_only_leads_are_not_looked_up`

## test_section_picker.py

- `an_error_in_the_program_does_not_stop_the_run_either` → `an_error_while_choosing_stops_the_flow_before_the_researcher`
- `if_the_choice_fails_the_old_search_runs_and_the_report_says_so` x3 → `if_the_model_cannot_choose_code_does_and_the_report_says_so`
- `the_flow_reads_the_chosen_sections_and_skips_the_search` → `the_flow_reads_the_named_section_first_then_the_chosen_ones`
- `the_old_search_can_be_asked_for`

## test_source_discovery.py

- `act_fixture_gives_the_act_id`
- `act_not_found_has_no_act`
- `ambiguous_result_has_no_act_or_candidates`
- `candidate_origin_cannot_claim_another_source`
- `candidate_provenance_and_metadata_survive_a_round_trip`
- `candidate_rejects_incomplete_data` x8
- `candidate_rejects_invalid_values` x13
- `candidates_and_results_are_always_unverified`
- `candidates_found_needs_candidates`
- `failures_carry_no_candidates` x2
- `fixture_has_many_acts_with_one_name`
- `invalid_input_result_may_lack_a_request`
- `no_candidates_needs_the_act_and_the_query`
- `no_candidates_result`
- `only_invalid_input_may_lack_a_request`
- `rejected_query_is_invalid_input`
- `request_rejects_bad_fields` x5
- `request_rejects_unsafe_or_bad_terms` x10
- `rera_fixture_is_relevance_ordered_with_full_text_and_no_snippets`
- `result_needs_a_timezone_aware_time`
- `result_rejects_inconsistent_candidates`
- `snippet_is_verbatim_section_text`
- `title_match_needs_a_title`
- `valid_result_from_real_fixture`

## test_tool_run_isolation.py

- `reused_tool_second_run_has_only_its_own_results` → `a_second_run_with_the_same_agent_sees_only_its_own_text`
- `flows_sharing_one_tool_keep_separate_lookup_counts`
- `lookup_limit_still_applies_within_a_run`
- `spent_limit_does_not_carry_into_the_next_run`

# Removed when the folder was cleaned up

The same evening, with the single-section lookup and its CrewAI tool. 23 test functions, of which 8 have a successor. The other 15 tested only that lookup. They can be read at commit `11d9776`.

## test_statute_retrieval.py

- `section_formats_accepted` → `a_section_number_is_read_however_it_is_written`
- `invalid_input_rejected_without_any_request` → `what_is_not_a_section_number_or_an_act_is_refused`
- `successful_retrieval_of_section_74` → `the_offline_acts_are_the_recorded_text`
- `source_url_and_metadata_preserved` → `the_offline_acts_are_the_recorded_text`
- `non_json_response_is_malformed` → `an_answer_in_another_shape_is_an_error`
- `unexpected_json_structure_is_malformed` → `an_answer_in_another_shape_is_an_error`
- `html_to_text` → `html_becomes_plain_text`
- `subsection_request_returns_whole_section_with_limitation`
- `act_name_without_year_matches_with_limitation`
- `act_not_found`
- `wrong_year_is_not_silently_matched`
- `section_not_found`
- `duplicate_section_records_are_ambiguous`
- `http_error_reported_as_source_unavailable`
- `network_errors_reported_as_source_unavailable`
- `section_record_without_text_is_malformed`
- `section_record_without_id_is_malformed`
- `tool_run_returns_typed_result`
- `tool_output_for_agent_is_json`
- `tool_rejects_blank_arguments_before_running`
- `only_successful_retrievals_are_cached`
- `start_run_clears_results_and_usage`

## test_legislation.py

- `find_act_ignores_amending_acts_too` → `an_amending_act_is_not_listed_as_an_act`
