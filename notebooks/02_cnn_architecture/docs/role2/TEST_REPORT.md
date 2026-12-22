# Test report — Role 2 CNN

**Rule:** the "Actual" column holds only results that were really executed. Anything not run says **"not yet run"**.

## 1. Run so far (AI generation environment)

| Item | Value |
|---|---|
| Date | 2026-11-09 |
| Where | AI assistant's cloud workspace (Linux, CPU only) |
| Python | 3.13.18; pytest 9.1.1 |
| TensorFlow / Keras | **Not installed** (the workspace could not reach the package index) |
| Data | Synthetic clean dataset built by `tests/conftest.py` (tiny JPEGs, 64×48 and 72×48), **not FIgLib** |
| Command | `python -m pytest -v -rs` |
| Result | **41 passed, 20 skipped, 0 failed** (all 20 skips: "needs TensorFlow + Keras") |
| Also run | `python -m py_compile` on every `.py` file (no errors); `pytest -m "not slow"` → 41 passed, 18 skipped, 2 deselected |

**What this proves:** data access, data checks, configuration rules, hand-calculated parameter counts, prediction-file format, test-split blocking and the validation-analysis code work on synthetic data.
**What it does not prove:** anything that builds, trains, saves or runs the Keras model. Those tests exist but have **not yet run**.

## 2. To do in Colab (fill in yourself)

| Item | Value |
|---|---|
| Date | |
| Hardware (GPU type) | |
| TensorFlow / Keras versions | (from `experiments/runs/<run>/versions.json`) |
| `python -m pytest -q -m "not slow"` | |
| `python -m pytest -q -m slow` | |
| Failures and fixes | |

## 3. Per-test results

### `tests/test_data_access.py` — finding and checking the clean data (U1)

| Test | Expected | Actual (Nov 9) |
|---|---|---|
| `test_cli_argument_wins_over_environment_and_config` | `--clean-data` used even when env and config are set | PASS |
| `test_environment_wins_over_config` | `WILDFIRE_CLEAN_DATA` beats the config | PASS |
| `test_config_used_when_nothing_else_given` | config folder used | PASS |
| `test_prompt_used_when_nothing_valid_and_retries` | asks; a bad answer is retried | PASS |
| `test_prompt_gives_up_after_three_attempts` | stops after 3 bad answers | PASS |
| `test_wrong_cli_path_is_not_silently_replaced_by_config` | a wrong `--clean-data` never falls back to the config | PASS |
| `test_no_prompt_fails_fast_without_asking` | `--no-prompt` stops with a message, never waits | PASS |
| `test_pytest_session_is_never_interactive` | pytest is detected as non-interactive | PASS |
| `test_manifest_csv_path_works` | the CSV itself can be given | PASS |
| `test_manifest_found_in_manifests_subfolder` | `manifests/images.csv` is found | PASS |
| `test_fatal_problems_stop_the_run` [missing column] | stops, names `event_group_id` | PASS |
| `test_fatal_problems_stop_the_run` [cross split] | event in two splits → stops ("leakage") | PASS |
| `test_fatal_problems_stop_the_run` [bad label] | label not 0/1 → stops | PASS |
| `test_missing_file_is_counted_reported_and_excluded` | missing image excluded and listed | PASS |
| `test_unreadable_image_is_counted_and_excluded` | corrupt image excluded and listed | PASS |
| `test_offset_disagreement_warns_but_never_changes_labels` | warning only; labels unchanged | PASS |
| `test_summary_counts_per_split` | images/events/smoke counts correct | PASS |
| `test_test_split_loaded_only_when_requested` | test rows counted, not loaded | PASS |
| `test_quick_check_only_samples_files` | `--quick-check` checks a sample | PASS |
| `test_status_filter_counts_removed_rows` | status filters remove and count rows | PASS |
| `test_data_source_json_version_and_fingerprint` | version tag + SHA-256 saved | PASS |
| `test_clean_data_folder_is_never_modified` | folder unchanged after the check | PASS |
| `test_local_copy_only_train_and_validation` | local copy excludes test | PASS |
| `test_local_copy_refuses_folder_inside_clean_data` | refuses to copy into the source | PASS |
| `test_splits_file_merged_when_manifest_has_no_split` | `--splits` file merged | PASS |

### `tests/test_cnn_model.py` — the model

| Test | Expected | Actual (Nov 9) |
|---|---|---|
| `test_expected_param_count_matches_hand_calculation` | 303,761 total / 302,801 trainable / 960 non-trainable; extractor 295,440 | PASS (pure Python) |
| `test_param_count_variants` | no BN 301,841; Flatten 1,901,201 | PASS (pure Python) |
| `test_batchnorm_small_batch_warning` | warning when BN and batch < 8 | PASS |
| `test_double_scaling_is_rejected` | pipeline + model scaling → error | PASS |
| `test_no_scaling_is_rejected` | no scaling anywhere → error | PASS |
| `test_accuracy_monitor_and_test_split_are_rejected` | accuracy monitor or test-as-train → error | PASS |
| `test_override_parsing_and_unknown_keys` | overrides parsed; typo → error | PASS |
| `test_output_shape_and_range` | output (n, 1), values in [0, 1] | not yet run (needs TF) |
| `test_keras_param_count_matches_expected` | Keras count = hand count | not yet run (needs TF) |
| `test_forward_pass_batch_sizes` [1, 8] | works at batch 1 and 8 | not yet run (needs TF) |
| `test_layer_names_and_separate_conv_bn_relu` | named, separate Conv/BN/ReLU layers; `z_code` length 128 | not yet run (needs TF) |
| `test_initial_loss_near_ln2` | untrained loss ≈ 0.693 | not yet run (needs TF) |
| `test_predictions_are_deterministic_in_inference_mode` | same input → same output | not yet run (needs TF) |
| `test_save_and_reload_give_identical_predictions` | `.keras` save/load round trip | not yet run (needs TF) |
| `test_two_extractor_builds_share_no_variables` | two builds = independent weights | not yet run (needs TF) |

### `tests/test_data_pipeline.py` — batches

| Test | Expected | Actual (Nov 9) |
|---|---|---|
| `test_subsample_events_keeps_whole_events` | quick-run subsample keeps whole fires | PASS |
| `test_first_training_batch_mixes_events_and_labels` | training stream is shuffled | not yet run (needs TF) |
| `test_evaluation_order_matches_manifest` | evaluation stream keeps manifest order | not yet run (needs TF) |
| `test_training_and_evaluation_paths_give_identical_tensors` | same preprocessing in both streams | not yet run (needs TF) |
| `test_shape_range_and_padding` | 64×64×3, [0, 1], padding where expected | not yet run (needs TF) |

### `tests/test_extractor_contract.py` — the Role 5 hand-off

| Test | Expected | Actual (Nov 9) |
|---|---|---|
| `test_prediction_frame_has_step23_columns_and_manifest_order` | Step 23 columns + extras, manifest order | PASS |
| `test_test_split_refused_without_flag` | test split blocked without `--allow-test` | PASS |
| `test_saved_extractor_loads_alone_with_same_weights` | extractor file loads alone, same outputs | not yet run (needs TF) |
| `test_time_distributed_wrap_shape` | (batch, 5, H, W, 3) → (batch, 5, 128) | not yet run (needs TF) |
| `test_frozen_extractor_has_no_trainable_weights_and_fixed_batchnorm` | frozen: 0 trainable; BN statistics fixed | not yet run (needs TF) |
| `test_compute_zcodes_in_manifest_order` | npz rows match manifest order | not yet run (needs TF) |
| `test_predict_split_writes_csv_and_blocks_test` | CSV written; test blocked | not yet run (needs TF) |

### `tests/test_evaluation.py` — analysis tools (added beyond the prompt's test list)

| Test | Expected | Actual (Nov 9) |
|---|---|---|
| `test_validation_analysis_writes_tables_and_figures` | curves, tables and report written | PASS |
| `test_validation_analysis_refuses_test_rows` | test rows → refused | PASS |
| `test_threshold_table_counts_are_consistent` | TP + FN = positives, etc. | PASS |
| `test_shortcut_check_runs_on_clean_data` | brightness baseline runs | PASS |
| `test_tsne_from_npz_writes_a_figure` | t-SNE figure written | PASS |
| `test_diagram_text_outputs_without_keras` | shape table + Mermaid written | PASS |

### `tests/test_training_smoke.py` — slow (`pytest -m slow`)

| Test | Expected | Actual (Nov 9) |
|---|---|---|
| `test_tiny_batch_can_be_memorized` | 32 easy images, 60 epochs → training loss < 0.1 or accuracy 1.0 | not yet run (needs TF) |
| `test_launcher_train_end_to_end` | `run_role2.py train` at 64×64 for 2 epochs finishes and returns 0 | not yet run (needs TF) |

## 4. Manual launcher checks (executed Nov 9 on the synthetic dataset)

| Check | Expected | Actual |
|---|---|---|
| `run_role2.py check --clean-data <demo> --no-prompt` | summary table, no questions | PASS: train 44 images / 3 events / 54.5% smoke; validation 22 / 2; test 11 "counted only, not loaded"; fingerprint `f7abd9d3753d5151…` |
| `check --clean-data /nope --no-prompt` | clear message, no fallback | PASS: "DATA PROBLEM … Folder not found: /nope …" |
| Interactive start (terminal) | asks, retries a bad path, summary, "Proceed?", menu | PASS (menus 2, 3 and quit tried) |
| `summary --override training.batch_size=4` | BatchNorm warning; hand counts | PASS (Keras part skipped: not installed) |
| `predict --split test` (no `--allow-test`) | refused | PASS: "NOT ALLOWED …" |
| `quick-train` without Keras | friendly message | PASS: "A required package is missing … pip install -r requirements-role2.txt" |

## 5. Real-data results

Not yet run. Record the first real training run here (run ID, dataset fingerprint, epochs run, best validation loss, PR-AUC, training time, hardware), copied from `experiments/experiment_log.csv`, never typed from memory.
