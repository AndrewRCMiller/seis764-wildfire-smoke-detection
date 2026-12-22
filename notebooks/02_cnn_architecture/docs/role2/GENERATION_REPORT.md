# Generation report — Role 2 CNN (master prompt v2, Stage 5)

Generated Nov 9, 2026 by an AI assistant (Claude) from `Role2_CNN_Master_Prompt.md` v2. **Status of everything below: generated, not yet verified by the team.**

## 1. Files

| Path | Purpose | Executed here? |
|---|---|---|
| `run_role2.py` | Launcher: asks for and checks the clean data, then a menu; every item also a command | Yes (check, summary, diagram, error paths) |
| `configs/cnn_baseline.yaml` | All settings | Yes (loaded and validated) |
| `src/training/config.py` | Load, override, validate, hash config | Yes |
| `src/training/utils.py` | Logging, seeds, run IDs, JSON, SHA-256, yes/no questions | Yes |
| `src/training/data_access.py` | Find, check and summarize the clean data (U1) | Yes |
| `src/training/data.py` | tf.data pipeline | **No** (needs TF) |
| `src/training/train.py` | Training, checkpoints, experiment log | **No** (needs TF) |
| `src/models/cnn.py` | Feature extractor + CNN; hand parameter count | Parameter count yes; Keras build **no** |
| `src/models/extractor.py` | Save / load / freeze extractor; Z-codes; Role 5 export | **No** (needs TF) |
| `src/models/diagram.py` | Shape table, Mermaid, plot_model | Text outputs yes; plot_model **no** |
| `src/evaluation/predict.py` | Step 23 predictions; test-split guard | Format + guard yes; prediction **no** |
| `src/evaluation/validate.py` | Validation curves, tables, recall by minutes | Yes (synthetic predictions) |
| `src/evaluation/benchmark.py` | Inference time + file size (T6) | **No** (needs TF) |
| `src/evaluation/feature_maps.py` | Feature-map figures | **No** (needs TF) |
| `src/evaluation/zcode_tsne.py` | t-SNE of Z-codes | Yes (synthetic npz) |
| `src/evaluation/shortcut_check.py` | Brightness-only baseline | Yes (synthetic data) |
| `tests/*.py` (7 files) | 61 tests | 41 passed, 20 skipped (TF) |
| `docs/role2/*.md` (10 files) + `minimal_cnn_example.py` | Documentation, learning version | Example **not run** (52 lines) |
| `results/figures/architecture_*` | Shape table, Mermaid text, rendered PNG | Yes |
| `requirements-role2.txt`, `.gitignore.role2` | Packaging | — |

**Additions beyond the prompt's list:** `tests/test_evaluation.py` (tests the analysis tools) and `architecture_mermaid.png` (rendered so a diagram exists without Graphviz). **Not created:** `src/preprocessing/` (Role 1's folder).

## 2. Executed vs. not executed

- **Executed:** pytest (41 passed, 20 skipped), `py_compile` of every file, launcher demos on a synthetic dataset. Details in `TEST_REPORT.md`.
- **Not executed:** every TensorFlow step (build, train, save, predict, export, benchmark, feature maps) and `minimal_cnn_example.py`. TensorFlow could not be installed in the generation workspace.
- **No results on FIgLib exist.** No metric, timing or accuracy in these files was measured.

## 3. Parameter counts

| Model | Expected (hand formula, `expected_param_count`) | Keras count |
|---|---:|---|
| Default (224×224, BN, GAP) | 303,761 total; 302,801 trainable; 960 non-trainable | not yet run |
| Feature extractor only | 295,440 | not yet run |
| Head only | 8,321 | not yet run |
| Without BatchNorm | 301,841 | not yet run |
| Flatten instead of GAP | 1,901,201 | not yet run |

The 303,761 cross-check: conv layers 293,520 + BatchNorm 1,920 (4 per channel × 480 channels; half are the 960 non-trainable moving statistics) + Dense 8,256 + output 65. Parameter counts do not depend on input size with GAP (they do with Flatten). `test_keras_param_count_matches_expected` compares Keras with the formula once TF is available.

## 4. Assumptions

All 20 Section 0 decisions were "default"; the defaults used and their impact are in `OPEN_QUESTIONS.md`. The most consequential: 224 × 224 with padding; `quality_status` = `valid`; Role 1's pipeline not ready (fallback loader); weights option undecided (all three supported); freeze date TBD.

## 5. First-run order for you

1. Install: Colab `!pip install -q pyyaml pydot` (+ `!apt-get -qq install graphviz`), or `pip install -r requirements-role2.txt`
2. `python -m pytest -q -m "not slow"` → all should pass, none skipped
3. `python -m pytest -q -m slow` → the 2 training tests
4. `%run run_role2.py` → enter the clean-data folder; **read the data summary**
5. Menu 2 → model summary (hand count = Keras count?)
6. Menu 3 → diagram
7. Menu 4 → quick run (6 fires, 2 epochs)
8. Menu 5 → full baseline
9. Menu 6 → validation predictions
10. Menu 7 → validation analysis
11. Menu 10 → benchmark (write down the hardware)
12. Menu 8 → export for Role 5

Record every failure and fix in `TEST_REPORT.md` section 2.

## 6. Traceability

| ID | Requirement | Where | Evidence | Status |
|---|---|---|---|---|
| R1 | Conv, pooling and dense layers | `cnn.build_feature_extractor`, `cnn.build_cnn` | `test_layer_names_and_separate_conv_bn_relu`; `ARCHITECTURE.md` | generated, not yet verified |
| R2 | ReLU, sigmoid, BCE | `cnn.build_cnn`, `cnn.compile_model` | `test_output_shape_and_range`, `test_initial_loss_near_ln2` | generated, not yet verified |
| R3 | TensorFlow/Keras implementation | `src/models/cnn.py` | `test_keras_param_count_matches_expected` | generated, not yet verified |
| R4 | Training and validation code | `train.train`, `data.make_datasets` | `test_launcher_train_end_to_end`, `test_tiny_batch_can_be_memorized` | generated, not yet verified |
| R5 | Checkpoints + architecture documentation | `train.train` (best/last/extractor `.keras`); `ARCHITECTURE.md` | `test_save_and_reload_give_identical_predictions` | generated, not yet verified |
| R6 | Coordinate with Role 5 | `extractor.py`; `FEATURE_EXTRACTOR_CONTRACT.md` | `tests/test_extractor_contract.py` | generated, not yet verified; sign-off pending |
| D1 | Functional custom CNN | `cnn.build_and_compile` | `tests/test_cnn_model.py` | generated, not yet verified |
| D2 | Architecture diagram | `diagram.make_diagrams`; `results/figures/architecture_mermaid.png` | `test_diagram_text_outputs_without_keras` (passed) | text + Mermaid PNG verified; plot_model not yet run |
| D3 | Training code | `train.py`, `run_role2.py train` | `test_launcher_train_end_to_end` | generated, not yet verified |
| U1 | Ask for / accept the clean-data location, check, summarize | `data_access.get_clean_data`, `run_role2.Session.ensure_data` | 25 tests in `test_data_access.py` (passed); launcher demos | verified on synthetic data |
| T1 | Model summary | `run_role2.py summary`; `train._summary_text` | hand count printed (executed); Keras summary not yet run | partly verified |
| T2 | Short training run | `run_role2.py quick-train` | `test_launcher_train_end_to_end` | generated, not yet verified |
| T3 | Experiment log (Step 21) | `train.LOG_COLUMNS`, `train.append_experiment_log` | written by the slow test | generated, not yet verified |
| T4 | Step 23 predictions | `predict.build_prediction_frame`, `predict.predict_split` | `test_prediction_frame_has_step23_columns_and_manifest_order` (passed) | format verified; prediction not yet run |
| T5 | Report section 5 / slide 6 inputs | `REPORT_AND_SLIDE_INPUTS.md` | — | generated |
| T6 | Inference time + model size | `benchmark.benchmark_model` | not yet run | generated, not yet verified |

## 7. Final self-check (master prompt Section 14)

- [x] Every requirement R1–R6, D1–D3, U1 and T1–T6 maps to a file, function or test (table above)
- [x] Clean data located through CLI → environment → config → prompt; never prompts in non-interactive sessions (tested)
- [x] Data check covers columns, splits, leakage, labels, filters, files and summary; never writes into the clean-data folder (tested)
- [x] `data_source.json`, version tag and manifest fingerprint saved with every run and in the experiment log (data side tested; training side not yet run)
- [x] No pretrained weights; `from_logits=False` with the sigmoid (code reviewed; no `keras.applications` import)
- [x] Conv → BN → ReLU as separate named layers; increasing filters; two convolutions per pool; GAP Z-code; gradual dense bottleneck (code; Keras test not yet run)
- [x] Default parameter count computed by `expected_param_count`; 303,761 cross-check explained (tested)
- [x] Training stream shuffled inside `tf.data`; evaluation unshuffled with alignment tests (tests written, not yet run)
- [x] Test split blocked everywhere except `predict.py --allow-test` (tested)
- [x] Best, last and extractor saved as `.keras` outside Git (code; not yet run)
- [x] Experiment log has all Step 21 fields; predictions have all Step 23 fields
- [x] Extractor contract, `compute_zcodes`, `TimeDistributed` shape test, BN freezing and course-mapped weights options documented and tested (tests not yet run)
- [x] Diagram produced, with a fallback when Graphviz is missing; feature-map code written (feature maps not yet run)
- [x] No fabricated numbers; executed vs. not executed labeled
- [x] Open questions and AI-assistance disclosure files generated

A checked box means "addressed in the generated files", not "proven on real data".
