# Role 2 — Custom CNN (from scratch) for wildfire smoke

SEIS 764 Team A · Model A (single image) · its feature extractor is reused by Role 5's CNN-LSTM.

> **Historical development status:** generated with AI assistance on Nov 9, 2026. The data-access, configuration, parameter-count and evaluation code was **executed and tested**. Every TensorFlow step (building, training, saving, predicting) is **written but not yet run**. See `TEST_REPORT.md` and `GENERATION_REPORT.md`.

---

## Final integration and verification — December 22, 2026

The Role 2 development branch has been integrated into the
project's main branch. Original development documentation,
source code, notebooks, and AI assistance disclosures have
been preserved.

The historical development status above describes the state
of the component when its original documentation was created.
Subsequent development and final repository testing have
superseded that initial testing status.

### Final automated verification

| Verification component | Result |
|---|---|
| Tests collected | 61 |
| Selected tests passed | 59 |
| Selected tests failed | 0 |
| Slow tests deselected | 2 |
| Execution time | 20.88 seconds |

Final testing exercised TensorFlow/Keras model construction,
parameter counts, forward inference, feature extraction,
model serialization, prediction consistency, data access,
preprocessing, and evaluation utilities.

The test suite reported 408 Keras/NumPy deprecation warnings
and two optimizer variable-loading warnings. All selected
tests passed. These results do not establish complete
end-to-end training reproducibility.

### Execution context

The original instructions below are retained as development
documentation. Run component-specific commands from
`notebooks/02_cnn_architecture/`.

Historical Google Drive paths and manifest conventions may
require adjustment to match the final shared project storage.
Compatibility with every final dataset artifact was not
independently verified during repository integration.

Review the completed research notebooks and saved outputs
before initiating new training or overwriting artifacts.

### Project documentation

- [Main project README](../../../../README.md)
- [Final repository verification](../../../../docs/FINAL_VERIFICATION.md)
- [AI assistance disclosure](AI_ASSISTANCE_DISCLOSURE.md)

---

## 1. Quick start in Google Colab

```python
# Cell 1 — get the code (or upload the role2_cnn folder to Drive and cd into it)
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/SEIS764-Wildfire/role2_cnn

# Cell 2 — install what Colab does not already have (TensorFlow is preinstalled)
!pip install -q pyyaml pydot
!apt-get -qq install graphviz      # only needed for the plot_model diagram

# Cell 3 — run the tests that need no real data (about a minute)
!python -m pytest -q -m "not slow"
!python -m pytest -q -m slow       # short training on synthetic images

# Cell 4 — start the program; it asks where the clean data is
%run run_role2.py
```

Use `%run` (not `!python`) for the interactive menu so the questions appear in the notebook.

## 2. Quick start on your own computer

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-role2.txt
python -m pytest -q -m "not slow"
python run_role2.py
```

---

## 3. Accessing the clean data

The program needs **Role 1's cleaned dataset**: a folder that contains the manifest (`images.csv`) and the images the manifest points to.

### Four ways to give the location (the first one that works is used)

| # | How | Example | When to use it |
|---|---|---|---|
| 1 | Command-line flag | `python run_role2.py train --clean-data /content/drive/MyDrive/SEIS764-Wildfire/data/processed` | Scripts, Role 3 sweeps |
| 2 | Environment variable | `export WILDFIRE_CLEAN_DATA=/path/to/clean` | Same folder every time on one computer |
| 3 | Config file | `data.clean_data_dir` in `configs/cnn_baseline.yaml` | The team's agreed location |
| 4 | Typed answer | The program asks: *"Where is the cleaned dataset?"* | Interactive use (`python run_role2.py` or `%run`) |

Notes:
- You may give the folder or the manifest CSV itself. The manifest is searched in the folder, then in its `manifests/` subfolder.
- If you give a wrong `--clean-data`, the program **does not** silently fall back to the config. It asks you (interactive) or stops with a message (non-interactive).
- In Colab, a `/content/drive/...` path triggers an offer to mount Google Drive.
- With `--no-prompt`, or under CI/pytest, the program **never** waits for typing; it stops with a message naming `--clean-data`.
- If the manifest has no `split` column, give Role 1's splits file with `--splits splits.csv` (columns `event_group_id,split`).

### What the check looks at (read-only: nothing in the folder is ever changed)

| Check | If it fails |
|---|---|
| Required columns (`image_path, smoke_label, event_group_id, sequence_id, camera_id, capture_epoch_s, offset_s, split`) | **Stops**, naming the missing columns |
| Labels are 0 or 1 | **Stops**, with example rows |
| Leakage: an event or sequence in more than one split | **Stops**; contact Role 1 |
| Training and validation splits have usable rows | **Stops**; check split names and status filters |
| Labels agree with the offset rule (offset ≥ 0 → smoke) | Warning only; labels are **never** changed |
| `quality_status` / `label_status` filters (from the config) | Rows removed and counted |
| Image files exist (all, or a sample with `--quick-check`) | Missing files excluded and listed |
| A sample of images opens as 3-channel color | Unreadable or non-color files excluded and listed |

### Reading the summary

```
  split         images  events  sequences  cameras   smoke  no smoke  smoke %
  train          ...      ...      ...        ...      ...     ...       ...
  validation     ...
  test           ...                                                 (counted only, not loaded)
```

- **events** = distinct fires (`event_group_id`). A split's quality depends on how many *fires* it has, not just images.
- **smoke %** should be roughly similar across splits (about 50% in FIgLib).
- The **fingerprint** (SHA-256 of the manifest) and **dataset version** (`DATASET_VERSION.txt`) are saved with every run, so every model can be traced back to its exact data.

### Optional: copy to local disk (Colab)

Reading thousands of images from Google Drive is slow (course CNN-2 p.18). When the data is on Drive, the program offers to copy the **train and validation** images (never test) to `/content/clean_data_local`. Copies are verified and reused if you run again in the same Colab session.

### Check the data without training

```bash
python -m src.training.data_access --clean-data <folder>       # writes results/metrics/data_check_<time>.json
```

---

## 4. Commands

Every command accepts `--config`, `--override section.key=value` (repeatable), `--clean-data`, `--manifest`, `--splits`, `--quick-check`, `--no-prompt`, `--yes` and `--debug`.

| Menu | Command | What it does | Needs data? | Needs TensorFlow? |
|---|---|---|---|---|
| 1 | `python run_role2.py check` | Full data check | yes | no |
| 2 | `python run_role2.py summary` | Parameter counts (hand-calculated vs. Keras) | no | for the Keras part |
| 3 | `python run_role2.py diagram` | Shape table, Mermaid diagram, `plot_model` PNGs | no | for the PNGs |
| 4 | `python run_role2.py quick-train` | 6 fire events per split, 2 epochs | yes | yes |
| 5 | `python run_role2.py train` | Full training run | yes | yes |
| 6 | `python run_role2.py predict` | Validation predictions (Step 23 format) | yes | yes |
| 7 | `python run_role2.py validate` | Curves, confusion matrix, threshold table | no (uses predictions) | no |
| 8 | `python run_role2.py export` | Extractor + Z-codes for Role 5 | yes | yes |
| 9 | `python run_role2.py feature-maps` | Feature maps next to images (course CNN-4) | yes | yes |
| 10 | `python run_role2.py benchmark` | Inference speed + file size | optional | yes |
| — | `python run_role2.py shortcut-check` | Brightness-only baseline (lighting shortcut) | yes | no |

Examples:

```bash
python run_role2.py train --clean-data <folder> --yes --override training.learning_rate=0.0005
python run_role2.py predict --split test --allow-test --clean-data <folder>   # ONCE, by team decision
python run_role2.py benchmark --include-preprocessing --clean-data <folder>
```

## 5. Where outputs go

| Output | Location | In Git? |
|---|---|---|
| `best.keras`, `last.keras`, `smoke_feature_extractor.keras` | `<output.model_dir>/<run_id>/` (Google Drive) | **No** |
| Role 5 export (extractor + `zcodes_<split>.npz`) | `<model_dir>/<run_id>/role5_export/` | **No** |
| Run records: config, data source, summary, params, versions, history, metrics, run info, learning curves | `experiments/runs/<run_id>/` | yes (small text) |
| One row per run | `experiments/experiment_log.csv` | yes |
| Test-split use log | `experiments/test_split_use.log` | yes |
| Predictions, validation tables, benchmarks, data checks | `results/metrics/` | yes |
| Figures (diagram, curves, feature maps, t-SNE) | `results/figures/` | yes |

On a computer without `/content` (not Colab), checkpoints go to `local_models/cnn/`, which Git ignores.

## 6. Hand-offs

- **Role 3 (tuning):** read `TUNING_INTERFACE.md`. Change settings with `--override`; do not edit code. Extractor settings need Role 2 + Role 5 sign-off.
- **Role 5 (CNN-LSTM):** read `FEATURE_EXTRACTOR_CONTRACT.md`. Use menu 8 to export.
- **Role 6 (evaluation):** the predictions CSV (`results/metrics/predictions_<run>_<split>.csv`) has the Step 23 columns plus `image_path, sequence_id, offset_s, split, run_id`.

## 7. Troubleshooting

| Problem | What to do |
|---|---|
| "Folder not found" or "No images.csv" | Check the path. In Colab, mount Drive first. Give the folder that **contains** `images.csv`. |
| Training is very slow on Colab | Accept the local-copy offer; or set `data.cache: disk` with `data.cache_dir: /content/tf_cache`. |
| "ran out of memory" | `--override training.batch_size=16` (keep ≥ 8 with BatchNorm), or a smaller input size; restart the runtime. |
| Diagram PNG skipped | Colab: `!apt-get -qq install graphviz && pip install pydot`. The Mermaid diagram and shape table are always written. |
| "A required package is missing" | `pip install -r requirements-role2.txt` |
| Disk cache error after an interrupted run | Delete the files in `data.cache_dir` and run again. |
| Anything else | Run again with `--debug` for full details. |
