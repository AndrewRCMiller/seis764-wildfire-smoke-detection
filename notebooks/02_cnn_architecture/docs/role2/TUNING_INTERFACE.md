# Tuning interface — Role 2 → Role 3

Role 3 tunes the CNN by **changing settings, not code** (team guide Steps 20–22). Every setting is in `configs/cnn_baseline.yaml` and can be overridden per run.

## 1. How to run an experiment

```bash
python run_role2.py train --clean-data <folder> --yes \
    --override training.learning_rate=0.0005 \
    --override model.dropout_rate=0.3 \
    --notes "lr 5e-4, dropout 0.3"
```

- `--override` is repeatable; values are read as YAML (`0.0005`, `[32, 64]`, `null`, `true`).
- A misspelled key stops the run with an error instead of being ignored.
- `--yes` skips confirmations; `--no-prompt` guarantees no questions (for loops and scripts).
- Quick check of a setting: `python run_role2.py quick-train ...` (6 fire events per split, 2 epochs).

## 2. Settings

"Changes extractor?" = **Y** means the change also changes what Role 5 receives. Those need Role 2 + Role 5 sign-off and must be applied to both models (see `FEATURE_EXTRACTOR_CONTRACT.md`).

| Key | Default | Suggested range to explore | Changes extractor? | Notes |
|---|---|---|---|---|
| `training.learning_rate` | 0.001 | 1e-4 – 3e-3 | N | team default (Step 20) |
| `training.batch_size` | 32 | 16 – 64 | N | keep ≥ 8 with BatchNorm (course CNN-2 p.25) |
| `training.epochs` | 30 | 20 – 60 | N | maximum; early stopping usually ends sooner |
| `training.early_stopping_patience` | 5 | 3 – 10 | N | stopping ≠ "cannot improve" (course NN-6 p.7) |
| `training.checkpoint_monitor` / `checkpoint_mode` | val_loss / min | val_pr_auc / max | N | never an accuracy metric |
| `training.class_weight` | null | null, balanced, {0: 1, 1: 2} | N | data are ~50/50; weighting smoke trades precision for recall |
| `training.optimizer` | adam | adam, sgd | N | sgd uses momentum 0.9 |
| `model.dropout_rate` | 0.0 | 0.0 – 0.5 | N | course example 0.3 |
| `model.dense_units` | [64] | [32], [64], [128, 64] | N | gradual narrowing (CNN-3 p.27) |
| `model.block_filters` | [16, 32, 64, 128] | [8…64] to [32…256] | **Y** | never decreasing (CNN-2 p.13) |
| `model.convs_per_block` | 2 | 1 – 3 | **Y** | |
| `model.kernel_size` | 3 | 3, 5 | **Y** | |
| `model.use_batchnorm` | true | true / false | **Y** | |
| `model.global_pool` | avg | avg, flatten | **Y** | flatten = comparison only (~1.9 M parameters) |
| `data.input_height` / `input_width` | 224 / 224 | 224 – 512, keep the aspect ratio | **Y** | Role 1 + team decision; larger = slower, may keep faint smoke |
| `data.resize_mode` | pad | pad, crop, stretch | **Y** | Role 1 decision |
| `data.augment` | false | true / false | N | Role 1 decision; flips only |
| `data.cache` | none | none, memory, disk | N | speed only |
| `seed` | 42 | 3 seeds (e.g. 42, 7, 2026) for the final comparison | N | report the mean and spread |

## 3. What each run records

`experiments/runs/<run_id>/`: `config.yaml` (resolved settings), `data_source.json` (dataset version + fingerprint), `summary.txt`, `params.json`, `versions.json`, `history.csv`, `metrics.json`, `run_info.json`, learning curves.

`experiments/experiment_log.csv` columns (team guide Step 21):
`run_id, timestamp, run_name, config_hash, dataset_version, manifest_sha256, input_size, block_filters, dense_units, dropout_rate, use_batchnorm, learning_rate, batch_size, epochs_max, epochs_run, best_epoch, monitor, best_val_loss, best_val_pr_auc, best_val_roc_auc, best_val_recall, best_val_precision, training_time_s, train_images, val_images, checkpoint_path, extractor_path, notes`

## 4. Selecting the best model (team guide Step 22)

- Compare runs on **validation** metrics only (`metrics.json`, the log).
- Never use the test split for tuning; the code refuses it.
- Compare runs that used the **same dataset fingerprint**; a different fingerprint means different data.
- Before claiming a difference, repeat the best settings with 2–3 seeds; small differences can be noise.
- Agree a comparable tuning budget for Model A (Role 3) and Model B (Role 5), so neither model wins by getting more tuning.

## 5. Warnings

- Do not edit `src/` to tune; if a needed setting is missing, ask Role 2 to add it to the config.
- If BatchNorm is on and the batch is below 8, the config prints a warning (course CNN-2 p.25).
- Changing the input size changes the extractor (Role 5) and the speed (re-run the benchmark).
