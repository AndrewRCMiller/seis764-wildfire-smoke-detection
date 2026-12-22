# Code walkthrough — read this to explain and defend the code

Plain language first, then the scikit-learn idea you already know, then what to check. Read the files in this order.

## 0. `docs/role2/minimal_cnn_example.py` — the whole idea in ~50 lines
- **What:** builds the same CNN and trains it on fake images (a gray blob = smoke).
- **Learn here:** the four steps of every Keras project: build → compile → fit → predict.
- **Check:** run it in Colab; compare `model.summary()` with your own hand count.

## 1. `configs/cnn_baseline.yaml` + `src/training/config.py` — every setting in one place
- **What:** reads the settings, applies `--override` changes, refuses dangerous combinations.
- **scikit-learn:** the parameter dictionary you pass to `GridSearchCV`.
- **Key ideas:** pixels must be scaled exactly once; the test split can never be the training or validation split; checkpoints are never chosen by accuracy (course NN-3 p.20); a BatchNorm warning appears if the batch is below 8 (CNN-2 p.25).
- **Check:** `python run_role2.py summary --override training.batch_size=4` shows the BatchNorm warning.

## 2. `src/training/data_access.py` — finding and checking the clean data (requirement U1)
- **What:** answers *where is the data, is it usable, what is in it, which version was used*, before anything slow runs.
- **scikit-learn:** the `df.info()`, `value_counts()` and "does each group sit in one split?" checks you would do before `fit()`.
- **Key ideas:**
  - Location order: `--clean-data` > environment variable > config > typed answer. A wrong `--clean-data` is never replaced silently.
  - Non-interactive sessions (scripts, pytest) never wait for typing.
  - **Leakage check:** an `event_group_id` in two splits stops the run. Neighbouring frames are near-duplicates, so a fire split across train and test inflates scores.
  - Labels are never changed here, only reported.
  - The SHA-256 fingerprint ties every model to its exact manifest.
- **Check:** run `python -m src.training.data_access --clean-data <folder>` and read the summary table.

## 3. `src/training/data.py` — turning files into batches
- **What:** reads JPEGs, resizes (keeping the aspect ratio with padding), scales pixels to 0–1, and batches.
- **scikit-learn:** the preprocessing steps of a `Pipeline`, applied to images.
- **Key ideas:**
  - **Training stream shuffled, evaluation streams not** (CNN-2 p.16). The manifest is sorted by fire and time; unshuffled training would feed one fire at a time. Keras ignores `fit(shuffle=True)` for tf.data, so shuffling is built in here.
  - Resizing happens in the pipeline, not in the model (CNN-3 p.27).
  - The last partial training batch is dropped so BatchNorm never sees a tiny batch.
- **Check:** `tests/test_data_pipeline.py` proves the shuffle and the alignment.

## 4. `src/models/cnn.py` — the model
- **What:** `build_feature_extractor` (image → 128 numbers) and `build_cnn` (extractor + dense head → P(smoke)).
- **scikit-learn:** the extractor is like a fitted transformer (PCA) feeding a classifier (logistic regression), except both are learned together.
- **Key ideas:**
  - **Conv → BN → ReLU as separate layers** (CNN-2 p.21; CNN-4 p.7).
  - Filters grow 16 → 128 as maps shrink (CNN-2 p.13).
  - Global average pooling turns each of the 128 feature maps into one number: that is the Z-code (CNN-2 p.34; CNN-4 p.11).
  - **Sigmoid + binary cross-entropy** = logistic regression's output and log-loss (NN-3 pp.21, 26–28); `from_logits=False` because the sigmoid is already applied.
  - `expected_param_count` reproduces the parameter formula (CNN-2 p.43) without Keras.
- **Check:** compute block 2's first conv by hand: (3·3·16 + 1)·32 = 4,640.

## 5. `src/training/train.py` — training and record keeping
- **What:** `train(cfg, source)` builds, trains, saves the best and last models and the extractor, and records everything.
- **scikit-learn:** `fit()` plus scoring on a validation set after every epoch.
- **Key ideas:**
  - `best.keras` = best validation epoch (ModelCheckpoint); `last.keras` = final epoch.
  - Early stopping restores the best weights. It only says validation stopped improving, not that the model cannot improve (NN-6 p.7).
  - The extractor is saved from the **best** model.
  - The experiment log has the Step 21 fields.
- **Check:** after a quick run, open `experiments/runs/<run>/metrics.json` and the learning-curve PNGs.

## 6. `src/models/extractor.py` — the hand-off to Role 5
- **What:** save, load or freeze the extractor; compute Z-codes; a five-frame shape check.
- **Key ideas:** the three weights options (CNN-3 pp.16–21); `trainable=False` freezes it (CNN-3 p.23); frozen BatchNorm runs in inference mode; two models sharing one object share weights.
- **Check:** `tests/test_extractor_contract.py`.

## 7. `src/evaluation/` — understanding the model
- `predict.py`: one row per frame in the Step 23 format, verified against manifest order; the test split needs `--allow-test` and is logged.
- `validate.py`: validation only. PR and ROC curves, a confusion matrix, a threshold table, recall by minutes since visible smoke. The final threshold belongs to the team (Role 6).
- `benchmark.py`: batch size 1, warm-up, `time.perf_counter()` (NN-6 p.22); always report the hardware.
- `feature_maps.py`: what the filters respond to (CNN-4 pp.7–10).
- `zcode_tsne.py`: Z-codes in 2-D, colored by label, camera and hour (NN-4 p.13).
- `shortcut_check.py`: can brightness alone predict the label? A logistic regression you could have written in SEIS 763.

## 8. `run_role2.py` — the launcher
- **What:** asks for the clean data, checks it, then offers a menu; every item also works as a command with no questions.
- **Check:** start it, give a wrong folder on purpose, and read the message.

---

## Be ready to explain (practice answering out loud)

1. Why global average pooling instead of Flatten? (parameters: 303,761 vs. 1,901,201; CNN-2 p.34)
2. Why are Conv, BN and ReLU separate layers? (CNN-4 p.7: pre-ReLU feature maps; CNN-2 p.21: BN before ReLU)
3. Why is the Z-code taken after pooling? (CNN-4 p.11: robust, low-dimensional input for an RNN)
4. Why shuffle training but never evaluation? (sorted manifest; alignment of predictions with rows)
5. Why `from_logits=False`? (the sigmoid is already in the model)
6. Why does a fire event split across train and test inflate results? (near-duplicate neighbouring frames = leakage)
7. Why is the test split blocked, and who uses it? (used once, by the team, Role 6)
8. Why record the manifest fingerprint? (trace every model to its exact data)
9. Why is the initial loss about 0.69? (−ln 0.5: a random model is 50/50 unsure)
10. What does "non-trainable 960" mean? (BatchNorm moving mean and variance: 2 × 480 channels)
11. Which weights option would you recommend to Role 5, and what must the report disclose?
12. What could make this model look better than it is? (leakage, lighting shortcut, burned-in text, test-set reuse)

## Parts you should be able to rewrite yourself

- `minimal_cnn_example.py` (all of it)
- `build_feature_extractor` and `build_cnn` in `cnn.py`
- `expected_param_count` (the arithmetic)
- `class_weights_from` in `train.py` (same as scikit-learn's "balanced")
- `threshold_table` in `validate.py` and `run_shortcut_check` (scikit-learn you know)
