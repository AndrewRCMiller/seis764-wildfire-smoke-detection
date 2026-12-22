# Role 3 — Architecture and pipeline changes (vs. the Role 2 baseline)

the original network is preserved: Role 3 code lives on the `role3-cnn-training` branch and
`build_smoke_cnn()` with **no overrides reproduces the Role 2 model exactly** (verified by unit test: 554,945
parameters, final feature map 9 × 12, 256-number feature vector, identical layer names). Nothing
below changes the default; each item is an option the experiments switch on, with the reason.

Status: options below are implemented. **Whether each one helps is not yet known** — results go in the
table at the end after the experiments are run.

## A. Model options (`src/models/smoke_cnn.py`)

| # | Change | Default (= Role 2 baseline) | Why | Side effects to tell other roles |
|---|---|---|---|---|
| A1 | `pool_blocks`: choose which blocks end with a MaxPool | (1,2,3,4,5) | Five pools shrink 288 × 384 to 9 × 12; a faint plume may cover only a cell or two. 4 pools → 18 × 24, 3 pools → 36 × 48 | No extra parameters. 3 pools costs ~25% more compute and lowers the receptive field of the last conv from 94 px to 54 px (less context). Dropping only the last pool costs nothing extra |
| A2 | `global_pool`: `avg` / `max` / `avgmax` | avg | Averaging dilutes a small, localised signal; max keeps the strongest response; both together give the head each | `avgmax` doubles the feature vector to **512** (head gets 16,384 more weights). Role 5 must size the LSTM input from `feature_vector_length` in the handoff JSON |
| A3 | `convs_per_block`: 1 or 2 | 1 | Two 3 × 3 convs per block give a larger receptive field and more capacity (course rule C3 in the Role 2 docs) | 1.49 M parameters and ~3.4× the compute; second layers are named `blockN_conv2`, `blockN_bn2`, `blockN_relu2` |
| A4 | `dropout_rate`, `dense_units`, `use_batchnorm`, `l2` | 0.3, 64, True, 0 | Standard regularisation / head knobs requested in the task | none |

Unchanged on purpose: input `(288, 384, 3)` with raw 0–255 pixels and an internal `Rescaling(1/255)` (so
Roles 5 and 6 never rescale), Conv → BN → ReLU ordering, one sigmoid output + binary cross-entropy,
the `feature_vector` layer name used to cut the extractor.

## B. Data pipeline (`src/training/batching.py`) — changed from the baseline notebook

| # | Change | Why |
|---|---|---|
| B1 | **Fresh global random permutation every epoch** (`epoch_order="global"`) instead of `shuffle(1000)` over a file list sorted by fire event | Measured on the real training list: with the baseline shuffle, batch *k* is drawn from file position ≈ *k* (correlation 0.99); the first 20 batches contain only 23 of 86 sequences. A global permutation gives all 86 in every 20 batches. The old behaviour stays available as `epoch_order="legacy_buffer"` so phase P0/P1 can compare them with everything else fixed |
| B2 | Decode all images once into memory; reuse across experiments | The baseline per-epoch Drive reads took 403 s for epoch 1; dozens of experiments would otherwise spend most time on I/O. Costs ~2.6 GB RAM |
| B3 | Drop the last incomplete batch of a training epoch | Keeps BatchNorm statistics stable |
| B4 | Sample weights computed in the pipeline (`class_weight="balanced"`) | Identical in effect to Keras `class_weight`, but works with any Keras version / data adapter |
| B5 | Optional smoke-safe augmentation: horizontal flip, brightness ±15%, contrast ±20%, shift ≤16 px | Phase P6 asks whether augmentation helps on imbalanced data. No rotation/crop-and-zoom: they can remove or rescale a small plume |

## C. Training and evaluation (`src/training/experiment.py`)

| # | Change | Why |
|---|---|---|
| C1 | Optimiser options: Adam (baseline), AdamW, SGD+Nesterov momentum, RMSprop; LR schedules: none / reduce-on-plateau / cosine; optional gradient clipping | Requested optimiser and learning-rate experiments |
| C2 | Checkpoint/early-stopping monitor selectable (`val_loss`, `val_roc_auc`, `val_pr_auc`), `min_delta`, `start_from_epoch` | The baseline run picked epoch 3 of 7 by a validation loss hovering at 0.69, i.e. an essentially random epoch. Threshold-free AUC is a steadier signal |
| C3 | The model that is **evaluated and exported is reloaded from the saved best checkpoint** | What teammates receive is exactly what was measured (the baseline notebook did the same in its section 12) |
| C4 | Extra recorded metrics per run: ROC-AUC, PR-AUC, F1, balanced accuracy, spread of predicted probabilities, loss/accuracy of the saved model on training images in **eval mode** (`train_eval_*`) | `prob_std` ≈ 0 shows a collapsed model; `train_eval_accuracy` ≈ 0.5 confirms under-fitting vs. a BatchNorm train/eval artefact |
| C5 | Prior-matched validation metrics (`valmp_*`) for 80/20 and 90/10 runs | PR-AUC/F1 depend on how common smoke is; the shared validation split is 50/50 |
| C6 | Accuracy by distance from smoke onset (`val_by_offset.csv`) | Separates label-timing ambiguity (images just after onset) from a model that has not learned anything |

## D. Results of each change

_Fill from `results/cnn_role3/role3_results_table.csv` after running the notebook (one row per change; quote ROC-AUC, accuracy, and the seed-to-seed spread from P7)._

| Change | Run(s) compared | Val ROC-AUC before → after | Val accuracy before → after | Keep? |
|---|---|---|---|---|
| B1 global order | P0 `baseline_v1_2` → P1 `baseline_settings_global_order` | | | |
| A1 fewer pools | | | | |
| A2 pooling type | | | | |
| A3 2 convs/block | | | | |
| C2 monitor / patience | | | | |
