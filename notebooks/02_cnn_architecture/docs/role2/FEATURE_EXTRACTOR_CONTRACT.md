# Feature-extractor contract — Role 2 → Role 5

Agreement between Role 2 (CNN) and Role 5 (CNN-LSTM) on the shared feature extractor (team guide Steps 17–18). **Status: draft until both roles sign below.**

## 1. What Role 5 receives

| Item | Value |
|---|---|
| File | `<model_dir>/<run_id>/smoke_feature_extractor.keras` (and a copy in `role5_export/`) |
| Model name | `smoke_feature_extractor` |
| Input | one frame, `(batch, 224, 224, 3)`, float32, pixels in [0, 1], RGB |
| Preprocessing | identical to Role 2's: decode JPEG → optional crop → resize with `pad` (keep aspect ratio) → scale to [0, 1]. Use `src.training.data.preprocess_path` or Role 1's pipeline with the same settings |
| Output | `z_code`: `(batch, 128)` float32, global average pooling of the last block |
| Why this output | Course CNN-4 p.11: pooled Z-codes are lower-dimensional and robust, the recommended input for another network such as an RNN |
| Layer names | `b{i}_conv{j}`, `b{i}_bn{j}`, `b{i}_relu{j}`, `b{i}_pool`, `z_code` (i = 1..4, j = 1..2) |
| Parameters | 295,440 total: 294,480 trainable + 960 non-trainable (BatchNorm moving statistics) |
| Z-code files | `role5_export/zcodes_train.npz`, `zcodes_validation.npz` |

### Z-code file format (`numpy.load(path, allow_pickle=True)`)

| Key | Shape | Meaning |
|---|---|---|
| `zcodes` | (n, 128) float32 | one Z-code per frame |
| `image_path` | (n,) | the manifest's image path (the join key) |
| `event_group_id`, `sequence_id`, `camera_id` | (n,) | grouping columns |
| `capture_epoch_s`, `offset_s`, `smoke_label`, `split` | (n,) | time, label and split |

Rows are in **manifest order** (sorted by sequence, then capture time), so five consecutive rows of one `sequence_id` are five consecutive frames. Role 4 still owns the sequence rules (gaps, minimum frames).

## 2. The three weights options

Decide **before** Role 5 trains (team guide Step 17) and record the choice in the team decision log. The course describes three ways to reuse a trained CNN (CNN-3 pp.16–21); the options map onto them:

| Option | What Role 5 does | Course approach | Course's stated trade-offs |
|---|---|---|---|
| **1. Same design, trained separately** | Build a fresh copy with `build_feature_extractor(cfg)` and train the whole CNN-LSTM from scratch | none (not transfer learning) | Most equal training for both models; longest training |
| **2. Frozen trained extractor** | Load the trained extractor with `trainable=False`; train only the LSTM (the stored Z-codes can be used directly) | 2: activations Z → another NN | Two separate training steps; shorter training for the second network; "good results if Z-code is good" |
| **3. Fine-tune the trained extractor** | Load it with `trainable=True` and train it together with the LSTM | 3: replacement + fine-tuning | One integrated training; "can be combined with other NNs, i.e. RNN"; may need longer training; "may have better results" |

Report implications: with options 2 and 3, Model B starts from Model A's training, which the comparison must disclose. With option 1, both start from random weights.

### Code for each option (illustrative; Role 5 owns the CNN-LSTM)

```python
import keras
from keras import layers
from src.training.config import load_config
from src.models.cnn import build_feature_extractor
from src.models.extractor import load_extractor

cfg = load_config()
SEQ = 5

# Option 1 — same design, new weights (call the function; never reuse Model A's object)
extractor = build_feature_extractor(cfg)

# Option 2 — frozen trained extractor (BatchNorm stays in inference mode)
extractor = load_extractor("<run>/smoke_feature_extractor.keras", trainable=False)

# Option 3 — fine-tune the trained extractor
extractor = load_extractor("<run>/smoke_feature_extractor.keras", trainable=True)

frames = keras.Input((SEQ, 224, 224, 3), name="frames")
z = layers.TimeDistributed(extractor)(frames)          # (batch, 5, 128)
# For option 3, keep BatchNorm statistics fixed while fine-tuning:
#   z = layers.TimeDistributed(extractor)(frames, training=False)
#   (or freeze only the BatchNormalization layers)
h = layers.LSTM(64)(z)                                  # Role 5's design choice
p = layers.Dense(1, activation="sigmoid")(h)
model = keras.Model(frames, p)
```

## 3. Rules both roles follow

1. **Never share one extractor object between two models by accident.** Calling the same object inside two models shares weights: training one changes the other. Build twice, or load from file.
2. **BatchNorm.** A frozen Keras BatchNormalization layer runs in inference mode (its moving mean and variance stay fixed). When fine-tuning (option 3), pass `training=False` to the extractor, or freeze its BatchNorm layers, so small batches do not overwrite the statistics.
3. **Batch size.** Five frames per example need about 5× the memory, so Role 5's batch size may fall below 8. The course advises against BatchNorm at batch sizes below 8 (CNN-2 p.25). If Role 5 must go that low with option 1, discuss `use_batchnorm: false` for **both** models (the extractor must stay identical).
4. **Identical preprocessing.** Same input size, resize mode, crop and pixel range as Model A.
5. **Same splits.** Both models use Role 1's event-level splits; the test split is used once, by the team.

## 4. Change control

| Item | Value |
|---|---|
| Extractor version | `extractor_v1` (default config, 224 × 224, filters 16/32/64/128, BN, GAP) |
| Freeze date (no design changes after this) | **TBD — Roles 2 + 5** |
| Settings that change the extractor | input size, resize mode, filters, convs per block, kernel size, BatchNorm, global pooling (see `TUNING_INTERFACE.md`) |
| Who may change them after the freeze | Nobody alone: Role 2 + Role 5 together, applied to **both** models, with a new version name |
| Contract test (run after any change) | `python -m pytest tests/test_extractor_contract.py` |

## 5. Sign-off

| Role | Name | Date | Weights option chosen | Notes |
|---|---|---|---|---|
| Role 2 | | | | |
| Role 5 | | | | |
