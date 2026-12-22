# Report and slide inputs — Role 2 (team guide Steps 30, 32)

**Facts and outlines only. No finished prose: write the report section and slide yourself.**
Labels: [computed] = calculated by the code; [config] = current setting, not tuned; [course] = course rule; [team] = team guide; [not yet run] = fill in from real runs.

## 1. Facts you can use

### Model
- Model A = CNN from scratch, one frame → P(smoke) [team]
- Input 224 × 224 × 3, pixels 0–1, aspect ratio kept with padding [config]
- 4 blocks × (2 × Conv 3×3 → BN → ReLU) → MaxPool 2×2; filters 16, 32, 64, 128 [config; course CNN-2 pp.6, 13, 21]
- Global average pooling → Z-code of 128 numbers [course CNN-2 p.34; CNN-4 p.11]
- Head: Dense 64 (ReLU) → Dense 1 (sigmoid); dropout 0.0 to start [config]
- Loss: binary cross-entropy; Adam, lr 0.001, batch 32, ≤ 30 epochs, early stopping (patience 5) [team; config]
- Checkpoint chosen by validation loss, not accuracy [course NN-3 p.20]

### Size [computed]
- Total parameters 303,761 (trainable 302,801; non-trainable 960 = BatchNorm moving statistics)
- Feature extractor 295,440; head 8,321
- Same model with Flatten instead of GAP: 1,901,201 (≈ 6× more)
- Without BatchNorm: 301,841
- ≈ 658 million multiply-adds per 224 × 224 image (my arithmetic, not measured)
- Keras's own count: [not yet run]

### Shapes [computed]
224×224×3 → 112×112×16 → 56×56×32 → 28×28×64 → 14×14×128 → 128 → 64 → 1

### Data used [not yet run, fill from `data_source.json`]
- Dataset version tag: ____
- Manifest fingerprint (first 16 characters): ____
- Train / validation images, events, smoke %: ____ (from the data summary)

### Results [not yet run, fill from `experiments/experiment_log.csv` and `results/metrics/`]
- Epochs run / best epoch: ____
- Best validation loss, PR-AUC, ROC-AUC, recall, precision: ____
- Training time and hardware: ____
- Inference time per image (batch 1, mean and p95) and model file size: ____
- Recall by minutes since visible smoke (validation): ____
- Brightness-only baseline ROC-AUC (shortcut check): ____

### Course rules applied (one line each, for a methods table)
- Conv → BN → ReLU, separate layers (CNN-2 p.21; CNN-4 p.7)
- Filters increase with depth (CNN-2 p.13)
- Two convolutions before each pool (CNN-2 p.6)
- GAP instead of Flatten (CNN-2 p.34)
- Pooled Z-code as input to another network (CNN-4 p.11)
- Shuffle training data (CNN-2 p.16)
- Sigmoid + BCE for two classes (NN-3 pp.21, 26–28)
- No accuracy-based checkpoint selection (NN-3 p.20)
- Measure run time (NN-6 p.22)
- Transfer-learning options for Role 5 (CNN-3 pp.16–21)

### Figures available
- `results/figures/architecture_mermaid.png` (diagram); `architecture_full.png` when Graphviz is installed
- Learning curves: `experiments/runs/<run>/` [not yet run]
- PR and ROC curves, confusion matrix, recall by minutes: `results/figures/` [not yet run]
- Feature maps, Z-code t-SNE [not yet run]

## 2. Outline: report section 5 (Role 2 part)

1. Purpose of Model A in the design (baseline for the temporal comparison)
2. Why a CNN from scratch, and why small (data size, team specification, speed)
3. Architecture: blocks, shapes, Z-code, head (insert diagram)
4. Design choices → course rules (table)
5. Parameter count and the GAP vs. Flatten comparison
6. Training setup: loss, optimizer, defaults, early stopping, checkpoint metric
7. Shared feature extractor: what Role 5 receives; weights option chosen and why; what this means for the comparison
8. Data handling: clean-data check, event-level splits, leakage check, dataset version
9. Baseline results on validation [not yet run]
10. Limitations: resolution vs. faint smoke; possible time-of-day shortcut; possible burned-in text; daytime-only; Southern California cameras; not deployment-ready, human review intended
11. AI-assistance disclosure (point to `AI_ASSISTANCE_DISCLOSURE.md`)

## 3. Outline: slide 6 (one slide)

- Title idea: "Model A: a small CNN built from scratch"
- Left: architecture diagram (simplified: 4 blocks → Z-code → dense → P(smoke))
- Right, 3–4 bullets:
  - ~0.3 M parameters; GAP keeps it ~6× smaller than Flatten
  - 128-number Z-code shared with Model B
  - Trained with BCE, Adam, early stopping on validation loss
  - One headline validation number [not yet run]
- Footnote: course rules applied; AI-assisted code, verified by tests

## 4. Questions the audience may ask (prepare short answers)

- Why not use a pretrained network like SmokeyNet does?
- Is 224 × 224 enough for distant smoke?
- How do you know the model is not just learning the time of day?
- Is the comparison with the CNN-LSTM fair?
- Can your results be compared with SmokeyNet's? (Only if data, splits and metrics match; they do not by default.)
