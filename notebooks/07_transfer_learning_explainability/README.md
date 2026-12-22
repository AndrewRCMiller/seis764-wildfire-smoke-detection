# Role 7 — Transfer Learning and Model Explainability

**Andrew R. Miller | SEIS 764 — Artificial Intelligence | Fall 2026**
University of St. Thomas — Wildfire Smoke Detection Project

## Overview

Role 7 extends the team's custom CNN and CNN-LSTM research by investigating pretrained image classifiers and model sensitivity to spatial and temporal perturbations. Both components reuse the shared HPWREN FIgLib dataset infrastructure and binary labels (0 = no smoke, 1 = smoke).

## Research notebooks

| Notebook | Purpose | Status |
|---|---|---|
| [07a_transfer_learning.ipynb](07a_transfer_learning.ipynb) | Architecture screening, controlled training experiments, held-out evaluation and early smoke analysis | Complete, December 7, 2026 |
| [07b_occlusion_sensitivity.ipynb](07b_occlusion_sensitivity.ipynb) | Spatial and temporal occlusion, cross-model comparison and computational analysis | Complete, December 13, 2026 |

## 1. Transfer learning

Three ImageNet-pretrained architectures were evaluated: MobileNetV2, ResNet50 and EfficientNetB0. The study included 13 architecture screening checkpoints and seven controlled experiments. It investigated frozen feature extraction, fine-tuning, extended training, class imbalance, class weighting, augmentation and threshold optimization. The original 384 × 288 RGB images and established validation and test splits were retained.

The selected model was EfficientNetB0 (FT_E30), fine-tuned for 30 epochs on balanced 50/50 training data without class weighting or augmentation. Model and threshold selection used validation data before a single recorded held-out test inference pass. The primary threshold was 0.50; the secondary exploratory threshold was 0.7754326462745667.

### Held-out test results (primary threshold)

| Metric | Result |
|---|---:|
| Accuracy | 56.23% |
| Precision | 56.38% |
| Recall | 55.69% |
| F1 score | 56.04% |
| ROC AUC | 0.6160 |
| PR AUC | 0.6431 |
| False-positive rate | 43.23% |
| Early smoke recall | 42.86% |

The selected model showed limited above-chance discrimination, poor probability calibration and substantial early smoke detection limitations. The exploratory validation false-positive constraint did not generalize to the test set. The results do not support standalone operational deployment.

The transfer learning notebook documents 15 research findings, 17 limitations, 15 future recommendations and 19 final verification checks.

## 2. Occlusion sensitivity

Spatial occlusion measures changes in predicted smoke probability when image patches are masked. For CNN-LSTM spatial analysis, the final frame is perturbed while preceding frames remain unchanged. Temporal occlusion masks one frame at a time in five-frame sequences. These experiments use trained checkpoints rather than retraining models.

| Experiment | Candidates | Perturbation predictions |
|---|---:|---:|
| EfficientNetB0 spatial | 34 | 13,294 |
| Custom CNN spatial | 34 | 13,294 |
| CNN-LSTM spatial | 32 | 12,512 |
| CNN-LSTM temporal | 32 | 160 |
| Total | — | 39,260 |

The matched spatial comparison uses 32 candidates per architecture and 391 patches per candidate (37,536 predictions). Temporal analysis uses 32 candidates drawn from 14 source recordings.

### Matched spatial findings

| Architecture | Mean absolute probability change (percentage points) | Classification changes | Stable candidates |
|---|---:|---:|---:|
| EfficientNetB0 | 2.559 | 251 | 22/32 |
| Custom CNN | 0.0427 | 7 | 31/32 |
| CNN-LSTM | 0.0114 | 0 | 32/32 |

EfficientNetB0 exhibited the greatest spatial sensitivity. Lower sensitivity is not necessarily greater robustness: the CNN and CNN-LSTM exhibited compressed baseline probability ranges, and CNN-LSTM classified all matched candidates as smoke, including ten false positives.

### Temporal findings

The final frame had approximately 31.19 times the mean absolute sensitivity of the first frame. Final-frame sensitivity exceeded first-frame sensitivity for all 32 candidates; the final frame was among the strongest for 27 candidates. Masking increased smoke probability in 133 of 160 perturbations, with no classification changes. These observations indicate frame-position dependence within the selected sample, not validated physical smoke dynamics. Spatial and whole-frame perturbations remove different amounts of information and are not directly equivalent.

### Computational findings

| Architecture | Parameters |
|---|---:|
| EfficientNetB0 | 4,213,668 |
| Custom CNN | 571,329 |
| CNN-LSTM | 735,681 |

Recorded inference timings were available for two of four experiments. Differences in runtime conditions, input workloads and timing coverage prevent a controlled speed ranking or deployment latency conclusion.

## 3. Interpretation and limitations

The occlusion study is exploratory and does not replace full held-out model evaluation. Its selected candidates are not a representative test sample; temporal windows may overlap and candidate independence is not established. Timestamp-derived labels, limited events, image resolution, masking artifacts, compressed probabilities and incomplete timing measurements constrain interpretation. Occlusion does not establish causal feature importance, validated smoke localization, universal model superiority or operational readiness.

Future work should prioritize independent smoke annotations, broader event and camera coverage, early detection and false-alarm evaluation, probability calibration, repeated training runs, controlled computational benchmarks and complementary explainability methods.

## 4. Shared research artifacts

Complete experimental outputs, model checkpoints and datasets remain in the shared Google Drive rather than being duplicated in GitHub. Access is coordinated through the project Microsoft Teams channel. With the project shortcut in My Drive, the Colab project root is `/content/drive/MyDrive/SEIS764_Wildfire_Smoke_Project/`.

```text
results/
├── transfer_learning/
│   └── controlled_experiments/
│       └── efficientnetb0_controlled_experiments_20261207_221332_211509/
│           └── final_transfer_learning_conclusions/
└── occlusion_sensitivity/
    └── research_conclusions/
        └── 20261211_191126_458688/
            ├── final_research_exports/
            └── findings_and_conclusions/
                ├── 01_research_evidence/
                ├── 02_research_findings/
                ├── 03_research_limitations/
                ├── 04_future_research/
                ├── 05_research_conclusions/
                ├── 06_verification/
                └── 07_final_research_verification/
```

The final occlusion package contains 318 files (80.52 MB): 202 CSV, 29 JSON, five Markdown and 82 PNG files. Section 16 passed 283/283 verification checks. The final inventory registered 299 pre-verification artifacts, including 284 historical checksum matches and 15 newly recorded checksums. The final directory audit confirmed all 318 expected files. The package documents 20 domain-specific conclusions, nine scientific contributions, 35 consolidated limitations and 25 future recommendations.

Start with `07_final_research_verification/README.md` for the package inventory and `05_research_conclusions/overall_research_conclusion.md` for the scientific narrative.

## 5. Execution and reproducibility

Both notebooks preserve executed research records with historical outputs. They are not unattended production pipelines. **Do not use Run All against the completed research environment.** Historical training and recovery cells may require authorization or modify experiment state. Review saved outputs first; use the documented recovery procedures only when necessary. Access to the shared dataset, trained checkpoints and original results is required for recovery. A complete fresh-runtime execution has not been established here.

Use the project environment instructions in the [main README](../../README.md). Google Colab GPU resources are recommended for intentional model execution; reviewing saved outputs does not require a GPU. Preserve the frozen test predictions and original checkpoints.

## 6. Completion and integration

Both Role 7 research notebooks are complete. The original
development branch, `role7-transfer-learning-explainability`,
and its commit history have been preserved.

The branch was successfully integrated into `main` on
December 22, 2026, through merge commit `d4a4b6e`.

The complete external research artifacts remain in the
shared Google Drive.

### Distinct evaluation populations

The project contains three distinct research evaluation
components:

1. Role 7a independent held-out single-image evaluation.
2. Role 6 team-wide matched held-out model evaluation using
   1,080 observations.
3. Role 7b exploratory spatial and temporal occlusion
   sensitivity experiments.

The EfficientNetB0 ROC-AUC was 0.6160 in the Role 7a
held-out evaluation and approximately 0.618 in the final
Role 6 matched evaluation.

These results originate from different evaluation
populations and should not be treated as interchangeable.

The 32-candidate matched spatial occlusion analysis is
exploratory and does not replace either held-out evaluation.

### Final repository verification

Both Role 7 notebooks passed final structural validation.

One incompatible cell ID in the transfer learning notebook
was removed to preserve compatibility with its original
notebook format. Parsed notebook content was verified
against the original committed version.

No research code, experimental outputs, or scientific
conclusions were substantively modified during integration.

Across the integrated project:

- All 12 tracked notebooks passed structural validation.
- All 85 selected automated tests passed.
- Two slow tests were deselected.
- No historical research experiments were repeated.

These repository checks are separate from the research
artifact verification described in Section 4.

See the [final repository verification](../../docs/FINAL_VERIFICATION.md)
and [main project README](../../README.md) for additional
project-wide information.

**Research status: Complete.**

The evaluated models are not validated for standalone
operational wildfire detection.
