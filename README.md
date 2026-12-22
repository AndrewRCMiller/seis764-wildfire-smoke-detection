# Wildfire Smoke Detection Using Deep Learning

**SEIS 764 — Artificial Intelligence**
University of St. Thomas | School of Engineering
Fall 2026 | Team A

## 1. Project Overview

This research project investigates the application of deep learning to wildfire smoke detection using images and temporal image sequences collected from fixed-position environmental monitoring cameras.

Early wildfire detection presents a challenging computer vision problem because smoke can be faint, spatially dispersed, visually similar to clouds or haze, and affected by lighting, atmospheric conditions, camera position, and background characteristics.

The project evaluates three primary deep learning approaches:

- A custom convolutional neural network (CNN) developed and trained from scratch.
- A convolutional neural network combined with a long short-term memory network (CNN-LSTM) to incorporate temporal information.
- Transfer learning using ImageNet-pretrained convolutional neural networks.

Additional research investigates model explainability through spatial and temporal occlusion sensitivity analysis.

The project is an exploratory academic research effort rather than an operational wildfire detection system.

## 2. Research Objectives

The primary research objectives were to:

1. Develop a consistent dataset preparation and preprocessing pipeline for wildfire smoke imagery.
2. Establish training, validation, and test partitions that reduce the risk of data leakage.
3. Design and evaluate a custom CNN for binary smoke classification.
4. Investigate the effects of architecture, hyperparameters, class imbalance, and training strategies.
5. Evaluate whether temporal image sequences improve smoke classification.
6. Compare model discrimination, classification performance, early smoke detection, and false alarms.
7. Investigate whether pretrained image classifiers improve performance relative to custom architectures.
8. Examine model sensitivity to spatial image regions and individual temporal frames.
9. Identify research limitations and opportunities for future development.

## 3. Project Team and Contributions

| Role | Responsibility | Team Member |
|---|---|---|
| 1 | Dataset Preparation and Preprocessing | Andrew R. Miller |
| 2 | CNN Architecture and Development | Steve Adrian |
| 3 | CNN Training and Hyperparameter Optimization | Marwa Osman |
| 4 | Temporal Dataset and Sequence Preparation | Richard Walz |
| 5 | CNN-LSTM Architecture and Training | Stacy Smith |
| 6 | Model Evaluation and Comparison | Akshatha Byranahalli Krishnamurthy |
| 7 | Transfer Learning and Model Explainability | Andrew R. Miller |

Each role contributed an independently developed research component. Shared dataset conventions, model interfaces, evaluation requirements, and development branches supported collaboration and final integration.

## 4. Research Workflow

The project was organized around a shared dataset preparation pipeline and multiple model development paths.

```mermaid
flowchart TD
    A[HPWREN FIgLib Dataset] --> B[Role 1: Dataset Preparation]
    B --> C[Shared Metadata and Dataset Splits]
    C --> D[Role 2: Custom CNN Architecture]
    D --> E[Role 3: CNN Training and Optimization]
    C --> F[Role 4: Temporal Sequence Preparation]
    E --> G[Role 5: CNN-LSTM Development]
    F --> G
    C --> H[Role 7a: Transfer Learning]
    E --> I[Role 6: Matched Model Evaluation]
    G --> I
    H --> I
    E --> J[Role 7b: Occlusion Sensitivity]
    G --> J
    H --> J
    I --> K[Research Findings and Conclusions]
    J --> K
```

The matched model evaluation and exploratory occlusion experiments represent distinct research components and use different evaluation populations.

## 5. Repository Structure

```text
wildfire-smoke-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── 02_custom_cnn_architecture.ipynb
├── configs/
├── data/
│   └── metadata/
│       └── experiments/
├── docs/
│   ├── FINAL_VERIFICATION.md
│   └── role3/
├── notebooks/
│   ├── 01_dataset_preparation/
│   ├── 02_cnn_architecture/
│   ├── 03_cnn_training/
│   ├── 04_temporal_sequences/
│   ├── 05_cnn_lstm/
│   ├── 06_model_evaluation/
│   ├── 07_transfer_learning_explainability/
│   └── shared/
├── reports/
├── results/
│   └── evaluation/
│       ├── role6/
│       └── transfer_learning/
├── src/
│   ├── models/
│   ├── preprocessing/
│   └── training/
└── tests/
```

### Repository Components

| Directory | Purpose |
|---|---|
| `configs/` | Shared project configuration |
| `data/metadata/` | Dataset inventories, labels, splits, manifests, and temporal window metadata |
| `docs/` | Technical documentation and final verification |
| `notebooks/` | Role-specific research notebooks and supporting materials |
| `reports/` | Reserved project report directory |
| `results/` | Tracked evaluation predictions, metrics, and research summaries |
| `src/` | Reusable preprocessing, model, and training code |
| `tests/` | Root project automated tests |

Role 2 additionally contains its own source code, configuration files, documentation, requirements, and tests within `notebooks/02_cnn_architecture/`.

Historical notebook versions and development scaffolding are retained to preserve the original project contributions.

## 6. Research Notebooks

| Role | Notebook | Purpose |
|---|---|---|
| 1 | [01_figlib_review_download.ipynb](notebooks/01_dataset_preparation/01_figlib_review_download.ipynb) | Dataset review, selection, and acquisition |
| 1 | [dataset_preparation.ipynb](notebooks/01_dataset_preparation/dataset_preparation.ipynb) | Dataset preparation scaffold |
| 2 | [02_custom_cnn_architecture.ipynb](02_custom_cnn_architecture.ipynb) | Custom CNN development record |
| 2 | [02_custom_cnn_architecture01.ipynb](notebooks/02_cnn_architecture/02_custom_cnn_architecture01.ipynb) | Custom CNN architecture development |
| 2 | [cnn_architecture.ipynb](notebooks/02_cnn_architecture/cnn_architecture.ipynb) | Architecture scaffold |
| 3 | [cnn_training.ipynb](notebooks/03_cnn_training/cnn_training.ipynb) | CNN training and hyperparameter optimization |
| 4 | [temporal_sequences.ipynb](notebooks/04_temporal_sequences/temporal_sequences.ipynb) | Temporal sequence preparation |
| 5 | [cnn_lstm.ipynb](notebooks/05_cnn_lstm/cnn_lstm.ipynb) | CNN-LSTM development and training |
| 6 | [model_evaluation.ipynb](notebooks/06_model_evaluation/model_evaluation.ipynb) | Matched model evaluation and comparison |
| 7a | [07a_transfer_learning.ipynb](notebooks/07_transfer_learning_explainability/07a_transfer_learning.ipynb) | Pretrained architecture screening and controlled experiments |
| 7b | [07b_occlusion_sensitivity.ipynb](notebooks/07_transfer_learning_explainability/07b_occlusion_sensitivity.ipynb) | Spatial and temporal occlusion sensitivity research |
| Shared | [dataset_exploration.ipynb](notebooks/shared/dataset_exploration.ipynb) | Shared dataset exploration scaffold |

All 12 tracked notebooks passed final structural validation.

## 7. Dataset and Preprocessing

### 7.1 Dataset Source

The primary dataset is the Fire Ignition Images Library (FIgLib), maintained by the High Performance Wireless Research and Education Network (HPWREN) at the University of California San Diego.

Dataset website:

https://hpwren.ucsd.edu/HPWREN-FIgLib/

FIgLib contains time-series imagery collected from fixed-position cameras observing wildfire events before and after recorded fire onset.

The project uses binary classification labels:

| Label | Classification |
|---|---|
| 0 | No smoke |
| 1 | Smoke |

Labels were derived from recording timestamps relative to the recorded onset reference. These labels are provisional and were not independently verified through comprehensive visual smoke annotation.

### 7.2 Dataset Inventory and Selection

| Metric | Count |
|---|---:|
| Available recording sequences inventoried | 456 |
| Recording sequences containing images | 454 |
| Images inventoried | 34,677 |
| Eligible recording sequences | 422 |
| Selected recording sequences | 120 |
| Selected images | 9,562 |
| Date-based event groups | 95 |

Recording sequences were grouped using date-based event identifiers to reduce the risk of related observations appearing in different dataset partitions.

This grouping reduces certain forms of data leakage but does not establish complete independence between cameras, locations, or wildfire events.

### 7.3 Dataset Splits

| Split | Images | Sequences | Event Groups | Image Percentage |
|---|---:|---:|---:|---:|
| Training | 6,793 | 86 | 66 | 71.04% |
| Validation | 1,560 | 19 | 14 | 16.31% |
| Test | 1,209 | 15 | 15 | 12.64% |
| Total | 9,562 | 120 | 95 | 100% |

Source: [Dataset split summary](data/metadata/split_summary.csv).

These counts describe the original selected dataset. Subsequent eligibility filtering and temporal window construction produced smaller model-specific evaluation populations.

### 7.4 Class Imbalance Experiments

The eligible CNN training population contained 6,387 images.

| Training Dataset | No Smoke | Smoke | Total |
|---|---:|---:|---:|
| Original eligible training data | 3,222 | 3,165 | 6,387 |
| Balanced 50/50 | 3,165 | 3,165 | 6,330 |
| Imbalanced 80/20 | 3,165 | 791 | 3,956 |
| Imbalanced 90/10 | 3,165 | 351 | 3,516 |

The alternative training manifests were used to investigate the effects of class imbalance on model learning and classification performance.

Validation and test partitions were maintained separately from these training experiments.

### 7.5 Dataset Metadata

The repository contains CSV metadata documenting:

- Original dataset inventory.
- Selected recordings and images.
- Image timestamps and relative paths.
- Binary classification labels.
- Dataset split assignments.
- Model-specific dataset eligibility.
- Class imbalance experiment manifests.
- Temporal sequence windows.
- Evaluation observations.

Primary metadata files are located in `data/metadata/`.

Raw image files and large model checkpoints are maintained outside GitHub.

## 8. Temporal Sequence Preparation

Temporal sequences were constructed to support the CNN-LSTM model and investigate whether preceding image frames provide useful information for smoke classification.

Each temporal window contains five chronologically ordered image frames, typically separated by approximately one minute.

A gap greater than 120 seconds begins a new temporal segment. Windows remain within their assigned dataset split, and the final frame must satisfy the applicable eligibility requirements.

| Split | No Smoke | Smoke | Total Windows |
|---|---:|---:|---:|
| Training | 2,874 | 3,144 | 6,018 |
| Validation | 654 | 725 | 1,379 |
| Test | 509 | 571 | 1,080 |
| Total | 4,037 | 4,440 | 8,477 |

Source: [Temporal window summary](data/metadata/temporal_window_summary.csv).

Temporal windows can overlap. Consequently, individual windows should not automatically be treated as statistically independent observations.

## 9. Model Development

### 9.1 Custom CNN

The custom CNN was developed to classify individual wildfire camera images into smoke and no-smoke categories.

Architecture development included convolutional feature extraction, pooling, normalization, classification layers, and reusable feature representations.

The model provided a baseline for subsequent training optimization and temporal model development.

Additional documentation:

- [Role 2 README](notebooks/02_cnn_architecture/docs/role2/README.md)
- [CNN architecture](notebooks/02_cnn_architecture/docs/role2/ARCHITECTURE.md)
- [Feature extractor contract](notebooks/02_cnn_architecture/docs/role2/FEATURE_EXTRACTOR_CONTRACT.md)
- [Training interface](notebooks/02_cnn_architecture/docs/role2/TUNING_INTERFACE.md)

### 9.2 CNN Training and Optimization

Role 3 investigated factors affecting custom CNN learning and generalization, including:

- Training data ordering and shuffling.
- Pooling strategies and spatial resolution.
- Learning rate and optimization.
- Regularization and dropout.
- Early stopping.
- Class imbalance.
- Training diagnostics and probability distributions.

The research included 41 training and tuning runs. Despite extensive experimentation, validation discrimination remained limited, and the final matched test evaluation did not demonstrate reliable above-chance discrimination.

Additional documentation:

- [Role 3 README](docs/role3/README.md)
- [Architecture changes](docs/role3/ARCHITECTURE_CHANGES.md)

### 9.3 CNN-LSTM

The CNN-LSTM combines convolutional image feature extraction with recurrent processing of sequential observations.

The temporal model processes five-frame image sequences to investigate whether changes across preceding frames provide additional information about smoke presence.

The evaluated CNN-LSTM produced compressed probability outputs and classified every observation in the matched test population as smoke at the primary threshold.

Although this resulted in perfect smoke recall, it also produced a 100% false-positive rate and zero specificity.

### 9.4 Transfer Learning

Role 7 evaluated three ImageNet-pretrained architectures:

- MobileNetV2
- ResNet50
- EfficientNetB0

The research included 13 architecture screening checkpoints and seven controlled training experiments.

The selected transfer learning model was EfficientNetB0, fine-tuned for 30 epochs using balanced training data without class weighting or augmentation.

The transfer learning research is documented separately in Section 11.

## 10. Final Matched Model Evaluation

### 10.1 Evaluation Methodology

The final team model comparison used 1,080 matched held-out observations drawn from 15 recording sequences.

The evaluation population contained 509 no-smoke observations and 571 smoke observations.

All three models were compared at a classification threshold of 0.50.

The matched evaluation provides a common observation population for comparing the custom CNN, CNN-LSTM, and EfficientNetB0.

### 10.2 Classification Performance

| Metric | Baseline CNN | CNN-LSTM | EfficientNetB0 |
|---|---:|---:|---:|
| Accuracy | 48.80% | 52.87% | 56.48% |
| Precision | 52.05% | 52.87% | 59.44% |
| Recall | 39.93% | 100.00% | 55.69% |
| Specificity | 58.74% | 0.00% | 57.37% |
| F1 score | 0.452 | 0.692 | 0.575 |
| ROC-AUC | 0.469 | 0.519 | 0.618 |
| Average precision | 0.501 | 0.560 | 0.668 |
| False-positive rate | 41.26% | 100.00% | 42.63% |

Source: [Consolidated model performance](results/evaluation/role6/role6_consolidated_model_performance.csv).

### 10.3 Confusion Matrix Counts

| Model | True Negatives | False Positives | False Negatives | True Positives |
|---|---:|---:|---:|---:|
| Baseline CNN | 299 | 210 | 343 | 228 |
| CNN-LSTM | 0 | 509 | 0 | 571 |
| EfficientNetB0 | 292 | 217 | 253 | 318 |

Source: [Classification metrics](results/evaluation/role6/role6_classification_metrics.csv).

### 10.4 Early Smoke Detection

| Time After Recorded Onset | Baseline CNN Recall | CNN-LSTM Recall | EfficientNetB0 Recall |
|---|---:|---:|---:|
| 5 minutes | 37.14% | 100.00% | 42.86% |
| 10 minutes | 39.29% | 100.00% | 41.07% |
| 15 minutes | 39.46% | 100.00% | 43.78% |
| 30 minutes | 39.81% | 100.00% | 53.40% |

Source: [Early smoke metrics](results/evaluation/role6/role6_early_smoke_metrics.csv).

These results are measured relative to the dataset's recorded onset reference rather than independently verified visual smoke onset.

The CNN-LSTM's perfect recall must be interpreted alongside its classification of every observation as smoke.

### 10.5 False Alarms

| Metric | Baseline CNN | CNN-LSTM | EfficientNetB0 |
|---|---:|---:|---:|
| Pre-onset observations | 509 | 509 | 509 |
| False-positive observations | 210 | 509 | 217 |
| Overall false-alarm rate | 41.26% | 100.00% | 42.63% |
| Recordings containing false alarms | 7/15 | 15/15 | 8/15 |

Source: [False alarm summary](results/evaluation/role6/role6_false_alarm_summary.csv).

### 10.6 Interpretation

EfficientNetB0 demonstrated the strongest overall discrimination among the evaluated models, achieving a matched ROC-AUC of approximately 0.618.

The custom CNN demonstrated limited discrimination, while the CNN-LSTM's high recall and F1 score were accompanied by a complete inability to correctly classify no-smoke observations at the primary threshold.

None of the evaluated models demonstrated sufficient reliability for standalone operational wildfire detection.

## 11. Transfer Learning Research

The transfer learning research investigated pretrained architectures, frozen feature extraction, fine-tuning, extended training, class imbalance, class weighting, augmentation, and classification threshold selection.

EfficientNetB0 was selected using validation performance before held-out test evaluation.

### Independent Held-Out Evaluation

| Metric | EfficientNetB0 |
|---|---:|
| Accuracy | 56.23% |
| Precision | 56.38% |
| Recall | 55.69% |
| F1 score | 56.04% |
| ROC-AUC | 0.6160 |
| PR-AUC | 0.6431 |
| False-positive rate | 43.23% |
| Early smoke recall | 42.86% |

These results originate from the Role 7a single-image held-out evaluation and are distinct from the 1,080-observation matched team evaluation.

The selected model demonstrated limited above-chance discrimination, substantial false alarms, and limited early smoke detection performance.

Detailed experimental procedures, results, limitations, and artifact locations are available in the [Role 7 research README](notebooks/07_transfer_learning_explainability/README.md).

## 12. Model Explainability and Occlusion Sensitivity

### 12.1 Research Design

Occlusion sensitivity analysis was used to investigate changes in predicted smoke probability when portions of the model input were masked.

Spatial occlusion masks individual image patches. For CNN-LSTM spatial experiments, patches were masked in the final frame while preceding frames remained unchanged.

Temporal occlusion masks one complete frame at a time within a five-frame sequence.

The experiments used existing trained checkpoints rather than retraining the models.

### 12.2 Experimental Scope

| Experiment | Candidates | Perturbation Predictions |
|---|---:|---:|
| EfficientNetB0 spatial | 34 | 13,294 |
| Custom CNN spatial | 34 | 13,294 |
| CNN-LSTM spatial | 32 | 12,512 |
| CNN-LSTM temporal | 32 | 160 |
| Total | — | 39,260 |

The matched spatial comparison used 32 candidates per architecture and 391 patch perturbations per candidate.

The temporal experiment used 32 candidates originating from 14 source recordings.

### 12.3 Spatial Sensitivity Results

| Architecture | Mean Absolute Probability Change (Percentage Points) | Classification Changes | Stable Candidates |
|---|---:|---:|---:|
| EfficientNetB0 | 2.559 | 251 | 22/32 |
| Custom CNN | 0.0427 | 7 | 31/32 |
| CNN-LSTM | 0.0114 | 0 | 32/32 |

EfficientNetB0 exhibited substantially greater spatial sensitivity than the custom CNN and CNN-LSTM.

Lower sensitivity does not necessarily indicate greater robustness. The custom CNN and CNN-LSTM exhibited compressed baseline probability distributions, limiting the magnitude of their responses to input perturbations.

### 12.4 Temporal Sensitivity Results

The temporal occlusion experiment identified substantial differences in sensitivity across frame positions.

| Frame Position | Mean Absolute Probability Change (Percentage Points) |
|---|---:|
| Frame 1 — Earliest | 0.0689 |
| Frame 2 | 0.1316 |
| Frame 3 | 0.2501 |
| Frame 4 | 0.4186 |
| Frame 5 — Most Recent | 2.1484 |

The final frame exhibited approximately 31.19 times the mean sensitivity of the first frame.

Final-frame sensitivity exceeded first-frame sensitivity for all 32 candidates. However, none of the temporal perturbations changed the predicted classification.

These observations suggest frame-position dependence within the selected sample but do not establish validated physical smoke dynamics or causal feature importance.

### 12.5 Computational Analysis

| Architecture | Model Parameters |
|---|---:|
| Custom CNN | 571,329 |
| CNN-LSTM | 735,681 |
| EfficientNetB0 | 4,213,668 |

Computational measurements were limited by differences in runtime conditions, input workloads, and incomplete timing coverage.

The available measurements do not support a controlled inference-speed ranking or conclusions regarding deployment latency.

### 12.6 Research Boundaries

The occlusion sensitivity research is exploratory. It does not establish:

- Validated smoke localization.
- Causal feature importance.
- Representative population-level model performance.
- Superior model robustness.
- Physical smoke movement or temporal dynamics.
- Operational readiness.

Detailed research evidence, statistical analysis, conclusions, limitations, and verification records are preserved in the Role 7 research notebooks and shared research artifacts.

## 13. Research Conclusions

The project demonstrated the challenges associated with developing reliable wildfire smoke classifiers using fixed-position camera imagery and timestamp-derived labels.

The principal conclusions were:

1. Consistent dataset preparation and shared evaluation populations are essential for meaningful model comparisons.
2. Custom CNN performance remained limited despite extensive training and hyperparameter optimization.
3. The evaluated CNN-LSTM did not demonstrate reliable smoke discrimination at the primary classification threshold.
4. EfficientNetB0 provided the strongest observed discrimination among the evaluated architectures.
5. Transfer learning demonstrated potential but did not achieve sufficient early smoke detection or false-alarm performance for operational use.
6. Spatial occlusion revealed substantial differences in model probability sensitivity.
7. Temporal occlusion revealed greater sensitivity to recent frames within the selected CNN-LSTM candidates.
8. Model sensitivity and classification stability must be interpreted alongside probability distributions and baseline classification behavior.
9. Additional dataset development, annotation, model evaluation, and independent validation are required before operational application.

## 14. Research Limitations and Future Work

### Limitations

Important limitations include:

- Timestamp-derived labels without comprehensive independent visual annotation.
- Limited recording and event diversity.
- Potential camera and scene overlap across dataset partitions.
- Faint smoke and visually similar atmospheric conditions.
- Limited model discrimination and probability calibration.
- High false-positive rates.
- Overlapping temporal windows.
- Nonrepresentative exploratory occlusion candidates.
- Potential artifacts introduced by input masking.
- Incomplete computational timing measurements.
- Limited independent repetition of training experiments.

### Future Research

Recommended future research includes:

- Independent visual smoke annotation and label quality assessment.
- Expanded wildfire event, camera, geographic, and atmospheric coverage.
- Independent negative examples containing clouds, fog, haze, and other smoke-like conditions.
- Improved early smoke detection and false-alarm evaluation.
- Alternative image resolutions and localized feature extraction.
- Improved transfer learning and temporal modeling strategies.
- Probability calibration and threshold selection.
- Repeated experiments across independent random seeds.
- Complementary explainability methods.
- Exploratory model ensemble research.
- Controlled computational and deployment benchmarking.

## 15. Installation and Environment Setup

### 15.1 Clone the Repository

```bash
git clone https://github.com/AndrewRCMiller/seis764-wildfire-smoke-detection.git

cd seis764-wildfire-smoke-detection

git switch main
```

The main branch contains the integrated project.

### 15.2 Local Python Environment

A dedicated Python environment is recommended.

The final repository verification was performed using Python 3.12.12.

Using Conda:

```bash
conda create -n SEIS764 python=3.12 -y

conda activate SEIS764

python -m pip install -r requirements.txt
```

Alternatively, using a Python virtual environment on Linux or WSL:

```bash
python3 -m venv .venv

source .venv/bin/activate

python -m pip install -r requirements.txt
```

### 15.3 Google Colab

Google Colab was used for portions of model training and research execution.

To clone the repository from a Colab notebook:

```python
!git clone https://github.com/AndrewRCMiller/seis764-wildfire-smoke-detection.git

%cd seis764-wildfire-smoke-detection
```

Review the installed Colab packages before installing or upgrading dependencies.

A GPU runtime is recommended for intentional model training and computationally intensive inference experiments.

Reviewing saved notebook outputs does not require a GPU.

### 15.4 Role 2 Dependencies

Role 2 maintains a separate requirements file.

```bash
cd notebooks/02_cnn_architecture

python -m pip install -r requirements-role2.txt
```

Graphviz and `pydot` may be required for optional model architecture diagrams.

See the Role 2 documentation for component-specific installation and execution instructions.

## 16. User Guide and Shared Data Access

### 16.1 Shared Project Storage

Large datasets, model checkpoints, and complete research artifact packages are maintained separately from GitHub in shared Google Drive storage.

The general shared project directory convention is:

```text
SEIS764_Wildfire_Smoke_Project/
├── datasets/
│   ├── raw/
│   ├── metadata/
│   ├── processed/
│   └── sequences/
├── model_checkpoints/
├── results/
└── project_documents/
```

Individual research components may use additional subdirectories or component-specific storage conventions.

### 16.2 Creating a Shared Image Folder

For new research environments:

1. Create a shared Google Drive project folder.
2. Create a `datasets/` directory for image data and associated metadata.
3. Store original FIgLib imagery in a dedicated raw image directory.
4. Preserve original recording directories and image filenames.
5. Store processed images and generated metadata separately.
6. Grant appropriate access to authorized project collaborators.
7. Add a shortcut to the shared project folder in each collaborator's My Drive when using Google Colab.

Do not modify original research imagery or overwrite historical model checkpoints.

### 16.3 Mounting Google Drive

```python
from google.colab import drive

drive.mount("/content/drive")
```

Example project root:

```python
from pathlib import Path

PROJECT_ROOT = Path(
    "/content/drive/MyDrive/"
    "SEIS764_Wildfire_Smoke_Project"
)

print(PROJECT_ROOT.exists())
```

The actual path depends on the user's Google Drive folder and shortcut configuration.

Shared Drive access must be obtained from an authorized project collaborator. Cloning the GitHub repository does not automatically provide access to externally stored datasets or model checkpoints.

### 16.4 Recommended Notebook Review Order

For reviewing the completed project, follow the role numbering:

1. Dataset preparation.
2. CNN architecture.
3. CNN training.
4. Temporal sequence preparation.
5. CNN-LSTM development.
6. Model evaluation.
7. Transfer learning and occlusion sensitivity.

For intentional research reproduction, temporal dataset preparation must be completed before CNN-LSTM training, and all required model checkpoints must be available before matched evaluation or occlusion experiments.

### 16.5 Important Execution Notice

The notebooks preserve historical research code and executed outputs.

They are not designed as a single unattended production pipeline.

**Do not use Run All indiscriminately against the completed research environment.**

Some notebooks contain historical training, recovery, checkpoint management, and experimental execution cells that may modify research state or require substantial computational resources.

Before executing research cells:

- Review the notebook instructions.
- Confirm dataset and checkpoint paths.
- Confirm the required dependencies.
- Preserve original research artifacts.
- Use separate output directories for new experiments.
- Avoid overwriting frozen test predictions or historical checkpoints.

Complete end-to-end reproduction in a fresh runtime has not been established during final repository verification.

## 17. Research Artifacts and Documentation

### Tracked Repository Artifacts

The repository preserves:

- Research notebooks and historical outputs.
- Dataset inventories and metadata.
- Dataset split assignments.
- Class imbalance experiment manifests.
- Temporal sequence metadata.
- Model evaluation predictions.
- Classification and early smoke metrics.
- False-alarm analysis.
- Supporting source code and automated tests.
- Role-specific technical documentation.

### External Research Artifacts

Shared Google Drive contains large research artifacts, including:

- Raw and processed imagery.
- Trained model checkpoints.
- Training histories and experiment logs.
- Complete transfer learning research outputs.
- Spatial and temporal occlusion sensitivity outputs.
- Research figures and verification records.

Role 7 research artifact locations are documented in the [Role 7 README](notebooks/07_transfer_learning_explainability/README.md).

The final Role 7 occlusion research package contains 318 files totaling approximately 80.52 MB. Its final research verification completed 283 of 283 checks successfully.

These research-package checks are distinct from the final repository unit tests.

## 18. Testing and Final Verification

Final repository verification was performed on December 22, 2026, following integration of all seven project development branches.

### Verification Results

| Verification Component | Result |
|---|---|
| Development branches integrated | 7/7 |
| Notebook structural validation | 12/12 passed |
| Role 2 selected automated tests | 59/59 passed |
| Role 3 automated tests | 20/20 passed |
| Role 4 automated tests | 6/6 passed |
| Total selected automated tests | 85/85 passed |
| Failed selected tests | 0 |
| Deselected slow tests | 2 |
| Python dependency consistency | Passed |

### Running Root Project Tests

From the repository root:

```bash
python -m pytest tests/ -v
```

### Running Role 2 Tests

```bash
(
    cd notebooks/02_cnn_architecture
    python -m pytest tests/ -v -m "not slow"
)
```

The test suites should be executed separately because both components contain Python packages named `src`.

### Verification Limitations

The Role 2 test suite produced 410 warnings associated with Keras/NumPy compatibility and optimizer state loading. All selected tests passed.

Two slow tests were excluded.

Final verification did not include retraining the research models, repeating historical experiments, comprehensive credential scanning, or complete fresh-runtime execution of every notebook.

See [Final Repository Verification](docs/FINAL_VERIFICATION.md) for the complete verification record.

## 19. GitHub Development and Integration History

The project was developed using seven dedicated GitHub branches.

| Role | Development Branch |
|---|---|
| 1 | `role1-dataset-preparation` |
| 2 | `role2-cnn-architecture` |
| 3 | `role3-cnn-training` |
| 4 | `role4-temporal-sequences` |
| 5 | `role5-cnn-lstm` |
| 6 | `role6-model-evaluation` |
| 7 | `role7-transfer-learning-explainability` |

All seven development branches have been integrated into `main`.

The original branches and commit histories are preserved to maintain development history and attribution.

A backup branch, `backup/main-before-final-integration`, was created locally before the remaining development branches were merged.

Microsoft Teams served as the primary project communication and coordination channel.

Large datasets, model checkpoints, credentials, and temporary research files are excluded from version control.

## 20. References and Acknowledgments

### Dataset and Example Imagery

High Performance Wireless Research and Education Network. (n.d.). *Fire Ignition Images Library (FIgLib)* [Dataset]. University of California San Diego.

https://hpwren.ucsd.edu/HPWREN-FIgLib/

High Performance Wireless Research and Education Network. (2020, December 8). *Wildfire smoke camera recording: 20201208_FIRE_om-s-mobo-c* [Video]. University of California San Diego.

https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/20201208_FIRE_om-s-mobo-c/20201208_FIRE_om-s-mobo-c.mp4

High Performance Wireless Research and Education Network. (2020, December 8). *Wildfire smoke camera image: 1607466879_+01560* [Photograph]. University of California San Diego.

https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/20201208_FIRE_om-s-mobo-c/1607466879_%2B01560.jpg

### Technical Resources

- TensorFlow: https://www.tensorflow.org/
- Keras: https://keras.io/
- Scikit-learn: https://scikit-learn.org/
- Google Colab: https://colab.research.google.com/
- Jupyter: https://jupyter.org/

### Acknowledgments

The project team acknowledges the University of St. Thomas School of Engineering, SEIS 764 course instructor Dr. Chih Lai, and HPWREN for providing the educational and research resources supporting this project.

Original role-specific documentation, including applicable AI assistance disclosures, is retained within the repository.

## 21. Project Status

**Academic research project completed — December 2026.**

- All seven development branches integrated.
- Research notebooks and historical outputs preserved.
- Final matched model evaluation completed.
- Transfer learning and occlusion sensitivity research completed.
- All 12 notebooks structurally validated.
- All 85 selected automated tests passed.
- Research limitations and future recommendations documented.

The repository represents the completed academic research project and provides a foundation for future wildfire smoke detection research.

The evaluated models are not validated for standalone operational wildfire detection.