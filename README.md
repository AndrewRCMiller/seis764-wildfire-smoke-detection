# SEIS 764 — Wildfire Smoke Detection

**University of St. Thomas**  
**SEIS 764 — Artificial Intelligence | Fall 2026**

## 1. Project Overview

This project develops and compares two primary deep learning approaches
for detecting wildfire smoke in camera imagery:

1. Convolutional Neural Network (CNN)
2. Convolutional Neural Network with Long Short-Term Memory (CNN-LSTM)

The CNN classifies individual images, while the CNN-LSTM
incorporates temporal information from image sequences.

Role 7 extends this work through pretrained CNN transfer learning and
spatial and temporal occlusion sensitivity analysis. The selected
transfer learning model is EfficientNetB0. The explainability study
compares EfficientNetB0, the custom CNN, and CNN-LSTM on matched candidates.

The project uses HPWREN FIgLib wildfire imagery and additional
negative examples, including clouds, fog, haze, and dust.

## 2. Team Responsibilities

| Role | Responsibility |
|---|---|
| Role 1 | Dataset Preparation and Preprocessing |
| Role 2 | CNN Architecture and Development |
| Role 3 | CNN Training and Hyperparameter Optimization |
| Role 4 | Temporal Dataset and Sequence Preparation |
| Role 5 | CNN-LSTM Architecture and Training |
| Role 6 | Model Evaluation and Comparison |
| Role 7 | Transfer Learning and Model Explainability |

Each role has an assigned notebook directory and GitHub branch.

Members are responsible for completing their assigned work and
coordinating changes that affect other roles.

## 3. Repository Structure

    wildfire-smoke-detection/
    ├── README.md
    ├── requirements.txt
    ├── .gitignore
    ├── configs/
    ├── data/
    │   ├── metadata/
    │   └── processed/
    ├── docs/
    ├── notebooks/
    │   ├── 01_dataset_preparation/
    │   ├── 02_cnn_architecture/
    │   ├── 03_cnn_training/
    │   ├── 04_temporal_sequences/
    │   ├── 05_cnn_lstm/
    │   ├── 06_model_evaluation/
    │   ├── 07_transfer_learning_explainability/
    │   │   ├── README.md
    │   │   ├── 07a_transfer_learning.ipynb
    │   │   └── 07b_occlusion_sensitivity.ipynb
    │   └── shared/
    ├── reports/
    ├── results/
    │   └── evaluation/
    ├── src/
    │   ├── preprocessing/
    │   ├── models/
    │   ├── training/
    │   └── evaluation/
    └── tests/

## 4. Software Requirements and Environment Setup

### Prerequisites

Each team member needs:

- Python 3.11 (recommended shared version)
- Git and access to the private GitHub repository
- VS Code with Python and Jupyter extensions, or Google Colab
- Access to the shared project Google Drive
- Internet access to install Python packages

A GPU is recommended for model training but is not required
for dataset preparation or basic notebook development.

### Python Dependencies

The repository contains a `requirements.txt` file with
the shared Python dependencies.

These include:

- TensorFlow / Keras
- NumPy and pandas
- SciPy
- OpenCV and Pillow
- scikit-learn
- Matplotlib and Seaborn
- JupyterLab and ipykernel
- tqdm and PyYAML

### Local Setup — VS Code / Jupyter

Clone the repository:

    git clone https://github.com/AndrewRCMiller/seis764-wildfire-smoke-detection.git
    cd seis764-wildfire-smoke-detection

Create a Python virtual environment:

    python3.11 -m venv .venv

Activate it on Linux, macOS, or WSL:

    source .venv/bin/activate

On Windows PowerShell:

    .venv\Scripts\Activate.ps1

Upgrade pip and install project dependencies:

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

Register the environment as a Jupyter kernel:

    python -m ipykernel install --user --name wildfire-smoke --display-name "Wildfire Smoke Detection"

Verify TensorFlow:

    python -c "import tensorflow as tf; print(tf.__version__)"

Check GPU availability:

    python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

GPU acceleration may require additional platform-specific
drivers and CUDA configuration.

Select the new Python environment as your notebook kernel
in VS Code or Jupyter.

### Google Colab Setup

Each team member is responsible for setting up and managing
their own Google Colab environment.

Google Colab provides free and paid compute options.
GPU availability, usage limits, and runtime duration vary.

A paid Colab subscription is not required for participation.

To open a notebook:

1. Visit https://colab.research.google.com/
2. Select the GitHub tab.
3. Authorize GitHub access if prompted.
4. Locate the private project repository.
5. Open the notebook corresponding to your role.
6. Connect to an available runtime.

Colab includes many common Python packages.

If the repository has been cloned into the Colab runtime,
navigate to the repository directory and install dependencies:

    %cd /content/seis764-wildfire-smoke-detection
    %pip install -r requirements.txt

Access to a private repository requires authentication.
Do not place GitHub tokens or credentials in notebooks.

Installing dependencies may require restarting the runtime.
Some Colab preinstalled packages may have version conflicts,
so verify the environment before training.

Colab runtimes are temporary. Save important code to GitHub
and datasets or model outputs to persistent storage.

### Updating Dependencies

If a new library is needed:

1. Discuss the dependency with the team.
2. Add it to `requirements.txt` on your role branch.
3. Test compatibility with the existing environment.
4. Coordinate the change with other affected members.
5. Include the change in your final pull request.

Do not commit virtual environments, downloaded packages,
or large model files to GitHub.

## 5. Working with Jupyter Notebooks

Each role has an assigned notebook directory corresponding
to its project responsibility.

Members may create additional notebooks within their
assigned directory as needed.

### Notebook Assignments

| Role | Notebook Directory |
|---|---|
| Role 1 | `notebooks/01_dataset_preparation/` |
| Role 2 | `notebooks/02_cnn_architecture/` |
| Role 3 | `notebooks/03_cnn_training/` |
| Role 4 | `notebooks/04_temporal_sequences/` |
| Role 5 | `notebooks/05_cnn_lstm/` |
| Role 6 | `notebooks/06_model_evaluation/` |
| Role 7 | `notebooks/07_transfer_learning_explainability/` |

See the [Role 7 research README](notebooks/07_transfer_learning_explainability/README.md)
for notebook descriptions, findings, limitations, and execution guidance.

### Notebook Guidelines

1. Work primarily within your assigned notebook directory.
2. Use descriptive filenames for additional notebooks.
3. Organize notebooks with Markdown explanations.
4. Do not commit large datasets or model files.
5. Remove unnecessary outputs before committing notebooks.
6. Commit and push changes regularly to your assigned branch.
7. Coordinate changes to shared code with affected members.
8. Do not directly modify another role's notebooks without coordination.

### Shared Notebooks

The `notebooks/shared/` directory contains notebooks for
shared exploration, testing, and integration.

Members should coordinate before modifying shared notebooks.

### Reusable Python Code

Notebooks should be used for experimentation, development,
and documenting results.

Reusable Python functions should be placed in the
appropriate `src/` directory.

For example:

- CNN architecture code: `src/models/`
- Image preprocessing: `src/preprocessing/`
- Training utilities: `src/training/`
- Evaluation functions: `src/evaluation/`

This allows multiple notebooks to use the same Python code
without duplicating implementations.

## 6. Dataset Storage and Access

Large datasets will be stored in the shared project
Google Drive rather than GitHub.

The planned Google Drive structure is:

    SEIS764_Wildfire_Smoke_Project/
    ├── datasets/
    │   ├── raw/
    │   │   ├── figlib/
    │   │   └── negative_examples/
    │   ├── metadata/
    │   ├── processed/
    │   └── sequences/
    ├── model_checkpoints/
    ├── results/
    └── project_documents/

The Google Drive link will be shared through Microsoft Teams
after the shared folder is created.

### Dataset Rules

1. Do not modify or overwrite original raw images.
2. Save processed images separately from raw images.
3. Preserve image filenames and sequence identifiers.
4. Use shared dataset metadata and labels.
5. Keep related image sequences together when splitting data.
6. Do not independently create incompatible dataset splits.
7. Document preprocessing and dataset changes.
8. Coordinate shared dataset modifications with the team.

Dataset splits will be established centrally to reduce
the risk of data leakage between training and evaluation.

### Accessing Google Drive in Colab

Mount Google Drive in your notebook:

    from google.colab import drive
    drive.mount('/content/drive')

If the project folder was shared with you, add a shortcut
to the shared folder in your own My Drive.

Example:

    from pathlib import Path

    PROJECT_DATA = Path(
        "/content/drive/MyDrive/"
        "SEIS764_Wildfire_Smoke_Project/datasets"
    )

    print(PROJECT_DATA.exists())

The actual path depends on where the shortcut is placed.

For local development, use a configurable local dataset
path instead of hardcoding a Colab-specific path.

### Data Storage Guidelines

- Raw images should remain unchanged.
- Processed images should be stored separately.
- Temporal sequences should preserve chronological order.
- Dataset metadata should use consistent identifiers.
- Model checkpoints should be stored outside GitHub.
- Do not duplicate large datasets unnecessarily.
- Preserve Role 7 experimental results and research artifacts in the shared
  Google Drive under `results/transfer_learning/` and
  `results/occlusion_sensitivity/`. The executed notebooks and documentation
  are maintained in GitHub; the full results packages need not be duplicated.

## 7. Shared Dataset Metadata

Dataset metadata will be maintained in CSV format.

Metadata may include:

- Image filename and relative path
- Image label
- Fire event or sequence identifier
- Camera or station identifier
- Timestamp, where available
- Dataset split
- Source dataset

All members should use the same agreed-upon metadata,
labels, and training/validation/test splits.

Metadata schemas and preprocessing conventions will be
documented as they are finalized.

## 8. GitHub Collaboration Workflow

The project uses seven dedicated development branches,
one for each role.

Each member works independently on their assigned branch.

The `main` branch is reserved for the shared baseline
and final integrated project.

Development branches will be merged into `main` through
pull requests during the final integration phase.

### Branch Assignments

| Role | GitHub Branch |
|---|---|
| Role 1 | `role1-dataset-preparation` |
| Role 2 | `role2-cnn-architecture` |
| Role 3 | `role3-cnn-training` |
| Role 4 | `role4-temporal-sequences` |
| Role 5 | `role5-cnn-lstm` |
| Role 6 | `role6-model-evaluation` |
| Role 7 | `role7-transfer-learning-explainability` |

These branches are created by the project coordinator.

Members should use their assigned branch rather than
creating additional branches unless coordinated.

### Clone the Repository

    git clone https://github.com/AndrewRCMiller/seis764-wildfire-smoke-detection.git
    cd seis764-wildfire-smoke-detection

### Switch to Your Assigned Branch

After cloning, retrieve the latest branch information:

    git fetch origin

Switch to your assigned branch.

For example, Role 2:

    git switch role2-cnn-architecture

If the local branch does not exist, create it from
the corresponding remote branch:

    git switch --track origin/role2-cnn-architecture

Replace the branch name with your assigned role.

Verify your current branch:

    git branch --show-current

### Save and Push Changes

After making changes:

    git status
    git add .
    git commit -m "Describe your changes"
    git push

Commit and push regularly to avoid losing work.

Only commit files related to the project.
Do not commit datasets, model checkpoints, credentials,
or temporary files.

### Working Independently

Each member should:

1. Work on their assigned branch.
2. Develop notebooks and Python code for their role.
3. Commit and push changes regularly.
4. Avoid directly modifying another role's work.
5. Coordinate shared code and interface changes.
6. Notify the team when their component is ready.

Do not push directly to `main`.

### Coordination During Development

Although branches remain separate during development,
the project components must remain compatible.

Members should agree on:

- Dataset paths and directory conventions
- Image dimensions and preprocessing
- Label definitions and class mappings
- Training, validation, and test splits
- Model input and output formats
- Temporal sequence structure
- Evaluation metrics and output formats

Role 1 establishes the shared preprocessing and dataset
conventions.

Role 4 coordinates temporal sequence requirements
with Roles 1 and 5.

Roles 2 and 3 coordinate CNN architecture and training.

Role 6 coordinates evaluation requirements with
the model development and training roles.

Role 7 coordinates with Roles 1–6 to reuse dataset splits,
model checkpoints, sequence inputs, and standardized evaluation outputs.

Changes affecting multiple roles should be discussed
in Microsoft Teams.

### Final Integration and Merging

Once individual components are complete, each member
will submit a pull request from their assigned branch
into `main`.

The project coordinator will review the pull requests
and coordinate integration.

Suggested integration order:

1. Role 1 — Dataset preparation and preprocessing
2. Role 2 — CNN architecture
3. Role 4 — Temporal sequence preparation
4. Role 3 — CNN training
5. Role 5 — CNN-LSTM architecture and training
6. Role 6 — Model evaluation and comparison
7. Role 7 — Transfer learning and model explainability

The actual merge order may change depending on
component dependencies.

Each branch should be tested before merging.

### Pull Request Requirements

Pull requests should include:

- Summary of completed work
- Files and components changed
- Dependencies on other roles
- Testing performed
- Relevant results or outputs
- Known issues or limitations

Merge conflicts must be resolved before integration.

After merging, the combined project should be tested
to confirm that the components work together.

### Important GitHub Rules

1. Do not push directly to `main`.
2. Do not force-push shared branches.
3. Do not delete another member's branch.
4. Do not merge another role's work without coordination.
5. Do not commit large datasets or trained models.
6. Keep GitHub credentials and API keys out of the repository.
7. Use pull requests for final integration.

## 9. Model Development and Integration

The CNN and CNN-LSTM models should use consistent dataset
labels and agreed-upon evaluation splits.

Reusable Python code should be placed in `src/` rather
than duplicated across notebooks.

Model architectures, preprocessing utilities, training
code, and evaluation functions should be documented.

Trained model checkpoints should be stored in the shared
Google Drive rather than GitHub.

Model outputs should identify:

- Model architecture
- Dataset version
- Training configuration
- Training run
- Evaluation results

The team should coordinate integration points between
dataset preparation, model development, training,
temporal sequence preparation, and evaluation.

Role 7 evaluates ImageNet-pretrained MobileNetV2, ResNet50, and
EfficientNetB0 and investigates class imbalance, weighting, augmentation,
and threshold selection. Spatial and temporal occlusion experiments
provide exploratory evidence about model sensitivity, not validated
smoke localization or operational readiness. Full held-out team model
comparison remains distinct from the matched occlusion candidate study.

## 10. Communication

Microsoft Teams is the primary communication channel
for the project.

Use Teams for:

- Project announcements
- Questions and discussions
- Dataset updates
- Development progress
- Integration coordination
- Shared links and documents
- Decisions affecting other team members

Important project discussions and decisions should remain
in Teams rather than being scattered across email threads.

## 11. Project Status

The shared repository, role branches, dataset infrastructure, and
independent development workflows have been established.

Role 7 has completed its transfer learning and occlusion sensitivity
research. Both executed notebooks are preserved on the Role 7 branch.
The final occlusion research package contains 318 files in shared Google
Drive, with 283/283 Section 16 verification checks passed.

See the [Role 7 research README](notebooks/07_transfer_learning_explainability/README.md)
for detailed results and artifact locations.

Final team integration, combined evaluation, and pull requests remain
subject to team coordination. Role 7 has not yet been merged into `main`.
