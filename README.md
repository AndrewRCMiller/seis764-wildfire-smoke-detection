# SEIS 764 — Wildfire Smoke Detection

**University of St. Thomas**  
**SEIS 764 — Artificial Intelligence | Fall 2026**

## 1. Project Overview

This project develops and compares two deep learning approaches
for detecting wildfire smoke in camera imagery:

1. Convolutional Neural Network (CNN)
2. Convolutional Neural Network with Long Short-Term Memory (CNN-LSTM)

The CNN classifies individual images, while the CNN-LSTM
incorporates temporal information from image sequences.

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

Each role has an assigned notebook directory. Members should
coordinate changes that affect other roles.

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
    │   └── shared/
    ├── reports/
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

Create a virtual environment:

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
2. Add it to `requirements.txt`.
3. Test compatibility with the existing environment.
4. Submit the update through a pull request.

Do not commit virtual environments, downloaded packages,
or large model files to GitHub.

## 5. Working with Jupyter Notebooks

Each role has an assigned notebook directory corresponding
to its project responsibility.

Members may create additional notebooks within their
assigned directory as needed.

### Notebook Guidelines

1. Work primarily within your assigned notebook directory.
2. Use descriptive filenames for additional notebooks.
3. Organize notebooks with Markdown explanations.
4. Do not commit large datasets or model files.
5. Remove unnecessary outputs before committing notebooks.
6. Commit and push changes regularly to your Git branch.
7. Coordinate changes to shared code with affected members.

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

Each member should work on their own Git branch.

The `main` branch represents the shared, reviewed
project version.

### Clone the Repository

    git clone https://github.com/AndrewRCMiller/seis764-wildfire-smoke-detection.git
    cd seis764-wildfire-smoke-detection

### Create a Working Branch

    git switch -c feature/your-role

Suggested branches:

- `feature/dataset-preparation`
- `feature/cnn-architecture`
- `feature/cnn-training`
- `feature/temporal-sequences`
- `feature/cnn-lstm`
- `feature/model-evaluation`

### Save and Push Changes

    git add .
    git commit -m "Describe your changes"
    git push -u origin feature/your-role

Before starting new work, synchronize with the latest
approved changes on the main branch.

Submit a pull request to merge completed work into main.

Do not push directly to main unless coordinated with
the project team.

### Pull Requests

Pull requests should include:

- A short description of changes
- Any dependencies or dataset changes
- Testing performed
- Relevant results or outputs

Changes affecting shared code or datasets should be
reviewed by the relevant team members.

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

Initial repository and shared infrastructure setup.

Dataset preparation and model development will follow.
