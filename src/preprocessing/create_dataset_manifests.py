
"""
SEIS 764 — Wildfire Smoke Detection
Role 1: Master and CNN Dataset Manifests

Creates:
    data/metadata/master_dataset.csv
    data/metadata/cnn_dataset.csv

Uses existing labels and split assignments.
Does not download images.
"""

from pathlib import Path
import pandas as pd

# Paths relative to this script's project directory
PROJECT_DIR = Path(__file__).resolve().parents[2]
METADATA_DIR = PROJECT_DIR / "data" / "metadata"

INPUT_FILE = METADATA_DIR / "labeled_images.csv"
MASTER_OUTPUT = METADATA_DIR / "master_dataset.csv"
CNN_OUTPUT = METADATA_DIR / "cnn_dataset.csv"

# Exclude uncertain near-reference images from the
# initial CNN dataset (2 minutes on either side).
EXCLUSION_WINDOW_SECONDS = 120

# Future location of images in shared Google Drive
IMAGE_ROOT = "datasets/processed/images"


def main():
    df = pd.read_csv(
        INPUT_FILE,
        dtype={"event_group_id": str}
    )

    required = [
        "sequence_id",
        "event_group_id",
        "camera_id",
        "capture_epoch_s",
        "relative_smoke_s",
        "image_filename",
        "source_url",
        "split",
        "provisional_label",
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Use existing provisional labels: 0 or 1.
    df["label"] = df["provisional_label"].astype(int)
    df["label_source"] = "figlib_reference_timestamp"

    # Keep all images in the master dataset.
    # CNN initially excludes near-reference images.
    df["eligible_for_cnn"] = (
        df["relative_smoke_s"].abs()
        > EXCLUSION_WINDOW_SECONDS
    )

    # Image paths relative to shared Google Drive root.
    df["image_path"] = (
        IMAGE_ROOT + "/"
        + df["sequence_id"].astype(str) + "/"
        + df["image_filename"].astype(str)
    )

    # Chronological ordering for CNN-LSTM preparation.
    df = df.sort_values(
        ["sequence_id", "capture_epoch_s"]
    ).reset_index(drop=True)

    # Check for duplicate image records.
    if df.duplicated(
        ["sequence_id", "image_filename"]
    ).any():
        raise RuntimeError("Duplicate image records found.")

    # Verify sequences never cross splits.
    sequence_splits = (
        df.groupby("sequence_id")["split"].nunique()
    )

    if (sequence_splits > 1).any():
        raise RuntimeError("Sequence leakage detected!")

    # Verify provisional event-date groups stay together.
    event_splits = (
        df.groupby("event_group_id")["split"].nunique()
    )

    if (event_splits > 1).any():
        raise RuntimeError("Event-group leakage detected!")

    # Save master dataset: all images.
    df.to_csv(MASTER_OUTPUT, index=False)

    # Save CNN dataset: eligible individual frames.
    cnn_df = df[df["eligible_for_cnn"]].copy()
    cnn_df.to_csv(CNN_OUTPUT, index=False)

    print("=" * 60)
    print("MASTER DATASET")
    print("=" * 60)
    print("Total images:", len(df))
    print("Total sequences:", df["sequence_id"].nunique())

    print("\nMaster split/label counts:")
    print(df.groupby(["split", "label"]).size())

    print("\n" + "=" * 60)
    print("CNN DATASET")
    print("=" * 60)
    print("Total images:", len(cnn_df))
    print(
        "Excluded near reference:",
        len(df) - len(cnn_df)
    )

    print("\nCNN split/label counts:")
    print(cnn_df.groupby(["split", "label"]).size())

    print("\nSequence leakage: PASSED")
    print("Provisional event-date leakage: PASSED")

    print("\nCreated:")
    print(MASTER_OUTPUT)
    print(CNN_OUTPUT)

    print("\nNOTE: Image paths are future Google Drive locations.")
    print("No images were downloaded.")


if __name__ == "__main__":
    main()
