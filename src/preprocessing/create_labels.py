
"""
SEIS 764 — Wildfire Smoke Detection
Role 1: Dataset Preparation and Preprocessing

Create provisional smoke/no-smoke labels for the
selected HPWREN images.

Input:
    data/metadata/dataset_splits.csv

Outputs:
    data/metadata/labeled_images.csv
    data/metadata/label_summary.csv

No images are downloaded.
"""

from pathlib import Path

import pandas as pd


INPUT_FILE = Path("data/metadata/dataset_splits.csv")
OUTPUT_DIR = Path("data/metadata")

# Frames close to the first-smoke reference deserve
# additional attention during visual verification.
REVIEW_WINDOW_SECONDS = 300


def main():
    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "sequence_id",
        "event_group_id",
        "camera_id",
        "capture_epoch_s",
        "relative_smoke_s",
        "source_url",
        "split",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Provisional labels based on reference timestamps.
    df["provisional_label"] = (
        df["relative_smoke_s"] >= 0
    ).astype(int)

    # Ground-truth labels remain unknown until verified.
    df["true_label"] = pd.NA

    # Identify images near the reference timestamp.
    df["priority_review"] = (
        df["relative_smoke_s"].abs()
        <= REVIEW_WINDOW_SECONDS
    )

    df["label_status"] = "unverified"

    # These will be populated during preprocessing.
    df["image_path"] = ""

    # Preserve chronological ordering within each sequence.
    df = df.sort_values(
        ["sequence_id", "capture_epoch_s"]
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        OUTPUT_DIR / "labeled_images.csv",
        index=False,
    )

    summary = (
        df.groupby(["split", "provisional_label"])
        .agg(
            images=("sequence_id", "count"),
            priority_review=("priority_review", "sum"),
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT_DIR / "label_summary.csv",
        index=False,
    )

    print("=" * 60)
    print("PROVISIONAL LABEL SUMMARY")
    print("=" * 60)

    print(f"Total images: {len(df):,}")

    print(
        "Provisional no-smoke:",
        (df["provisional_label"] == 0).sum(),
    )

    print(
        "Provisional smoke:",
        (df["provisional_label"] == 1).sum(),
    )

    print(
        "Priority review images:",
        df["priority_review"].sum(),
    )

    print("\nBy dataset split:")
    print(summary.to_string(index=False))

    print("\nFiles created:")
    print("  data/metadata/labeled_images.csv")
    print("  data/metadata/label_summary.csv")

    print("\nAll true labels remain unverified.")
    print("No images were downloaded.")


if __name__ == "__main__":
    main()
