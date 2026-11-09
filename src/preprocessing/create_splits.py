
"""
SEIS 764 — Wildfire Smoke Detection
Role 1: Dataset Preparation and Preprocessing

Create reproducible train/validation/test splits.

Groups all camera sequences from the same date together
to reduce the risk of data leakage.

Inputs:
    data/metadata/selected_images.csv

Outputs:
    data/metadata/dataset_splits.csv
    data/metadata/split_summary.csv

No images are downloaded.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


INPUT_FILE = Path("data/metadata/selected_images.csv")
OUTPUT_DIR = Path("data/metadata")

RANDOM_SEED = 764


def main():
    df = pd.read_csv(INPUT_FILE)

    # Keep the original camera-sequence identifier.
    df = df.rename(
        columns={"event_group_id": "sequence_id"}
    )

    # Provisional event grouping by date.
    df["event_group_id"] = df["sequence_id"].str[:8]

    # First split: 70% training, 30% remaining.
    first_split = GroupShuffleSplit(
        n_splits=1,
        train_size=0.70,
        random_state=RANDOM_SEED,
    )

    train_idx, remaining_idx = next(
        first_split.split(
            df,
            groups=df["event_group_id"],
        )
    )

    train_df = df.iloc[train_idx].copy()
    remaining_df = df.iloc[remaining_idx].copy()

    # Second split: divide remaining groups into
    # validation and test sets.
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=RANDOM_SEED,
    )

    val_idx, test_idx = next(
        second_split.split(
            remaining_df,
            groups=remaining_df["event_group_id"],
        )
    )

    val_df = remaining_df.iloc[val_idx].copy()
    test_df = remaining_df.iloc[test_idx].copy()

    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"

    combined = pd.concat(
        [train_df, val_df, test_df],
        ignore_index=True,
    )

    combined = combined.sort_values(
        ["split", "event_group_id", "sequence_id", "capture_epoch_s"]
    )

    # Confirm that no event group appears in multiple splits.
    leakage = combined.groupby("event_group_id")["split"].nunique()

    assert leakage.max() == 1, (
        "Data leakage detected: event groups appear "
        "in multiple splits."
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    combined.to_csv(
        OUTPUT_DIR / "dataset_splits.csv",
        index=False,
    )

    summary = (
        combined.groupby("split")
        .agg(
            images=("image_filename", "count"),
            sequences=("sequence_id", "nunique"),
            event_groups=("event_group_id", "nunique"),
        )
        .reset_index()
    )

    summary["image_percentage"] = (
        summary["images"] / len(combined) * 100
    ).round(2)

    summary.to_csv(
        OUTPUT_DIR / "split_summary.csv",
        index=False,
    )

    print("=" * 60)
    print("DATASET SPLIT SUMMARY")
    print("=" * 60)

    print(summary.to_string(index=False))

    print("\nEvent-group leakage check: PASSED")

    print("\nFiles created:")
    print("  data/metadata/dataset_splits.csv")
    print("  data/metadata/split_summary.csv")

    print("\nNo images were downloaded.")


if __name__ == "__main__":
    main()
