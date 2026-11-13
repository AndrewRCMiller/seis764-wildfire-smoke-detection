
"""
SEIS 764 — Wildfire Smoke Detection Project

Role 1: Dataset Preparation and Preprocessing

Select a reproducible subset of HPWREN FIgLib sequences.

Inputs:
    data/metadata/figlib_inventory.csv

Outputs:
    data/metadata/selected_sequences.csv
    data/metadata/selected_images.csv

This script does not download images.
"""

from pathlib import Path
import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

INPUT_FILE = Path("data/metadata/figlib_inventory.csv")
OUTPUT_DIR = Path("data/metadata")

TARGET_SEQUENCES = 120
RANDOM_SEED = 764

# Minimum number of images in a sequence.
MIN_IMAGES = 40


# --------------------------------------------------
# Load inventory
# --------------------------------------------------

def load_inventory():
    df = pd.read_csv(INPUT_FILE)

    required = [
        "event_group_id",
        "camera_id",
        "capture_epoch_s",
        "image_filename",
        "source_url",
        "relative_smoke_s",
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    return df


# --------------------------------------------------
# Build sequence summary
# --------------------------------------------------

def summarize_sequences(df):
    summary = (
        df.groupby("event_group_id")
        .agg(
            camera_id=("camera_id", "first"),
            image_count=("image_filename", "count"),
            first_timestamp=("capture_epoch_s", "min"),
            last_timestamp=("capture_epoch_s", "max"),
            before_count=(
                "relative_smoke_s",
                lambda s: (s < 0).sum(),
            ),
            after_count=(
                "relative_smoke_s",
                lambda s: (s >= 0).sum(),
            ),
        )
        .reset_index()
    )

    return summary


# --------------------------------------------------
# Select sequences
# --------------------------------------------------

def select_sequences(summary):
    eligible = summary[
        (summary["image_count"] >= MIN_IMAGES)
        & (summary["before_count"] > 0)
        & (summary["after_count"] > 0)
    ].copy()

    print(f"Eligible sequences: {len(eligible)}")

    if eligible.empty:
        raise ValueError("No eligible sequences found.")

    count = min(TARGET_SEQUENCES, len(eligible))

    selected = eligible.sample(
        n=count,
        random_state=RANDOM_SEED,
    )

    return selected.sort_values("event_group_id")


# --------------------------------------------------
# Save outputs
# --------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_inventory()

    print("=" * 55)
    print("HPWREN DATASET SELECTION")
    print("=" * 55)

    print(f"Inventory images: {len(df):,}")
    print(f"Inventory sequences: {df['event_group_id'].nunique():,}")

    summary = summarize_sequences(df)
    selected = select_sequences(summary)

    selected_ids = set(selected["event_group_id"])

    selected_images = df[
        df["event_group_id"].isin(selected_ids)
    ].copy()

    selected_images = selected_images.sort_values(
        ["event_group_id", "capture_epoch_s"]
    )

    selected.to_csv(
        OUTPUT_DIR / "selected_sequences.csv",
        index=False,
    )

    selected_images.to_csv(
        OUTPUT_DIR / "selected_images.csv",
        index=False,
    )

    print(f"\nSelected sequences: {len(selected):,}")
    print(f"Selected images: {len(selected_images):,}")
    print(
        "Before reference:",
        (selected_images["relative_smoke_s"] < 0).sum(),
    )
    print(
        "At/after reference:",
        (selected_images["relative_smoke_s"] >= 0).sum(),
    )

    print("\nFiles created:")
    print("  data/metadata/selected_sequences.csv")
    print("  data/metadata/selected_images.csv")

    print("\nNo images were downloaded.")


if __name__ == "__main__":
    main()
