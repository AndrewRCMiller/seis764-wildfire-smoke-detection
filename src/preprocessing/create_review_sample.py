
"""
SEIS 764 — Wildfire Smoke Detection
Role 1: Dataset Preparation and Preprocessing

Select representative frames for visual label review.

Input:
    data/metadata/labeled_images.csv

Output:
    data/metadata/label_review_sample.csv

No images are downloaded.
"""

from pathlib import Path
import pandas as pd


INPUT_FILE = Path("data/metadata/labeled_images.csv")
OUTPUT_FILE = Path("data/metadata/label_review_sample.csv")

# Representative positions relative to the first-smoke reference.
TARGET_TIMES = {
    "early_before": -1800,
    "just_before": -60,
    "at_reference": 0,
    "just_after": 60,
    "late_after": 1800,
}


def main():
    df = pd.read_csv(INPUT_FILE)

    required = [
        "sequence_id",
        "event_group_id",
        "camera_id",
        "capture_epoch_s",
        "relative_smoke_s",
        "source_url",
        "provisional_label",
        "split",
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    review_rows = []

    for sequence_id, group in df.groupby("sequence_id"):
        group = group.sort_values("capture_epoch_s")

        used_indices = set()

        for review_position, target_time in TARGET_TIMES.items():
            # Find the closest available frame that has not
            # already been selected for this sequence.
            candidates = group.loc[
                ~group.index.isin(used_indices)
            ].copy()

            if candidates.empty:
                break

            candidates["distance"] = (
                candidates["relative_smoke_s"] - target_time
            ).abs()

            selected_index = candidates["distance"].idxmin()
            used_indices.add(selected_index)

            record = group.loc[selected_index].to_dict()
            record["review_position"] = review_position
            record["target_relative_s"] = target_time
            record["reviewed_label"] = pd.NA
            record["review_notes"] = ""

            review_rows.append(record)

    review_df = pd.DataFrame(review_rows)

    review_df = review_df.sort_values(
        ["sequence_id", "capture_epoch_s"]
    ).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    review_df.to_csv(OUTPUT_FILE, index=False)

    print("=" * 60)
    print("LABEL REVIEW SAMPLE")
    print("=" * 60)

    print(f"Total sequences: {df['sequence_id'].nunique():,}")
    print(f"Selected review images: {len(review_df):,}")
    print(
        "Sequences represented:",
        review_df["sequence_id"].nunique(),
    )

    print("\nReview positions:")
    print(review_df["review_position"].value_counts().to_string())

    print(f"\nSaved: {OUTPUT_FILE}")
    print("No images were downloaded.")


if __name__ == "__main__":
    main()
