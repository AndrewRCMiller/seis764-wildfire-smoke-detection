
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_CSV = PROJECT_ROOT / "data/metadata/cnn_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "data/metadata/experiments"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 764

# Load the existing CNN manifest.
df = pd.read_csv(INPUT_CSV)

required_columns = {"split", "label", "image_path", "sequence_id"}
missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Use training images only.
train_df = df[df["split"] == "train"].copy()

negative_df = train_df[train_df["label"] == 0].copy()
positive_df = train_df[train_df["label"] == 1].copy()

print("Original training distribution:")
print(train_df["label"].value_counts().sort_index())

# Select 3,165 negatives and all 3,165 positives.
n_negative = min(len(negative_df), len(positive_df))

negative_sample = negative_df.sample(
    n=n_negative,
    random_state=RANDOM_SEED
)

# Shuffle positives once. Smaller samples are nested.
positive_shuffled = positive_df.sample(
    frac=1,
    random_state=RANDOM_SEED
)

def save_manifest(name, negative_count, positive_count):
    negatives = negative_sample.iloc[:negative_count]
    positives = positive_shuffled.iloc[:positive_count]

    manifest = pd.concat(
        [negatives, positives],
        ignore_index=True
    )

    manifest = manifest.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    output_path = OUTPUT_DIR / name
    manifest.to_csv(output_path, index=False)

    counts = manifest["label"].value_counts()

    print(f"\n{name}")
    print(f"Total images: {len(manifest):,}")
    print(f"No smoke (0): {counts.get(0, 0):,}")
    print(f"Smoke (1): {counts.get(1, 0):,}")
    print(f"Saved: {output_path}")

    return manifest

# Experiment A: Balanced 50/50.
balanced = save_manifest(
    "cnn_train_balanced_50_50.csv",
    negative_count=n_negative,
    positive_count=n_negative
)

# Experiment B: 80% no-smoke, 20% smoke.
n_positive_80_20 = n_negative // 4

imbalanced_80 = save_manifest(
    "cnn_train_imbalanced_80_20.csv",
    negative_count=n_negative,
    positive_count=n_positive_80_20
)

# Experiment C: 90% no-smoke, 10% smoke.
n_positive_90_10 = n_negative // 9

imbalanced_90 = save_manifest(
    "cnn_train_imbalanced_90_10.csv",
    negative_count=n_negative,
    positive_count=n_positive_90_10
)

# Confirm all images originate from the training split.
original_train_paths = set(train_df["image_path"])

for name, manifest in [
    ("balanced", balanced),
    ("80/20", imbalanced_80),
    ("90/10", imbalanced_90)
]:
    assert set(manifest["image_path"]).issubset(
        original_train_paths
    ), f"{name}: contains non-training images"

    assert manifest["image_path"].is_unique, (
        f"{name}: duplicate image paths"
    )

# Confirm the nested subsets are consistent.
assert set(imbalanced_90["image_path"]).issubset(
    set(imbalanced_80["image_path"])
)

assert set(imbalanced_80["image_path"]).issubset(
    set(balanced["image_path"])
)

print("\nAll manifest validation checks PASSED.")
print("Validation and test datasets were not modified.")
