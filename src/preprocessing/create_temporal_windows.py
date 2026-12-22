"""
SEIS 764 — Wildfire Smoke Detection
Role 4: Temporal Dataset and Sequence Preparation

Build five-frame windows for the CNN-LSTM from the master dataset.

Input:
    data/metadata/master_dataset.csv
    results/evaluation/test_evaluation_manifest.csv

Outputs:
    data/metadata/temporal_windows.csv
    data/metadata/temporal_window_summary.csv

Run from the repository root:

    python src/preprocessing/create_temporal_windows.py

The existing train, validation, and test assignments are copied
from the master dataset. A window stays inside one camera sequence
and one smoke-reference timeline. A gap longer than 120 seconds
starts a new segment, so unrelated frames are not placed together.
"""

from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]
METADATA_DIR = PROJECT_DIR / "data" / "metadata"
EVALUATION_DIR = PROJECT_DIR / "results" / "evaluation"

MASTER_FILE = METADATA_DIR / "master_dataset.csv"
EVALUATION_FILE = EVALUATION_DIR / "test_evaluation_manifest.csv"
WINDOWS_FILE = METADATA_DIR / "temporal_windows.csv"
SUMMARY_FILE = METADATA_DIR / "temporal_window_summary.csv"

WINDOW_SIZE = 5
MAX_GAP_SECONDS = 120

WINDOW_COLUMNS = [
    "window_id",
    "frame_index",
    "sequence_id",
    "split",
    "camera_id",
    "image_path",
    "image_filename",
    "capture_epoch_s",
    "relative_smoke_s",
    "seconds_since_previous_frame",
    "label",
    "evaluation_key",
]


def load_master(path=MASTER_FILE):
    """Load the Role 1 master manifest."""

    df = pd.read_csv(
        path,
        dtype={"sequence_id": str, "event_group_id": str},
    )

    required = [
        "sequence_id",
        "camera_id",
        "capture_epoch_s",
        "relative_smoke_s",
        "image_filename",
        "image_path",
        "split",
        "label",
        "eligible_for_cnn",
    ]

    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["capture_epoch_s"] = df["capture_epoch_s"].astype(int)
    df["relative_smoke_s"] = df["relative_smoke_s"].astype(int)
    df["label"] = df["label"].astype(int)
    df["eligible_for_cnn"] = df["eligible_for_cnn"].astype(bool)

    # Frames that share a sequence can still belong to different
    # smoke-reference timelines. One validation sequence does.
    df["onset_epoch_s"] = df["capture_epoch_s"] - df["relative_smoke_s"]

    return df


def load_evaluation_keys(path=EVALUATION_FILE):
    """Map test images to the keys used for model scoring."""

    if not path.exists():
        return {}

    manifest = pd.read_csv(
        path,
        dtype={"sequence_id": str, "evaluation_key": str},
    )

    return {
        (row.sequence_id, row.image_filename): row.evaluation_key
        for row in manifest.itertuples(index=False)
    }


def segment_timeline(frames):
    """
    Split one timeline wherever the camera gap exceeds the maximum.

    frames must already be a single sequence and a single onset.
    """

    ordered = frames.sort_values(
        ["capture_epoch_s", "image_filename"]
    ).reset_index(drop=True)

    segments = []
    start = 0

    for index in range(1, len(ordered)):
        gap = (
            ordered.loc[index, "capture_epoch_s"]
            - ordered.loc[index - 1, "capture_epoch_s"]
        )

        if gap > MAX_GAP_SECONDS:
            segments.append(ordered.iloc[start:index])
            start = index

    segments.append(ordered.iloc[start:])
    return segments


def build_windows(master, evaluation_keys):
    """Create stride-1 windows whose last frame has a CNN-eligible label."""

    records = []
    window_number = 0
    short_segments = 0

    grouped = master.groupby(
        ["sequence_id", "onset_epoch_s"],
        sort=True,
    )

    for (_, _), timeline in grouped:
        for segment in segment_timeline(timeline):
            if len(segment) < WINDOW_SIZE:
                short_segments += 1
                continue

            segment = segment.reset_index(drop=True)

            for start in range(len(segment) - WINDOW_SIZE + 1):
                window = segment.iloc[start:start + WINDOW_SIZE]
                last = window.iloc[-1]

                if not bool(last["eligible_for_cnn"]):
                    continue

                window_number += 1
                label = int(last["label"])
                evaluation_key = ""

                if last["split"] == "test":
                    evaluation_key = evaluation_keys.get(
                        (last["sequence_id"], last["image_filename"]),
                        "",
                    )

                previous_epoch = None

                for frame_index, frame in enumerate(window.itertuples(index=False)):
                    if previous_epoch is None:
                        seconds_since_previous = pd.NA
                    else:
                        seconds_since_previous = (
                            frame.capture_epoch_s - previous_epoch
                        )

                    previous_epoch = frame.capture_epoch_s

                    records.append({
                        "window_id": window_number,
                        "frame_index": frame_index,
                        "sequence_id": frame.sequence_id,
                        "split": frame.split,
                        "camera_id": frame.camera_id,
                        "image_path": frame.image_path,
                        "image_filename": frame.image_filename,
                        "capture_epoch_s": frame.capture_epoch_s,
                        "relative_smoke_s": frame.relative_smoke_s,
                        "seconds_since_previous_frame": seconds_since_previous,
                        "label": label,
                        "evaluation_key": evaluation_key,
                    })

    windows = pd.DataFrame.from_records(records, columns=WINDOW_COLUMNS)
    return windows, short_segments


def validate_windows(windows):
    """Reject windows that cross a sequence, a split, or a long gap."""

    if windows.empty:
        raise RuntimeError("No temporal windows were created.")

    if list(windows.columns) != WINDOW_COLUMNS:
        raise RuntimeError("Window columns do not match the expected schema.")

    sizes = windows.groupby("window_id").size()
    if not (sizes == WINDOW_SIZE).all():
        raise RuntimeError("Every window must contain five frames.")

    for _, window in windows.groupby("window_id", sort=False):
        if window["frame_index"].tolist() != list(range(WINDOW_SIZE)):
            raise RuntimeError("Frame indexes must run from 0 through 4.")

        if window["sequence_id"].nunique() != 1:
            raise RuntimeError("A window crosses camera sequences.")

        if window["split"].nunique() != 1:
            raise RuntimeError("A window crosses dataset splits.")

        if window["label"].nunique() != 1:
            raise RuntimeError("A window has more than one label.")

        gaps = window["capture_epoch_s"].diff().iloc[1:]

        if (gaps <= 0).any() or (gaps > MAX_GAP_SECONDS).any():
            raise RuntimeError(
                "A window contains a time gap longer than "
                f"{MAX_GAP_SECONDS} seconds."
            )

        if (window["relative_smoke_s"].diff().iloc[1:] < 0).any():
            raise RuntimeError("A window goes backward in relative time.")

        last = window.iloc[-1]
        if last["split"] == "test" and not last["evaluation_key"]:
            raise RuntimeError(
                "A test window is missing its evaluation key: "
                f"{last['sequence_id']} {last['image_filename']}"
            )

        if last["split"] != "test" and last["evaluation_key"]:
            raise RuntimeError("A non-test window has an evaluation key.")


def summarize_windows(windows):
    """Count windows by the split and label of the last frame."""

    last_frames = windows[windows["frame_index"] == WINDOW_SIZE - 1]

    summary = (
        last_frames.groupby(["split", "label"])
        .size()
        .reset_index(name="windows")
    )

    return summary.sort_values(["split", "label"]).reset_index(drop=True)


def main():
    master = load_master()
    evaluation_keys = load_evaluation_keys()
    windows, short_segments = build_windows(master, evaluation_keys)
    validate_windows(windows)

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    windows.to_csv(WINDOWS_FILE, index=False)

    summary = summarize_windows(windows)
    summary.to_csv(SUMMARY_FILE, index=False)

    last_frames = windows[windows["frame_index"] == WINDOW_SIZE - 1]

    print("=" * 60)
    print("TEMPORAL WINDOWS")
    print("=" * 60)
    print(f"Master images: {len(master):,}")
    print(f"Camera sequences: {master['sequence_id'].nunique():,}")
    print(f"Windows: {len(last_frames):,}")
    print(f"Window rows: {len(windows):,}")
    print(f"Segments shorter than {WINDOW_SIZE} frames: {short_segments:,}")
    print(f"\n{summary.to_string(index=False)}")
    print(f"\nTest windows with evaluation keys: {(last_frames['split'] == 'test').sum():,}")
    print("\nSequence, split, and gap checks: PASSED")
    print("\nCreated:")
    print(f"  {WINDOWS_FILE.relative_to(PROJECT_DIR)}")
    print(f"  {SUMMARY_FILE.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
