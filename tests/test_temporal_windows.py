"""Tests for five-frame temporal windows."""

import unittest

import pandas as pd

from src.preprocessing.create_temporal_windows import (
    MAX_GAP_SECONDS,
    WINDOW_SIZE,
    build_windows,
    validate_windows,
)


def frame(
    sequence_id,
    epoch,
    relative,
    split="train",
    label=0,
    eligible=True,
):
    return {
        "sequence_id": sequence_id,
        "camera_id": "camera-a",
        "capture_epoch_s": epoch,
        "relative_smoke_s": relative,
        "image_filename": f"{epoch}_{relative}.jpg",
        "image_path": f"datasets/processed/images/{sequence_id}/{epoch}_{relative}.jpg",
        "split": split,
        "label": label,
        "eligible_for_cnn": eligible,
        "onset_epoch_s": epoch - relative,
    }


def master_from(rows):
    return pd.DataFrame(rows)


class TemporalWindowTests(unittest.TestCase):
    def test_stride_one_windows_on_a_regular_timeline(self):
        rows = [
            frame("seq-a", 1000 + (offset * 60), -300 + (offset * 60), label=offset // 5)
            for offset in range(7)
        ]

        windows, short_segments = build_windows(master_from(rows), {})

        self.assertEqual(short_segments, 0)
        self.assertEqual(windows["window_id"].nunique(), 3)
        self.assertEqual(len(windows), 15)
        validate_windows(windows)

        first = windows[windows["window_id"] == 1].sort_values("frame_index")
        self.assertEqual(first["frame_index"].tolist(), [0, 1, 2, 3, 4])
        self.assertTrue(pd.isna(first.iloc[0]["seconds_since_previous_frame"]))
        self.assertEqual(int(first.iloc[1]["seconds_since_previous_frame"]), 60)
        self.assertTrue((first["label"] == first.iloc[-1]["label"]).all())

    def test_gap_longer_than_two_minutes_splits_the_segment(self):
        rows = [
            frame("seq-a", 1000 + (offset * 60), offset * 60)
            for offset in range(5)
        ]
        gap_start = rows[-1]["capture_epoch_s"] + MAX_GAP_SECONDS + 1
        rows.extend(
            frame("seq-a", gap_start + (offset * 60), 1000 + (offset * 60))
            for offset in range(5)
        )

        windows, _ = build_windows(master_from(rows), {})

        self.assertEqual(windows["window_id"].nunique(), 2)
        validate_windows(windows)

        for _, window in windows.groupby("window_id"):
            gaps = window["capture_epoch_s"].diff().iloc[1:]
            self.assertTrue((gaps <= MAX_GAP_SECONDS).all())

    def test_exact_two_minute_gap_stays_in_one_segment(self):
        rows = [
            frame("seq-a", 1000 + (offset * 60), offset * 60)
            for offset in range(4)
        ]
        rows.append(
            frame(
                "seq-a",
                rows[-1]["capture_epoch_s"] + MAX_GAP_SECONDS,
                rows[-1]["relative_smoke_s"] + MAX_GAP_SECONDS,
            )
        )

        windows, short_segments = build_windows(master_from(rows), {})

        self.assertEqual(short_segments, 0)
        self.assertEqual(windows["window_id"].nunique(), 1)
        validate_windows(windows)

    def test_shared_timestamps_from_two_onsets_stay_apart(self):
        rows = []
        for offset in range(5):
            epoch = 5000 + (offset * 60)
            rows.append(frame("seq-a", epoch, epoch - 1000, label=0))
            rows.append(frame("seq-a", epoch, epoch - 1360, label=1))

        windows, _ = build_windows(master_from(rows), {})

        self.assertEqual(windows["window_id"].nunique(), 2)
        validate_windows(windows)

        for _, window in windows.groupby("window_id"):
            onsets = window["capture_epoch_s"] - window["relative_smoke_s"]
            self.assertEqual(onsets.nunique(), 1)

    def test_windows_keep_the_assigned_split(self):
        rows = [
            frame("seq-train", 1000 + (offset * 60), offset * 60, split="train")
            for offset in range(5)
        ]
        rows.extend(
            frame("seq-test", 2000 + (offset * 60), offset * 60, split="test")
            for offset in range(5)
        )
        keys = {
            (row["sequence_id"], row["image_filename"]): f"{row['sequence_id']}||{row['image_filename']}"
            for row in rows
            if row["split"] == "test"
        }

        windows, _ = build_windows(master_from(rows), keys)
        validate_windows(windows)

        train_windows = windows[windows["split"] == "train"]
        test_windows = windows[windows["split"] == "test"]
        self.assertEqual(train_windows["sequence_id"].unique().tolist(), ["seq-train"])
        self.assertEqual(test_windows["sequence_id"].unique().tolist(), ["seq-test"])
        self.assertTrue(test_windows["evaluation_key"].str.startswith("seq-test||").all())
        self.assertTrue((train_windows["evaluation_key"] == "").all())

    def test_last_frame_must_be_eligible(self):
        rows = [
            frame("seq-a", 1000 + (offset * 60), offset * 60, eligible=(offset != 4))
            for offset in range(6)
        ]

        windows, _ = build_windows(master_from(rows), {})

        self.assertEqual(windows["window_id"].nunique(), 1)
        last_epoch = windows[windows["frame_index"] == WINDOW_SIZE - 1]["capture_epoch_s"].iloc[0]
        self.assertEqual(int(last_epoch), 1000 + (5 * 60))
        validate_windows(windows)


if __name__ == "__main__":
    unittest.main()
