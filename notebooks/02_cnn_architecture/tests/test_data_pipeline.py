"""Input-pipeline tests: shuffling, alignment, preprocessing parity, padding."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import needs_tf
from src.training.data_access import subsample_events


def test_subsample_events_keeps_whole_events(source):
    df = source.manifest
    small = subsample_events(df, 1, seed=0)
    for split, frame in small.groupby("split"):
        assert frame["event_group_id"].nunique() == 1
        event = frame["event_group_id"].iloc[0]
        assert len(frame) == int(((df["split"] == split) & (df["event_group_id"] == event)).sum())


def _paths(batch) -> list[str]:
    return [p.decode() if isinstance(p, bytes) else str(p) for p in np.asarray(batch[2])]


@needs_tf
def test_first_training_batch_mixes_events_and_labels(source, test_cfg):
    from src.training import data

    train_df = source.split_frame("train")
    ds = data.make_dataset(train_df, test_cfg, training=True, seed=1, include_paths=True)
    batch = next(iter(ds))
    events = train_df.set_index("abs_path").loc[_paths(batch), "event_group_id"]
    assert events.nunique() > 1, "training batch came from a single fire event (not shuffled)"
    assert len(np.unique(np.asarray(batch[1]))) == 2
    sorted_first = train_df["abs_path"].tolist()[: len(events)]
    assert _paths(batch) != sorted_first


@needs_tf
def test_evaluation_order_matches_manifest(source, test_cfg):
    from src.training import data

    val_df = source.split_frame("validation")
    paths, labels = [], []
    for batch in data.make_eval_dataset(val_df, test_cfg, include_paths=True):
        paths += _paths(batch)
        labels += np.asarray(batch[1]).reshape(-1).astype(int).tolist()
    assert paths == val_df["abs_path"].tolist()
    assert labels == val_df["smoke_label"].tolist()


@needs_tf
def test_training_and_evaluation_paths_give_identical_tensors(source, test_cfg):
    from src.training import data

    train_df = source.split_frame("train")
    target = train_df["abs_path"].iloc[0]
    reference = np.asarray(data.preprocess_path(target, test_cfg))
    for batch in data.make_dataset(train_df, test_cfg, training=True, seed=3, include_paths=True):
        for image, path in zip(np.asarray(batch[0]), _paths(batch)):
            if path == target:
                np.testing.assert_allclose(image, reference)
                return
    pytest.fail("image not found in the training stream")


@needs_tf
def test_shape_range_and_padding(source, test_cfg):
    from src.training import data

    df = source.split_frame("train")
    wide = df[df["width_px"] / df["height_px"] > 1.4]["abs_path"].iloc[0]   # 3:2 image
    image = np.asarray(data.preprocess_path(wide, test_cfg))
    assert image.shape == (64, 64, 3)
    assert image.min() >= 0.0 and image.max() <= 1.0
    # A 3:2 image fitted into a square with "pad" leaves empty rows top and bottom.
    assert np.allclose(image[0], 0.0) and np.allclose(image[-1], 0.0)
    assert image[32].max() > 0.1
