"""The hand-offs: feature extractor to Role 5, predictions file to Role 6."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import needs_tf
from src.evaluation.predict import (PRED_COLUMNS, TestSplitBlocked, build_prediction_frame,
                                    check_split_allowed, verify_alignment)


# --- Predictions file (no TensorFlow needed) ---------------------------------------
def test_prediction_frame_has_step23_columns_and_manifest_order(source):
    val = source.split_frame("validation")
    probs = np.linspace(0, 1, len(val))
    pred = build_prediction_frame(val, probs, run_id="run_x")
    assert list(pred.columns) == PRED_COLUMNS
    assert len(pred) == len(val)
    verify_alignment(pred, val)                      # passes in manifest order
    with pytest.raises(ValueError, match="manifest order"):
        verify_alignment(pred.iloc[::-1].reset_index(drop=True), val)
    with pytest.raises(ValueError, match="cannot be trusted"):
        build_prediction_frame(val, probs[:-1], run_id="run_x")


def test_test_split_refused_without_flag(test_cfg):
    with pytest.raises(TestSplitBlocked, match="--allow-test"):
        check_split_allowed("test", test_cfg, allow_test=False)
    check_split_allowed("test", test_cfg, allow_test=True)
    check_split_allowed("validation", test_cfg, allow_test=False)


# --- Feature extractor (TensorFlow needed) -------------------------------------------
@pytest.fixture
def saved_model(test_cfg, tmp_path):
    from src.models import cnn

    model, _ = cnn.build_and_compile(test_cfg)
    path = tmp_path / "best.keras"
    model.save(path)
    return model, path


@needs_tf
def test_saved_extractor_loads_alone_with_same_weights(saved_model, tmp_path):
    from src.models.cnn import get_extractor
    from src.models.extractor import load_extractor, save_extractor

    model, _ = saved_model
    path = save_extractor(model, tmp_path / "smoke_feature_extractor.keras")
    extractor = load_extractor(path, trainable=True)
    out = extractor(np.zeros((2, 64, 64, 3), dtype="float32"), training=False)
    assert tuple(out.shape) == (2, 128)
    for a, b in zip(get_extractor(model).get_weights(), extractor.get_weights()):
        np.testing.assert_array_equal(a, b)


@needs_tf
def test_time_distributed_wrap_shape(saved_model):
    from src.models.cnn import get_extractor
    from src.models.extractor import wrap_for_sequences

    model, _ = saved_model
    seq_model = wrap_for_sequences(get_extractor(model), seq_len=5)
    out = seq_model(np.zeros((2, 5, 64, 64, 3), dtype="float32"), training=False)
    assert tuple(out.shape) == (2, 5, 128)


@needs_tf
def test_frozen_extractor_has_no_trainable_weights_and_fixed_batchnorm(saved_model, tmp_path):
    from src.models.extractor import load_extractor, save_extractor

    model, _ = saved_model
    frozen = load_extractor(save_extractor(model, tmp_path / "ext.keras"), trainable=False)
    assert len(frozen.trainable_weights) == 0
    x = np.random.default_rng(0).uniform(0, 1, (8, 64, 64, 3)).astype("float32")
    # Frozen BatchNorm runs in inference mode even when training=True.
    np.testing.assert_allclose(np.asarray(frozen(x, training=True)),
                               np.asarray(frozen(x, training=False)), rtol=1e-5, atol=1e-6)


@needs_tf
def test_compute_zcodes_in_manifest_order(saved_model, source, test_cfg, tmp_path):
    from src.models.cnn import get_extractor
    from src.models.extractor import compute_zcodes

    model, _ = saved_model
    val = source.split_frame("validation")
    info = compute_zcodes(get_extractor(model), val, test_cfg, tmp_path / "zcodes_validation.npz")
    data = np.load(info["path"], allow_pickle=True)
    assert data["zcodes"].shape == (len(val), 128)
    assert list(data["image_path"]) == val["image_path"].astype(str).tolist()


@needs_tf
def test_predict_split_writes_csv_and_blocks_test(saved_model, source, test_cfg, tmp_path):
    from src.evaluation.predict import predict_split

    _, path = saved_model
    out = predict_split(path, source, test_cfg, split="validation", run_id="t1", out_dir=tmp_path)
    pred = pd.read_csv(out)
    assert list(pred.columns) == PRED_COLUMNS and len(pred) == 22
    with pytest.raises(TestSplitBlocked):
        predict_split(path, source, test_cfg, split="test", run_id="t1", out_dir=tmp_path)
