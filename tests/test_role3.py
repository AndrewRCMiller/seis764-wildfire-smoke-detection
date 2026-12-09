"""Role 3 tests that need no TensorFlow (run from the repo root: python -m pytest tests/test_role3.py).

They check the arithmetic, data handling, metrics and experiment plan. The Keras code paths
(model building, training) must be exercised on a machine with TensorFlow: see the
'Smoke test' section of notebooks/03_cnn_training/cnn_training.ipynb.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models import smoke_cnn
from src.training import batching, diagnostics, metrics, plan

META = Path(__file__).resolve().parents[1] / "data" / "metadata"


# ---- architecture arithmetic -------------------------------------------------------
def test_default_matches_role2_baseline():
    r = smoke_cnn.shape_report()
    assert r["params_total"] == 554_945            # The baseline Keras summary, run v1.2
    assert r["final_map_hw"] == (9, 12)            # 288x384 -> 9x12 after five pools
    assert r["feature_dim"] == 256
    assert r["n_pools"] == 5


@pytest.mark.parametrize("pools,final", [((1, 2, 3, 4), (18, 24)), ((1, 2, 3), (36, 48)), ((), (288, 384))])
def test_fewer_pools_keep_resolution(pools, final):
    assert smoke_cnn.shape_report({"pool_blocks": pools})["final_map_hw"] == final


def test_avgmax_doubles_features_and_head_params():
    base, both = smoke_cnn.shape_report(), smoke_cnn.shape_report({"global_pool": "avgmax"})
    assert both["feature_dim"] == 512
    assert both["params_head"] == base["params_head"] + 256 * 64


def test_receptive_field_grows_with_pools():
    assert (smoke_cnn.shape_report({"pool_blocks": (1, 2, 3, 4)})["final_receptive_field_px"]
            < smoke_cnn.shape_report()["final_receptive_field_px"])


def test_invalid_settings_rejected():
    with pytest.raises(ValueError):
        smoke_cnn.model_settings({"global_pool": "median"})
    with pytest.raises(ValueError):
        smoke_cnn.model_settings({"pool_blocks": (1, 6)})


# ---- data ordering and weights ------------------------------------------------------
def test_legacy_buffer_is_nearly_sequential_and_global_is_not():
    n = 6000
    legacy = batching.epoch_order(n, "legacy_buffer", np.random.default_rng(0), 1000)
    glob = batching.epoch_order(n, "global", np.random.default_rng(0))
    assert sorted(legacy) == list(range(n)) and sorted(glob) == list(range(n))
    assert np.corrcoef(np.arange(n), legacy)[0, 1] > 0.8     # ~0.87 per image (0.99 per batch mean)
    assert abs(np.corrcoef(np.arange(n), glob)[0, 1]) < 0.1


def test_balanced_sample_weights():
    y = np.array([0] * 90 + [1] * 10)
    w = batching.sample_weights(y, "balanced")
    assert w[y == 1][0] == pytest.approx(5.0) and w[y == 0][0] == pytest.approx(100 / 180)
    assert batching.sample_weights(y, None).sum() == 100
    assert w.sum() == pytest.approx(100)


def test_augmentation_shapes_range_and_flip():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(6, 288, 384, 3), dtype=np.uint8)
    out = batching.augment_batch(x, rng, flip=True, brightness=0.2, contrast=0.2, shift_px=8)
    assert out.shape == x.shape and out.dtype == np.float32 and out.min() >= 0 and out.max() <= 255
    plain = batching.augment_batch(x, rng)                     # no augmentation: exact copy as float
    assert np.array_equal(plain, x.astype(np.float32))
    flipped = batching.augment_batch(x, np.random.default_rng(1), flip=True)
    assert all(np.array_equal(f, o) or np.array_equal(f, o[:, ::-1]) for f, o in zip(flipped, x.astype(np.float32)))


def test_train_batches_epoch_covers_data_once_without_overlap():
    n = 100
    data = batching.SplitData(np.zeros((n, 8, 8, 3), np.uint8), (np.arange(n) % 2).astype(np.float32),
                              pd.DataFrame({"i": range(n)}))
    gen = batching.train_batches(data, np.arange(n), 10, seed=1)
    seen = []
    for _ in range(10):
        xb, yb, wb = next(gen)
        assert xb.shape == (10, 8, 8, 3) and yb.shape == (10, 1) and wb.shape == (10,)
        seen.append(yb.ravel())
    assert sum(len(s) for s in seen) == 100
    with pytest.raises(ValueError):
        next(batching.train_batches(data, np.arange(5), 10, seed=1))


def test_eval_batches_keep_order():
    n = 25
    data = batching.SplitData(np.arange(n, dtype=np.uint8).reshape(n, 1, 1, 1).repeat(3, 3),
                              np.arange(n, dtype=np.float32), pd.DataFrame({"i": range(n)}))
    ys = np.concatenate([yb.ravel() for _, yb in batching.eval_batches(data, 8)])
    assert list(ys) == list(range(n))


# ---- metrics ----------------------------------------------------------------------
def test_chance_model_metrics():
    y = np.array([0, 1] * 50)
    m = metrics.compute_metrics(y, np.full(100, 0.5))
    assert m["loss"] == pytest.approx(np.log(2), abs=1e-6) and m["prob_std"] == 0 and m["roc_auc"] == 0.5


def test_perfect_model_and_threshold():
    y = np.array([0] * 50 + [1] * 50)
    p = np.r_[np.linspace(0.01, 0.4, 50), np.linspace(0.6, 0.99, 50)]
    m = metrics.compute_metrics(y, p)
    assert m["accuracy"] == 1 and m["roc_auc"] == 1 and m["f1"] == 1
    thr, f1 = metrics.best_f1_threshold(y, p)
    assert f1 == 1 and 0.3 < thr < 0.7


def test_matched_prior_subset_hits_requested_fraction():
    y = np.array([0] * 700 + [1] * 700)
    keep = metrics.matched_prior_subset(y, 0.2, seed=0)
    assert y[keep].mean() == pytest.approx(0.2, abs=0.005)
    assert np.array_equal(keep, metrics.matched_prior_subset(y, 0.2, seed=0))


# ---- plan --------------------------------------------------------------------------
def test_every_phase_builds_valid_configs():
    for phase in plan.PHASES:
        runs = plan.phase_runs(phase)
        assert runs
        tags = [t for _, t, _ in runs]
        assert len(tags) == len(set(tags))
        for _, _, cfg in runs:
            smoke_cnn.model_settings({k: cfg[k] for k in plan.MODEL_KEYS})
            assert set(cfg) == set(plan.BASE_CONFIG)


def test_baseline_and_isolation_of_pipeline_change():
    p0 = plan.phase_runs("P0_baseline")[0][2]
    p1 = plan.phase_runs("P1_pipeline")[0][2]
    diff = {k for k in p0 if p0[k] != p1[k]}
    assert diff == {"epoch_order"}                  # P1 changes ONLY the data order
    assert p0["learning_rate"] == 1e-3 and p0["batch_size"] == 32 and p0["dropout_rate"] == 0.3


def test_config_json_roundtrip():
    cfg = plan.make_config(pool_blocks=(1, 2, 3), global_pool="avgmax")
    assert plan.config_from_json(plan.config_to_json(cfg)) == cfg
    with pytest.raises(KeyError):
        plan.make_config(learning_rte=1e-3)


# ---- real project metadata ----------------------------------------------------------
@pytest.mark.skipif(not (META / "cnn_dataset.csv").is_file(), reason="metadata not present")
def test_manifests_are_subsets_of_train_split():
    df = batching.load_metadata(META)
    train = df[df["_split"] == "train"].reset_index(drop=True)
    assert len(train) == 6387
    for name in batching.MANIFESTS:
        idx = batching.manifest_indices(train, META, name)
        assert len(set(idx)) == len(idx)
    bal = batching.manifest_indices(train, META, "balanced_50_50")
    assert train.iloc[bal]["_label"].mean() == 0.5
    assert train.iloc[batching.manifest_indices(train, META, "imbalanced_90_10")]["_label"].mean() == pytest.approx(0.1, abs=0.001)


@pytest.mark.skipif(not (META / "cnn_dataset.csv").is_file(), reason="metadata not present")
def test_legacy_shuffle_sweeps_through_the_data():
    train = batching.load_metadata(META).query("_split == 'train'").reset_index(drop=True)
    legacy = diagnostics.simulate_batch_composition(train, "legacy_buffer")
    fixed = diagnostics.simulate_batch_composition(train, "global")
    assert legacy["corr_batch_vs_source"] > 0.95 and abs(fixed["corr_batch_vs_source"]) < 0.15
    assert legacy["sequences_in_first_20_batches"] < 0.4 * legacy["total_sequences"]
    assert fixed["sequences_in_first_20_batches"] == fixed["total_sequences"]
    assert diagnostics.label_balance_by_sequence(train).between(0.3, 0.6).all()
