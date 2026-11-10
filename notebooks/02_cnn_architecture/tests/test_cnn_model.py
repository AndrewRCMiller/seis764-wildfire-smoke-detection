"""Architecture tests (master prompt Section 10, test_cnn_model.py).

The parameter arithmetic and config checks run without TensorFlow; the rest
are skipped automatically when TensorFlow/Keras are not installed.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from conftest import needs_tf
from src.models import cnn
from src.training import config as config_mod


def default_cfg() -> dict:
    return copy.deepcopy(config_mod.load_config())


# --- No TensorFlow needed -----------------------------------------------------------
def test_expected_param_count_matches_hand_calculation():
    counts = cnn.expected_param_count(default_cfg())
    assert counts["total"] == 303_761
    assert counts["trainable"] == 302_801
    assert counts["non_trainable"] == 960          # BatchNorm moving mean + variance
    assert counts["extractor_total"] == 295_440
    assert counts["head"] == 8_321
    assert counts["zcode_dim"] == 128
    assert (counts["final_map_height"], counts["final_map_width"]) == (14, 14)


def test_param_count_variants():
    no_bn = default_cfg()
    no_bn["model"]["use_batchnorm"] = False
    assert cnn.expected_param_count(no_bn)["total"] == 301_841
    flat = default_cfg()
    flat["model"]["global_pool"] = "flatten"   # 14 x 14 x 128 = 25,088 inputs to the dense layer
    assert cnn.expected_param_count(flat)["zcode_dim"] == 25_088
    assert cnn.expected_param_count(flat)["total"] == 1_901_201


def test_batchnorm_small_batch_warning():
    cfg = default_cfg()
    cfg["training"]["batch_size"] = 4
    with pytest.warns(UserWarning, match="CNN-2 p.25"):
        config_mod.validate_config(cfg)


def test_double_scaling_is_rejected():
    cfg = default_cfg()
    cfg["model"]["include_rescaling"] = True   # pixel_range is also set
    with pytest.raises(config_mod.ConfigError, match="scaled twice"):
        config_mod.validate_config(cfg)


def test_no_scaling_is_rejected():
    cfg = default_cfg()
    cfg["data"]["pixel_range"] = None
    with pytest.raises(config_mod.ConfigError, match="never be scaled"):
        config_mod.validate_config(cfg)


def test_accuracy_monitor_and_test_split_are_rejected():
    cfg = default_cfg()
    cfg["training"]["checkpoint_monitor"] = "val_accuracy"
    with pytest.raises(config_mod.ConfigError, match="accuracy"):
        config_mod.validate_config(cfg)
    cfg = default_cfg()
    cfg["data"]["val_split"] = "test"
    with pytest.raises(config_mod.ConfigError, match="test split"):
        config_mod.validate_config(cfg)


def test_override_parsing_and_unknown_keys():
    cfg = config_mod.load_config(overrides=["training.learning_rate=0.0005",
                                            "model.block_filters=[8, 16]"])
    assert cfg["training"]["learning_rate"] == 0.0005
    assert cfg["model"]["block_filters"] == [8, 16]
    with pytest.raises(config_mod.ConfigError, match="Unknown config key"):
        config_mod.load_config(overrides=["training.learnin_rate=0.1"])


# --- Keras needed -------------------------------------------------------------------
@pytest.fixture
def small_model(test_cfg):
    model, extractor = cnn.build_and_compile(test_cfg)
    return model, extractor


@needs_tf
def test_output_shape_and_range(small_model):
    model, _ = small_model
    x = np.random.default_rng(0).uniform(0, 1, (4, 64, 64, 3)).astype("float32")
    p = model.predict(x, verbose=0)
    assert p.shape == (4, 1)
    assert (p >= 0).all() and (p <= 1).all()


@needs_tf
def test_keras_param_count_matches_expected(test_cfg):
    for cfg in (test_cfg, default_cfg()):        # 64x64 test model and the 224x224 default
        model = cnn.build_cnn(cfg)
        expected = cnn.expected_param_count(cfg)
        counts = cnn.count_weights(model)
        assert model.count_params() == expected["total"]
        assert counts["trainable"] == expected["trainable"]
        assert counts["non_trainable"] == expected["non_trainable"]


@needs_tf
@pytest.mark.parametrize("batch", [1, 8])
def test_forward_pass_batch_sizes(small_model, batch):
    model, _ = small_model
    out = model(np.zeros((batch, 64, 64, 3), dtype="float32"), training=False)
    assert tuple(out.shape) == (batch, 1)


@needs_tf
def test_layer_names_and_separate_conv_bn_relu(small_model):
    model, extractor = small_model
    names = {layer.name for layer in extractor.layers}
    for i in range(1, 5):
        for j in (1, 2):
            assert {f"b{i}_conv{j}", f"b{i}_bn{j}", f"b{i}_relu{j}"} <= names
        assert f"b{i}_pool" in names
    assert cnn.ZCODE_LAYER in names
    for i in range(1, 5):  # course CNN-4 p.7: no ReLU hidden inside Conv2D
        assert extractor.get_layer(f"b{i}_conv1").activation.__name__ == "linear"
    assert {"head_dropout", "head_dense_1", cnn.OUTPUT_LAYER, cnn.EXTRACTOR_NAME} <= {l.name for l in model.layers}
    z = extractor(np.zeros((2, 64, 64, 3), dtype="float32"), training=False)
    assert tuple(z.shape) == (2, 128)


@needs_tf
def test_initial_loss_near_ln2(small_model):
    """With random weights the model is roughly 50/50 unsure, so BCE ~ ln 2 = 0.693.

    Not exactly 0.693: random initial weights give small non-zero logits.
    A value far outside 0.45-0.95 points to a label, activation or
    from_logits mistake.
    """
    model, _ = small_model
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, (32, 64, 64, 3)).astype("float32")
    y = np.array([0, 1] * 16, dtype="float32").reshape(-1, 1)
    loss = model.evaluate(x, y, verbose=0, return_dict=True)["loss"]
    assert 0.45 < loss < 0.95, f"initial loss {loss:.3f} far from ln 2 = {math.log(2):.3f}"


@needs_tf
def test_predictions_are_deterministic_in_inference_mode(small_model):
    model, _ = small_model
    x = np.random.default_rng(2).uniform(0, 1, (4, 64, 64, 3)).astype("float32")
    first, second = model.predict(x, verbose=0), model.predict(x, verbose=0)
    np.testing.assert_allclose(first, second)
    np.testing.assert_allclose(np.asarray(model(x, training=False)), first, rtol=1e-5, atol=1e-6)


@needs_tf
def test_save_and_reload_give_identical_predictions(small_model, tmp_path):
    import keras

    model, _ = small_model
    x = np.random.default_rng(3).uniform(0, 1, (4, 64, 64, 3)).astype("float32")
    path = tmp_path / "model.keras"
    model.save(path)
    reloaded = keras.models.load_model(path)
    np.testing.assert_allclose(model.predict(x, verbose=0), reloaded.predict(x, verbose=0), rtol=1e-6)


@needs_tf
def test_two_extractor_builds_share_no_variables(test_cfg):
    first, second = cnn.build_feature_extractor(test_cfg), cnn.build_feature_extractor(test_cfg)
    assert {id(v) for v in first.weights}.isdisjoint({id(v) for v in second.weights})
    before = [w.copy() for w in second.get_weights()]
    first.set_weights([w + 1.0 for w in first.get_weights()])
    for a, b in zip(before, second.get_weights()):
        np.testing.assert_array_equal(a, b)
