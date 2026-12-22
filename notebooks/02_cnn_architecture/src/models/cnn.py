"""The Role 2 custom CNN, built from scratch (no pretrained weights).

Two models are built from one recipe:

* ``smoke_feature_extractor``: image -> 128-number Z-code (the "visual
  embedding"). This is the part Role 5 reuses in the CNN-LSTM.
* ``smoke_cnn``: the extractor plus a small dense head -> P(smoke).

scikit-learn analogy: the extractor is like a fitted transformer (think PCA)
whose ``transform()`` output feeds a classifier; here both are learned
together in one training run (course CNN-1 p.4).

Course rules applied (Dr. Lai, SEIS 764):
  C1  Conv -> BatchNorm -> ReLU                            CNN-2 pp.21-25
  C2  more filters as feature maps shrink                  CNN-2 p.13
  C3  two convolutions before each pooling layer           CNN-2 p.6
  C4  global average pooling instead of Flatten            CNN-2 p.34
  C5  narrowing dense head with optional dropout           CNN-2 pp.10, 13
  C6  functional API + named layers for Z-code extraction  NN-4 pp.11-12, CNN-4 p.5
  C13 one sigmoid output + binary cross-entropy            NN-3 pp.21, 26-28
  C19 Z-code taken after pooling (robust input for an RNN) CNN-4 p.11
  C20 Conv, BN and ReLU kept as SEPARATE layers            CNN-4 p.7

``expected_param_count`` is plain Python, so it works without Keras.
"""
from __future__ import annotations

from typing import Any, Mapping

try:  # Keras is optional at import time so the pure-Python helpers still work.
    import keras
    from keras import layers

    KERAS_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the machine
    keras = None  # type: ignore[assignment]
    layers = None  # type: ignore[assignment]
    KERAS_AVAILABLE = False

EXTRACTOR_NAME = "smoke_feature_extractor"
MODEL_NAME = "smoke_cnn"
EXTRACTOR_INPUT_NAME = "frame"   # one camera frame (Role 5 feeds five of them)
MODEL_INPUT_NAME = "image"
ZCODE_LAYER = "z_code"
OUTPUT_LAYER = "p_smoke"


def _require_keras() -> None:
    if not KERAS_AVAILABLE:
        raise ImportError("This step needs TensorFlow and Keras. Install them with: "
                          "pip install -r requirements-role2.txt (Colab already has them).")


def model_settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Model settings with defaults filled in (so old configs still work)."""
    m = dict(cfg.get("model", {}))
    m.setdefault("block_filters", [16, 32, 64, 128])
    m.setdefault("convs_per_block", 2)
    m.setdefault("kernel_size", 3)
    m.setdefault("use_batchnorm", True)
    m.setdefault("global_pool", "avg")
    m.setdefault("dense_units", [64])
    m.setdefault("dropout_rate", 0.0)
    m.setdefault("include_rescaling", False)
    return m


def input_shape_from_cfg(cfg: Mapping[str, Any]) -> tuple[int, int, int]:
    d = cfg["data"]
    return int(d["input_height"]), int(d["input_width"]), int(d.get("channels", 3))


# ---------------------------------------------------------------------------
# Parameter arithmetic (course CNN-2 p.43): no Keras needed
# ---------------------------------------------------------------------------
def expected_param_count(cfg: Mapping[str, Any]) -> dict[str, int]:
    """Count parameters by hand from the config, layer by layer.

    Conv layer:   (k * k * channels_in + 1) * filters     (+1 is the bias)
    BatchNorm:    4 * channels  (gamma, beta trainable; moving mean and
                  moving variance NOT trainable — they are running averages)
    Dense layer:  (inputs + 1) * units
    Pooling, ReLU, Dropout: 0

    The default config (224x224x3, filters 16/32/64/128, two convs per block,
    BN, GAP, Dense 64, Dense 1) gives 303,761 total, 302,801 trainable and
    960 non-trainable. Tests compare this with Keras's own count.
    """
    m = model_settings(cfg)
    height, width, channels_in = input_shape_from_cfg(cfg)
    k = int(m["kernel_size"])
    conv_params = bn_trainable = bn_non_trainable = 0
    for filters in m["block_filters"]:
        for _ in range(int(m["convs_per_block"])):
            conv_params += (k * k * channels_in + 1) * int(filters)
            if m["use_batchnorm"]:
                bn_trainable += 2 * int(filters)
                bn_non_trainable += 2 * int(filters)
            channels_in = int(filters)
        # MaxPooling2D(2) with 'valid' padding: size // 2 (rounded down)
        height, width = height // 2, width // 2
    zcode_dim = channels_in if m["global_pool"] == "avg" else height * width * channels_in

    head = 0
    previous = zcode_dim
    for units in m["dense_units"]:
        head += (previous + 1) * int(units)
        previous = int(units)
    head += previous + 1  # final Dense(1, sigmoid)

    extractor_trainable = conv_params + bn_trainable
    extractor_total = extractor_trainable + bn_non_trainable
    return {
        "conv": conv_params,
        "batchnorm": bn_trainable + bn_non_trainable,
        "extractor_total": extractor_total,
        "extractor_trainable": extractor_trainable,
        "extractor_non_trainable": bn_non_trainable,
        "head": head,
        "total": extractor_total + head,
        "trainable": extractor_trainable + head,
        "non_trainable": bn_non_trainable,
        "zcode_dim": zcode_dim,
        "final_map_height": height,
        "final_map_width": width,
    }


# ---------------------------------------------------------------------------
# Model building
# ---------------------------------------------------------------------------
def build_feature_extractor(cfg: Mapping[str, Any]) -> "keras.Model":
    """Image -> Z-code. Call this function twice to get two SEPARATE copies.

    Calling the same extractor object inside two models makes them share
    weights (training one changes the other). Role 5 should either call this
    function (weights option 1) or load the saved trained extractor
    (options 2 and 3) — see docs/role2/FEATURE_EXTRACTOR_CONTRACT.md.
    """
    _require_keras()
    m = model_settings(cfg)
    inputs = keras.Input(shape=input_shape_from_cfg(cfg), name=EXTRACTOR_INPUT_NAME)
    x = inputs
    if m["include_rescaling"]:
        # Only when the data pipeline delivers raw 0-255 pixels (config forbids scaling twice).
        x = layers.Rescaling(1.0 / 255.0, name="rescale")(x)
    for i, filters in enumerate(m["block_filters"], start=1):
        for j in range(1, int(m["convs_per_block"]) + 1):
            # Course CNN-4 p.7 (C20): no activation inside Conv2D, so the raw
            # (pre-ReLU) feature map stays available as its own named layer.
            x = layers.Conv2D(int(filters), int(m["kernel_size"]), padding="same",
                              name=f"b{i}_conv{j}")(x)
            if m["use_batchnorm"]:
                # Course CNN-2 p.21 (C1): batch normalization BEFORE the activation.
                x = layers.BatchNormalization(name=f"b{i}_bn{j}")(x)
            x = layers.Activation("relu", name=f"b{i}_relu{j}")(x)
        # Course CNN-2 p.6 (C3): pool only after several conv layers.
        x = layers.MaxPooling2D(pool_size=2, name=f"b{i}_pool")(x)
    if m["global_pool"] == "avg":
        # Course CNN-2 p.34 (C4) and CNN-4 p.11 (C19): one number per filter.
        z = layers.GlobalAveragePooling2D(name=ZCODE_LAYER)(x)
    else:  # comparison experiments only: keeps position information, many more weights
        z = layers.Flatten(name=ZCODE_LAYER)(x)
    return keras.Model(inputs, z, name=EXTRACTOR_NAME)


def build_cnn(cfg: Mapping[str, Any], extractor: "keras.Model | None" = None) -> "keras.Model":
    """Extractor + dense head -> one sigmoid output, P(smoke)."""
    _require_keras()
    m = model_settings(cfg)
    extractor = extractor if extractor is not None else build_feature_extractor(cfg)
    inputs = keras.Input(shape=input_shape_from_cfg(cfg), name=MODEL_INPUT_NAME)
    z = extractor(inputs)
    # Course CNN-2 p.10 (C5): dropout in the dense part may reduce overfitting.
    x = layers.Dropout(float(m["dropout_rate"]), name="head_dropout")(z)
    for k, units in enumerate(m["dense_units"], start=1):
        x = layers.Dense(int(units), activation="relu", name=f"head_dense_{k}")(x)
    # Course NN-3 p.21 (C13): one sigmoid neuron = one probability for "smoke" (label 1).
    outputs = layers.Dense(1, activation="sigmoid", name=OUTPUT_LAYER)(x)
    return keras.Model(inputs, outputs, name=MODEL_NAME)


def compile_model(model: "keras.Model", cfg: Mapping[str, Any]) -> "keras.Model":
    """Adam + binary cross-entropy + metrics that suit an imbalanced task.

    ``from_logits=False`` because the output layer already applies a sigmoid;
    applying it twice would quietly train badly.
    The built-in precision and recall use a 0.5 threshold. They are progress
    indicators only — the final threshold is chosen later on validation data.
    """
    _require_keras()
    t = cfg["training"]
    name = str(t.get("optimizer", "adam")).lower()
    lr = float(t["learning_rate"])
    if name == "adam":
        optimizer = keras.optimizers.Adam(learning_rate=lr)
    elif name == "sgd":
        optimizer = keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    else:
        raise ValueError(f"Unsupported optimizer '{name}' (use adam or sgd).")
    model.compile(
        optimizer=optimizer,
        loss=keras.losses.BinaryCrossentropy(from_logits=False),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
            keras.metrics.AUC(curve="ROC", name="roc_auc"),
        ],
    )
    return model


def build_and_compile(cfg: Mapping[str, Any]) -> tuple["keras.Model", "keras.Model"]:
    """Return ``(compiled_model, extractor)`` built from the config."""
    extractor = build_feature_extractor(cfg)
    model = compile_model(build_cnn(cfg, extractor), cfg)
    return model, extractor


# ---------------------------------------------------------------------------
# Inspection helpers
# ---------------------------------------------------------------------------
def get_extractor(model: "keras.Model") -> "keras.Model":
    """The nested feature extractor inside a full model (or the extractor itself)."""
    if model.name == EXTRACTOR_NAME:
        return model
    return model.get_layer(EXTRACTOR_NAME)


def count_weights(model: "keras.Model") -> dict[str, int]:
    """Trainable vs. non-trainable parameter counts (course NN-3 p.3)."""
    import numpy as np

    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    non_trainable = int(sum(np.prod(w.shape) for w in model.non_trainable_weights))
    return {"total": trainable + non_trainable, "trainable": trainable,
            "non_trainable": non_trainable}


def make_activation_model(model: "keras.Model", layer_names: list[str]) -> "keras.Model":
    """Model that returns the outputs of chosen extractor layers (Z-codes).

    Same idea as the course's ``Model(inputs=..., outputs=get_layer(name).output)``
    (NN-4 p.12, CNN-4 p.5); ``predict()`` on it returns those activations.
    """
    _require_keras()
    extractor = get_extractor(model)
    outputs = [extractor.get_layer(name).output for name in layer_names]
    return keras.Model(extractor.inputs, outputs, name="activation_model")
