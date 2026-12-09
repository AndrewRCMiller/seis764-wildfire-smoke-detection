"""Role 3 configurable smoke CNN.

This is the Role 2 network (notebooks/02_cnn_architecture, run v1.2) with the
knobs Role 3 needs for tuning. ``DEFAULT_MODEL`` reproduces that architecture
exactly: 5 x [Conv3x3 -> BN -> ReLU -> MaxPool], filters 32/64/128/128/256,
global average pooling, Dropout(0.3), Dense(64), Dense(1, sigmoid),
554,945 parameters, input 288 x 384 x 3 with raw 0-255 pixels (the model divides
by 255 itself, so Roles 5 and 6 never rescale).

What can be changed (each is one key in the model config dict):

    conv_filters     filters per block (one entry per block)
    convs_per_block  1 (baseline) or 2 convolutions before each pool
    pool_blocks      1-based block numbers that END with a MaxPool. Baseline = (1,2,3,4,5).
                     (1,2,3,4) drops the last pool, (1,2,3) drops the last two.
    global_pool      "avg" (baseline) | "max" | "avgmax" (concatenation of both)
    dense_units      int, tuple of ints, or None (no hidden dense layer)
    dropout_rate     dropout applied to the feature vector
    use_batchnorm    Conv -> BN -> ReLU (True) or Conv -> ReLU (False)
    l2               L2 weight penalty on conv and dense kernels (0 = off)

Layer names match the baseline's (``block{i}_conv``, ``block{i}_bn``, ``block{i}_relu``,
``block{i}_pool``, ``feature_vector``, ``head_dropout``, ``head_dense``,
``smoke_probability``) so the baseline's helper code and Role 5's loading code still work.
When ``convs_per_block`` is 2 the second layers are ``block{i}_conv2`` etc.

The pure-Python helper ``shape_report`` works without TensorFlow.
"""
from __future__ import annotations

from typing import Any, Mapping

DEFAULT_MODEL: dict[str, Any] = {
    "input_shape": (288, 384, 3),          # (height, width, channels)
    "conv_filters": (32, 64, 128, 128, 256),
    "convs_per_block": 1,
    "kernel_size": 3,
    "pool_blocks": (1, 2, 3, 4, 5),
    "global_pool": "avg",
    "dense_units": 64,
    "dropout_rate": 0.3,
    "use_batchnorm": True,
    "l2": 0.0,
}

FEATURE_LAYER = "feature_vector"
OUTPUT_LAYER = "smoke_probability"
VALID_GLOBAL_POOLS = ("avg", "max", "avgmax")


def model_settings(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Defaults + overrides, with types normalised and values validated."""
    m = dict(DEFAULT_MODEL)
    for key, value in (overrides or {}).items():
        if key in m:
            m[key] = value
    m["input_shape"] = tuple(int(v) for v in m["input_shape"])
    m["conv_filters"] = tuple(int(f) for f in m["conv_filters"])
    m["pool_blocks"] = tuple(sorted(int(b) for b in m["pool_blocks"]))
    du = m["dense_units"]
    if du is None:
        m["dense_units"] = ()
    elif isinstance(du, (int, float)):
        m["dense_units"] = (int(du),) if int(du) > 0 else ()
    else:
        m["dense_units"] = tuple(int(u) for u in du)
    if m["global_pool"] not in VALID_GLOBAL_POOLS:
        raise ValueError(f"global_pool must be one of {VALID_GLOBAL_POOLS}, got {m['global_pool']!r}")
    n_blocks = len(m["conv_filters"])
    if any(b < 1 or b > n_blocks for b in m["pool_blocks"]):
        raise ValueError(f"pool_blocks {m['pool_blocks']} must lie in 1..{n_blocks}")
    if m["convs_per_block"] < 1:
        raise ValueError("convs_per_block must be >= 1")
    return m


# ---------------------------------------------------------------------------
# Pure-Python shape / parameter / receptive-field arithmetic (no TensorFlow)
# ---------------------------------------------------------------------------
def shape_report(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Describe the network without building it.

    Returns per-block feature-map sizes, the final map size, the feature-vector
    length, parameter counts, the receptive field (in input pixels) of the last
    convolution, and approximate multiply-accumulates per image (a speed proxy).
    """
    m = model_settings(overrides)
    h, w, c = m["input_shape"]
    k = m["kernel_size"]
    rf, jump = 1, 1                      # receptive field and step between neighbouring outputs
    conv_params = bn_params = macs = 0
    blocks = []
    for i, filters in enumerate(m["conv_filters"], start=1):
        for _ in range(m["convs_per_block"]):
            conv_params += (k * k * c + 1) * filters
            macs += h * w * k * k * c * filters
            if m["use_batchnorm"]:
                bn_params += 4 * filters           # gamma, beta, moving mean, moving variance
            rf += (k - 1) * jump
            c = filters
        pooled = i in m["pool_blocks"]
        if pooled:
            h, w = h // 2, w // 2
            rf += jump                              # 2x2 window adds (2-1) * jump
            jump *= 2
        blocks.append({"block": i, "filters": filters, "pooled": pooled,
                       "map_hw": (h, w), "receptive_field_px": rf})
    feature_dim = c * (2 if m["global_pool"] == "avgmax" else 1)
    head, prev = 0, feature_dim
    for units in m["dense_units"]:
        head += (prev + 1) * units
        prev = units
    head += prev + 1
    return {
        "blocks": blocks,
        "final_map_hw": (h, w),
        "final_receptive_field_px": rf,
        "feature_dim": feature_dim,
        "params_total": conv_params + bn_params + head,
        "params_conv": conv_params,
        "params_batchnorm": bn_params,
        "params_head": head,
        "approx_macs_per_image": macs,
        "n_pools": len(m["pool_blocks"]),
    }


def describe(overrides: Mapping[str, Any] | None = None) -> str:
    """One-line human summary, handy for logs and report tables."""
    m = model_settings(overrides)
    r = shape_report(m)
    fh, fw = r["final_map_hw"]
    return (f"{len(m['conv_filters'])} blocks x {m['convs_per_block']} conv, {r['n_pools']} pools "
            f"(final map {fh}x{fw}), {m['global_pool']}-pool -> {r['feature_dim']} features, "
            f"dense {list(m['dense_units'])}, dropout {m['dropout_rate']}, "
            f"BN {m['use_batchnorm']}, {r['params_total']:,} params")


# ---------------------------------------------------------------------------
# Keras model building
# ---------------------------------------------------------------------------
def build_smoke_cnn(overrides: Mapping[str, Any] | None = None, name: str = "custom_smoke_cnn"):
    """Build the (uncompiled) single-image smoke CNN. Input: raw pixels 0-255."""
    import keras
    from keras import layers, regularizers

    m = model_settings(overrides)
    reg = regularizers.l2(m["l2"]) if m["l2"] and m["l2"] > 0 else None

    inputs = keras.Input(shape=m["input_shape"], name="image")
    x = layers.Rescaling(1.0 / 255, name="rescale")(inputs)

    for i, filters in enumerate(m["conv_filters"], start=1):
        for j in range(1, m["convs_per_block"] + 1):
            suffix = "" if j == 1 else str(j)
            x = layers.Conv2D(filters, m["kernel_size"], padding="same",
                              kernel_regularizer=reg, name=f"block{i}_conv{suffix}")(x)
            if m["use_batchnorm"]:
                x = layers.BatchNormalization(name=f"block{i}_bn{suffix}")(x)
            x = layers.Activation("relu", name=f"block{i}_relu{suffix}")(x)
        if i in m["pool_blocks"]:
            x = layers.MaxPooling2D(2, name=f"block{i}_pool")(x)

    if m["global_pool"] == "avg":
        x = layers.GlobalAveragePooling2D(name=FEATURE_LAYER)(x)
    elif m["global_pool"] == "max":
        x = layers.GlobalMaxPooling2D(name=FEATURE_LAYER)(x)
    else:  # avgmax
        avg = layers.GlobalAveragePooling2D(name="global_avg")(x)
        mx = layers.GlobalMaxPooling2D(name="global_max")(x)
        x = layers.Concatenate(name=FEATURE_LAYER)([avg, mx])

    x = layers.Dropout(m["dropout_rate"], name="head_dropout")(x)
    for k, units in enumerate(m["dense_units"], start=1):
        suffix = "" if k == 1 else str(k)
        x = layers.Dense(units, activation="relu", kernel_regularizer=reg, name=f"head_dense{suffix}")(x)
    outputs = layers.Dense(1, activation="sigmoid", name=OUTPUT_LAYER)(x)
    return keras.Model(inputs, outputs, name=name)


def build_feature_extractor(model):
    """Image -> feature vector (everything before the classifier head). Same as the baseline."""
    import keras
    return keras.Model(model.input, model.get_layer(FEATURE_LAYER).output,
                       name=f"{model.name}_feature_extractor")
