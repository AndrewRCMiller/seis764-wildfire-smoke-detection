"""tf.data input pipelines for the Role 2 CNN.

TEMPORARY UNTIL ROLE 1 DELIVERS: Role 1 owns the official loading pipeline.
This fallback mirrors the team's agreed preprocessing so Role 2 can build and
test the model now. When Role 1's pipeline is ready, set
``data.use_role1_pipeline: "module:function"`` in the config.

Key ideas (course CNN-2 p.16, NN-6 p.9 — rule C7):
* TRAINING stream: shuffled. The manifest is sorted by fire and time, so an
  unshuffled stream would feed the network one fire at a time, all
  no-smoke frames first. Keras ignores ``fit(shuffle=True)`` for tf.data
  datasets, so shuffling has to happen here.
* EVALUATION streams: never shuffled, so prediction number i belongs to
  manifest row i (needed for the predictions file Role 6 uses).

Preprocessing happens in two stages so optional caching stays small:
  A) read JPEG -> optional crop -> resize (pad/crop/stretch) -> uint8
  B) scale to the configured pixel range (e.g. 0-1) -> float32
Resizing happens here, never by changing the model's input layer (CNN-3 p.27).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import logging
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import tensorflow as tf

from src.training.data_access import CleanDataSource, subsample_events

AUTOTUNE = tf.data.AUTOTUNE
log = logging.getLogger("role2.data")


# ---------------------------------------------------------------------------
# One image
# ---------------------------------------------------------------------------
def decode_resize_uint8(path: tf.Tensor, data_cfg: Mapping[str, Any]) -> tf.Tensor:
    """Stage A: file path -> resized uint8 image of shape (H, W, 3)."""
    height, width = int(data_cfg["input_height"]), int(data_cfg["input_width"])
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)  # uint8
    img.set_shape([None, None, 3])
    top, bottom = int(data_cfg.get("crop_top_px") or 0), int(data_cfg.get("crop_bottom_px") or 0)
    if top or bottom:
        # Remove burned-in text bands if the team decides they exist (course CNN-1 p.26).
        rows = tf.shape(img)[0]
        img = img[top:rows - bottom, :, :]
    img = tf.cast(img, tf.float32)
    mode = data_cfg.get("resize_mode", "pad")
    if mode == "pad":
        # Shrink to fit inside HxW, keep the aspect ratio, pad the rest with zeros.
        img = tf.image.resize_with_pad(img, height, width)
    elif mode == "crop":
        # Scale so the image covers HxW, then cut the centre (edges are lost).
        size = tf.cast(tf.shape(img)[:2], tf.float32)
        scale = tf.maximum(height / size[0], width / size[1])
        new_size = tf.cast(tf.math.ceil(size * scale), tf.int32)
        img = tf.image.resize(img, new_size)
        img = tf.image.resize_with_crop_or_pad(img, height, width)
    else:  # "stretch": distorts shapes when the aspect ratio differs
        img = tf.image.resize(img, [height, width])
    img = tf.clip_by_value(tf.round(img), 0.0, 255.0)
    return tf.cast(img, tf.uint8)


def scale_pixels(img: tf.Tensor, data_cfg: Mapping[str, Any]) -> tf.Tensor:
    """Stage B: uint8 -> float32 in ``pixel_range`` (or raw 0-255 if null)."""
    height, width = int(data_cfg["input_height"]), int(data_cfg["input_width"])
    out = tf.cast(img, tf.float32)
    pixel_range = data_cfg.get("pixel_range")
    if pixel_range is not None:
        low, high = float(pixel_range[0]), float(pixel_range[1])
        out = out / 255.0 * (high - low) + low
    return tf.ensure_shape(out, [height, width, 3])


def preprocess_path(path: str, cfg: Mapping[str, Any]) -> tf.Tensor:
    """One image path -> the exact tensor the model sees (stages A + B)."""
    return scale_pixels(decode_resize_uint8(tf.constant(str(path)), cfg["data"]), cfg["data"])


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
def _cache_file(data_cfg: Mapping[str, Any], name: str) -> str:
    """A disk-cache file name that changes whenever the preprocessing changes."""
    keys = ("input_height", "input_width", "resize_mode", "crop_top_px", "crop_bottom_px")
    tag = hashlib.sha256(json.dumps({k: data_cfg.get(k) for k in keys},
                                    sort_keys=True).encode()).hexdigest()[:8]
    folder = Path(str(data_cfg.get("cache_dir") or "tf_cache")).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder / f"{name}_{tag}")


def make_dataset(df: pd.DataFrame, cfg: Mapping[str, Any], *, training: bool,
                 seed: int | None = None, include_paths: bool = False,
                 cache_name: str | None = None) -> tf.data.Dataset:
    """Build a batched dataset of ``(image, label)`` (or ``(image, label, path)``).

    Args:
        df: Rows to use, with ``abs_path`` and ``smoke_label`` columns.
        training: True = shuffled training stream; False = fixed manifest order.
        seed: Shuffle seed (recorded in the run's config).
        include_paths: Also yield each image's path (used by tests and tools).
        cache_name: Name for the disk cache file when ``data.cache`` is disk.
    """
    if df.empty:
        raise ValueError("No rows to build a dataset from.")
    data_cfg, batch_size = cfg["data"], int(cfg["training"]["batch_size"])
    if training:
        # Break the time-sorted manifest order once (cheap: only paths move).
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    paths = df["abs_path"].astype(str).to_numpy()
    labels = df["smoke_label"].astype("float32").to_numpy().reshape(-1, 1)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    cache = str(data_cfg.get("cache") or "none").lower()
    if training and cache == "none":
        # Re-shuffle the whole list every epoch (buffer = all rows, so a true shuffle).
        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(lambda p, y: (decode_resize_uint8(p, data_cfg), y, p), num_parallel_calls=AUTOTUNE)
    if cache == "memory":
        ds = ds.cache()
    elif cache == "disk":
        ds = ds.cache(_cache_file(data_cfg, cache_name or ("train" if training else "eval")))
    if training and cache != "none":
        # Cached images are big, so shuffle with a bounded buffer after the cache.
        buffer = min(len(df), int(data_cfg.get("shuffle_buffer_after_cache", 2048)))
        ds = ds.shuffle(buffer, seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(lambda img, y, p: (scale_pixels(img, data_cfg), y, p), num_parallel_calls=AUTOTUNE)
    if training and data_cfg.get("augment"):
        # Role 1's decision; training stream only. Flip only (brightness changes
        # could add lighting cues that look like haze).
        ds = ds.map(lambda img, y, p: (tf.image.random_flip_left_right(img, seed=seed), y, p),
                    num_parallel_calls=AUTOTUNE)
    if not include_paths:
        ds = ds.map(lambda img, y, p: (img, y), num_parallel_calls=AUTOTUNE)
    # Dropping the last partial training batch avoids a tiny batch hitting
    # BatchNorm (course CNN-2 p.25); evaluation keeps every image.
    ds = ds.batch(batch_size, drop_remainder=training and len(df) >= batch_size)
    return ds.prefetch(AUTOTUNE)


def make_eval_dataset(df: pd.DataFrame, cfg: Mapping[str, Any], include_paths: bool = False,
                      cache_name: str | None = None) -> tf.data.Dataset:
    """Unshuffled dataset in manifest order (predictions line up with rows)."""
    return make_dataset(df, cfg, training=False, include_paths=include_paths,
                        cache_name=cache_name)


def images_only(ds: tf.data.Dataset) -> tf.data.Dataset:
    """Drop labels (and paths) so ``predict()`` sees images only."""
    return ds.map(lambda *items: items[0])


def make_datasets(source: CleanDataSource, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Training, training-for-evaluation and validation datasets.

    Returns a dict with tf.data datasets under ``train``, ``train_eval`` and
    ``validation`` and the matching DataFrames under ``frames``.
    """
    data_cfg = cfg["data"]
    if data_cfg.get("use_role1_pipeline"):
        return load_role1_pipeline(str(data_cfg["use_role1_pipeline"]), source, cfg)
    seed = int(cfg.get("seed", 42))
    train_df = source.split_frame(data_cfg["train_split"])
    val_df = source.split_frame(data_cfg["val_split"])
    max_events = data_cfg.get("max_events_per_split")
    if max_events:
        train_df = subsample_events(train_df, max_events, seed).reset_index(drop=True)
        val_df = subsample_events(val_df, max_events, seed).reset_index(drop=True)
        log.info("Quick run: kept %s whole events per split (%d train / %d validation images).",
                 max_events, len(train_df), len(val_df))
    log.info("Using the TEMPORARY Role 2 loader (until Role 1's pipeline is plugged in).")
    return {
        "train": make_dataset(train_df, cfg, training=True, seed=seed, cache_name="train"),
        "train_eval": make_eval_dataset(train_df, cfg, cache_name="train_eval"),
        "validation": make_eval_dataset(val_df, cfg, cache_name="validation"),
        "frames": {"train": train_df, "validation": val_df},
    }


def load_role1_pipeline(spec: str, source: CleanDataSource, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Adapter for Role 1's pipeline, given as ``"package.module:function"``.

    Contract (agree it with Role 1): ``function(source, cfg)`` returns a dict
    with batched ``train`` (shuffled) and ``validation`` (unshuffled, in the
    order of ``source.split_frame(val_split)``) datasets of ``(image, label)``.
    """
    module_name, _, func_name = spec.partition(":")
    if not func_name:
        raise ValueError("use_role1_pipeline must look like 'package.module:function'.")
    function = getattr(importlib.import_module(module_name), func_name)
    result = dict(function(source, cfg))
    for key in ("train", "validation"):
        if key not in result:
            raise ValueError(f"Role 1's pipeline did not return a '{key}' dataset.")
    data_cfg = cfg["data"]
    result.setdefault("train_eval", None)
    result.setdefault("frames", {"train": source.split_frame(data_cfg["train_split"]),
                                 "validation": source.split_frame(data_cfg["val_split"])})
    log.warning("Using Role 1's pipeline: predictions assume its validation order matches "
                "the manifest order; predict.py checks the row count.")
    return result
