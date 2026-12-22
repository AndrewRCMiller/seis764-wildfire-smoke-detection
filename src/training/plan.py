"""Role 3 experiment configuration and the phased tuning plan (pure Python, no TensorFlow).

A *config* is one flat dict. ``BASE_CONFIG`` is the starting point; every run in the
plan is ``BASE_CONFIG`` (or the best config found so far) plus a few overrides.

The plan is a staged, one-factor-at-a-time search, not a full grid: a full grid over
architecture x optimiser x learning rate x batch size x dropout would need hundreds of
GPU-hours. After each phase, look at the experiment table, copy the winning settings
into ``best`` and pass that to the next phase (the notebook shows how).

Phases
------
P0  baseline        the baseline v1.2 settings, unchanged (reproduction)
P1  pipeline        same model, only the data order fixed (isolates the shuffle problem),
                    then longer training, then the balanced-manifest base config used from P2 on
P2  architecture    pooling depth, global pooling type, convs per block
P3  optimisation    learning rate, batch size, optimiser, LR schedule
P4  regularisation  dropout (and weight decay)
P5  early_stopping  patience, monitored metric, minimum epochs
P6  imbalance       80/20 and 90/10 data x class weights x augmentation
P7  final           3 seeds of the single best configuration
"""
from __future__ import annotations

import copy
import json
from typing import Any, Iterable, Mapping

MODEL_KEYS = ("input_shape", "conv_filters", "convs_per_block", "kernel_size", "pool_blocks",
              "global_pool", "dense_units", "dropout_rate", "use_batchnorm", "l2")

BASE_CONFIG: dict[str, Any] = {
    # ---- data ------------------------------------------------------------------------
    "train_manifest": "balanced_50_50",   # full | balanced_50_50 | imbalanced_80_20 | imbalanced_90_10
    "epoch_order": "global",              # global (fresh permutation) | legacy_buffer (the baseline pipeline)
    "shuffle_buffer": 1000,               # only used by legacy_buffer
    "batch_size": 32,
    "class_weight": None,                 # None | "balanced"
    "aug_flip": False,
    "aug_brightness": 0.0,
    "aug_contrast": 0.0,
    "aug_shift_px": 0,
    # ---- model (see src/models/smoke_cnn.py) ------------------------------------------
    "input_shape": (288, 384, 3),
    "conv_filters": (32, 64, 128, 128, 256),
    "convs_per_block": 1,
    "kernel_size": 3,
    "pool_blocks": (1, 2, 3, 4, 5),
    "global_pool": "avg",
    "dense_units": 64,
    "dropout_rate": 0.3,
    "use_batchnorm": True,
    "l2": 0.0,
    # ---- optimisation -----------------------------------------------------------------
    "optimizer": "adam",                  # adam | adamw | sgd | rmsprop
    "learning_rate": 1e-3,
    "weight_decay": 0.0,                  # adamw only
    "momentum": 0.9,                      # sgd only
    "lr_schedule": "none",                # none | plateau | cosine
    "clipnorm": None,
    # ---- training loop ----------------------------------------------------------------
    "epochs": 25,
    "monitor": "val_loss",                # val_loss | val_roc_auc | val_pr_auc (checkpoint + early stopping)
    "patience": 8,
    "min_delta": 0.0,
    "start_from_epoch": 0,                # early stopping cannot trigger before this epoch
    "seed": 42,
}

# The baseline v1.2 notebook, exactly: full train split, shuffle(1000) over a list sorted by event,
# 10 epochs, patience 4, no augmentation, class weights off.
BASELINE_CONFIG: dict[str, Any] = {
    **BASE_CONFIG,
    "train_manifest": "full",
    "epoch_order": "legacy_buffer",
    "shuffle_buffer": 1000,
    "epochs": 10,
    "patience": 4,
}

# Selection metric used to compare runs (threshold-free, comparable across prevalences).
SELECTION_METRIC = "val_roc_auc"


def make_config(base: Mapping[str, Any] | None = None, **overrides: Any) -> dict[str, Any]:
    """Copy of ``base`` (default BASE_CONFIG) with overrides applied; unknown keys are rejected."""
    cfg = copy.deepcopy(dict(base if base is not None else BASE_CONFIG))
    unknown = set(overrides) - set(BASE_CONFIG)
    if unknown:
        raise KeyError(f"Unknown config keys: {sorted(unknown)}")
    cfg.update(overrides)
    return cfg


def config_to_json(cfg: Mapping[str, Any]) -> str:
    return json.dumps(cfg, sort_keys=True, default=list)


def config_from_json(text: str) -> dict[str, Any]:
    """Inverse of ``config_to_json`` (lists become tuples again where the model expects them)."""
    cfg = json.loads(text)
    for key in ("input_shape", "conv_filters", "pool_blocks"):
        if key in cfg and cfg[key] is not None:
            cfg[key] = tuple(cfg[key])
    if isinstance(cfg.get("dense_units"), list):
        cfg["dense_units"] = tuple(cfg["dense_units"])
    return cfg


def _runs(phase: str, base: Mapping[str, Any], variants: Iterable[tuple[str, dict[str, Any]]]
          ) -> list[tuple[str, str, dict[str, Any]]]:
    return [(phase, tag, make_config(base, **ov)) for tag, ov in variants]


def phase_runs(phase: str, base: Mapping[str, Any] | None = None) -> list[tuple[str, str, dict[str, Any]]]:
    """Runs for one phase as ``[(phase, tag, config), ...]``.

    ``base`` is the best config so far (default BASE_CONFIG). P0 and P1 ignore it on purpose:
    they define the reproduction and the data-order comparison.
    """
    b = dict(base if base is not None else BASE_CONFIG)
    if phase == "P0_baseline":
        return [(phase, "baseline_v1_2", copy.deepcopy(BASELINE_CONFIG))]
    if phase == "P1_pipeline":
        fixed = make_config(BASELINE_CONFIG, epoch_order="global")
        longer = make_config(fixed, epochs=25, patience=8)
        return [(phase, "baseline_settings_global_order", fixed),
                (phase, "baseline_settings_global_order_25ep", longer),
                (phase, "balanced_global_25ep", make_config(BASE_CONFIG))]
    if phase == "P2_architecture":
        return _runs(phase, b, [
            ("pools4", {"pool_blocks": (1, 2, 3, 4)}),
            ("pools3", {"pool_blocks": (1, 2, 3)}),
            ("gmp_pools5", {"global_pool": "max"}),
            ("gmp_pools4", {"global_pool": "max", "pool_blocks": (1, 2, 3, 4)}),
            ("avgmax_pools5", {"global_pool": "avgmax"}),
            ("avgmax_pools4", {"global_pool": "avgmax", "pool_blocks": (1, 2, 3, 4)}),
            ("avgmax_pools3", {"global_pool": "avgmax", "pool_blocks": (1, 2, 3)}),
            ("conv2_pools5", {"convs_per_block": 2}),
        ])
    if phase == "P3_optimisation":
        return _runs(phase, b, [
            ("lr1e-4", {"learning_rate": 1e-4}),
            ("lr3e-4", {"learning_rate": 3e-4}),
            ("lr3e-3", {"learning_rate": 3e-3}),
            ("bs16", {"batch_size": 16}),
            ("bs64", {"batch_size": 64}),
            ("adamw_wd1e-4", {"optimizer": "adamw", "weight_decay": 1e-4}),
            ("sgd_lr1e-2", {"optimizer": "sgd", "learning_rate": 1e-2}),
            ("rmsprop", {"optimizer": "rmsprop", "learning_rate": 3e-4}),
            ("plateau_sched", {"lr_schedule": "plateau"}),
            ("cosine_sched", {"lr_schedule": "cosine"}),
        ])
    if phase == "P4_regularisation":
        return _runs(phase, b, [
            ("dropout0.0", {"dropout_rate": 0.0}),
            ("dropout0.1", {"dropout_rate": 0.1}),
            ("dropout0.5", {"dropout_rate": 0.5}),
            ("dropout0.3_l2_1e-4", {"l2": 1e-4}),
        ])
    if phase == "P5_early_stopping":
        return _runs(phase, b, [
            ("patience3", {"patience": 3}),
            ("patience12", {"patience": 12, "epochs": 40}),
            ("monitor_roc_auc", {"monitor": "val_roc_auc", "patience": 8}),
            ("monitor_pr_auc", {"monitor": "val_pr_auc", "patience": 8}),
            ("min_epochs5_patience8", {"start_from_epoch": 5, "patience": 8}),
            ("min_delta1e-3", {"min_delta": 1e-3, "patience": 8}),
        ])
    if phase == "P6_imbalance":
        aug = {"aug_flip": True, "aug_brightness": 0.15, "aug_contrast": 0.2, "aug_shift_px": 16}
        runs: list[tuple[str, dict[str, Any]]] = [("balanced_aug", dict(aug))]
        for man in ("imbalanced_80_20", "imbalanced_90_10"):
            tag = man.replace("imbalanced_", "")
            runs += [(f"{tag}_plain", {"train_manifest": man}),
                     (f"{tag}_classweight", {"train_manifest": man, "class_weight": "balanced"}),
                     (f"{tag}_aug", {"train_manifest": man, **aug}),
                     (f"{tag}_classweight_aug", {"train_manifest": man, "class_weight": "balanced", **aug})]
        return _runs(phase, b, runs)
    if phase == "P7_final":
        return _runs(phase, b, [(f"best_seed{s}", {"seed": s}) for s in (42, 43, 44)])
    raise KeyError(f"Unknown phase {phase!r}. Choose from {PHASES}")


PHASES = ("P0_baseline", "P1_pipeline", "P2_architecture", "P3_optimisation",
          "P4_regularisation", "P5_early_stopping", "P6_imbalance", "P7_final")


def run_name(phase: str, tag: str) -> str:
    return f"r3_{phase}_{tag}".replace(" ", "_")
