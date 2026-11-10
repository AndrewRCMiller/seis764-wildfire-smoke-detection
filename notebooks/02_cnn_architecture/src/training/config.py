"""Load, override and validate the Role 2 configuration (configs/cnn_baseline.yaml).

Why a config file?
    Every tunable choice (filters, learning rate, batch size, input size ...)
    lives in one YAML file instead of being scattered through the code.
    Role 3 can then run experiments by changing settings, not code.
    scikit-learn analogy: the parameter dictionary you give to GridSearchCV.

This module needs only PyYAML, so it works without TensorFlow installed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import yaml

# The repository root is two folders above this file: <root>/src/training/config.py
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "cnn_baseline.yaml"

REQUIRED_SECTIONS = ("data", "model", "training", "output")

# Metrics the checkpoint / early-stopping callbacks may watch, with the
# direction that counts as "better". Accuracy is deliberately absent:
# course NN-3 p.20 warns not to trust accuracy alone.
ALLOWED_MONITORS = {
    "val_loss": "min",
    "val_pr_auc": "max",
    "val_roc_auc": "max",
    "val_recall": "max",
    "val_precision": "max",
}


class ConfigError(ValueError):
    """A configuration value that would make the run wrong or misleading."""


# ---------------------------------------------------------------------------
# Loading and overriding
# ---------------------------------------------------------------------------
def load_config(path: str | Path | None = None,
                overrides: list[str] | None = None,
                validate: bool = True) -> dict[str, Any]:
    """Read the YAML config, apply ``key.path=value`` overrides, then validate.

    Args:
        path: Config file. Defaults to configs/cnn_baseline.yaml. A relative
            path is tried as given first, then relative to the repository root.
        overrides: Strings such as ``"training.learning_rate=0.0005"``. The
            value part is parsed as YAML, so numbers, lists and null work.
        validate: Run :func:`validate_config` (errors raise, concerns warn).
    """
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists() and not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    if not cfg_path.exists():
        raise ConfigError(f"Config file not found: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    for item in overrides or []:
        apply_override(cfg, item)
    if validate:
        validate_config(cfg)
    return cfg


def apply_override(cfg: dict[str, Any], item: str) -> None:
    """Apply one ``section.key=value`` override in place."""
    if "=" not in item:
        raise ConfigError(f"Override '{item}' must look like section.key=value, "
                          "for example training.batch_size=16")
    key, raw_value = item.split("=", 1)
    set_by_path(cfg, key.strip(), yaml.safe_load(raw_value))


def set_by_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    """Set ``cfg['a']['b'] = value`` from the dotted key ``'a.b'``.

    Unknown keys raise an error instead of being added silently, so a typo
    such as ``training.learnin_rate`` cannot quietly do nothing.
    """
    parts = dotted.split(".")
    node: Any = cfg
    for part in parts[:-1]:
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"Unknown config section '{part}' in '{dotted}'.")
        node = node[part]
    if not isinstance(node, dict) or parts[-1] not in node:
        raise ConfigError(f"Unknown config key '{dotted}'. "
                          "Check the spelling against configs/cnn_baseline.yaml.")
    node[parts[-1]] = value


def get_by_path(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    """Read ``cfg['a']['b']`` from ``'a.b'``; return ``default`` if missing."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_config(cfg: dict[str, Any]) -> list[str]:
    """Stop on settings that would produce a wrong run; warn on risky ones.

    Returns the list of warning messages (also issued as ``UserWarning``).
    """
    for section in REQUIRED_SECTIONS:
        if section not in cfg or not isinstance(cfg[section], dict):
            raise ConfigError(f"Config section '{section}' is missing.")
    data, model, training = cfg["data"], cfg["model"], cfg["training"]
    concerns: list[str] = []

    # --- Splits: the test set is used once, by the team, at the very end ----
    test_split = data.get("test_split", "test")
    if test_split in (data.get("train_split"), data.get("val_split")):
        raise ConfigError("The test split cannot be used for training or validation. "
                          "It is reserved for the team's single final evaluation.")
    if data.get("train_split") == data.get("val_split"):
        raise ConfigError("train_split and val_split must be different splits.")

    # --- Pixel scaling must happen exactly once ------------------------------
    pixel_range = data.get("pixel_range")
    pipeline_scales = pixel_range is not None
    model_scales = bool(model.get("include_rescaling"))
    if pipeline_scales and model_scales:
        raise ConfigError("Pixels would be scaled twice: data.pixel_range is set AND "
                          "model.include_rescaling is true. Choose one.")
    if not pipeline_scales and not model_scales:
        raise ConfigError("Pixels would never be scaled: set data.pixel_range "
                          "(e.g. [0.0, 1.0]) or model.include_rescaling: true.")
    if pipeline_scales:
        if (not isinstance(pixel_range, (list, tuple)) or len(pixel_range) != 2
                or float(pixel_range[0]) >= float(pixel_range[1])):
            raise ConfigError("data.pixel_range must be [low, high] with low < high.")

    # --- Image preparation ---------------------------------------------------
    if data.get("resize_mode") not in {"pad", "crop", "stretch"}:
        raise ConfigError("data.resize_mode must be pad, crop or stretch.")
    if str(data.get("cache", "none")).lower() not in {"none", "memory", "disk"}:
        raise ConfigError("data.cache must be none, memory or disk.")
    if int(data.get("channels", 3)) != 3:
        raise ConfigError("This model expects 3-channel (RGB) images.")
    for key in ("input_height", "input_width"):
        if int(data.get(key, 0)) < 16:
            raise ConfigError(f"data.{key} must be at least 16 pixels.")

    # --- Model ---------------------------------------------------------------
    filters = list(model.get("block_filters") or [])
    if not filters or any(int(f) <= 0 for f in filters):
        raise ConfigError("model.block_filters must be a list of positive numbers.")
    if any(b < a for a, b in zip(filters, filters[1:])):
        concerns.append("model.block_filters decreases with depth. Course CNN-2 p.13 "
                        "calls this a common mistake: use more filters as maps shrink.")
    if int(model.get("convs_per_block", 0)) < 1:
        raise ConfigError("model.convs_per_block must be at least 1.")
    if model.get("global_pool") not in {"avg", "flatten"}:
        raise ConfigError("model.global_pool must be avg or flatten.")
    if model.get("global_pool") == "flatten":
        concerns.append("global_pool=flatten is for comparison experiments only. It "
                        "changes the feature extractor's output size, which affects Role 5.")
    if not 0.0 <= float(model.get("dropout_rate", 0.0)) < 1.0:
        raise ConfigError("model.dropout_rate must be at least 0 and below 1.")
    if any(int(u) <= 0 for u in model.get("dense_units") or []):
        raise ConfigError("model.dense_units must contain positive numbers.")

    # --- Training ------------------------------------------------------------
    monitor = training.get("checkpoint_monitor")
    if monitor is not None and "acc" in str(monitor):
        raise ConfigError("Do not select checkpoints by accuracy (course NN-3 p.20). "
                          "Use val_loss or val_pr_auc.")
    if monitor not in ALLOWED_MONITORS:
        raise ConfigError(f"training.checkpoint_monitor must be one of {sorted(ALLOWED_MONITORS)}.")
    expected_mode = ALLOWED_MONITORS[monitor]
    if training.get("checkpoint_mode") != expected_mode:
        raise ConfigError(f"{monitor} gets better when it goes {'down' if expected_mode == 'min' else 'up'}, "
                          f"so training.checkpoint_mode must be '{expected_mode}'.")
    if float(training.get("learning_rate", 0)) <= 0:
        raise ConfigError("training.learning_rate must be positive.")
    batch_size = int(training.get("batch_size", 0))
    if batch_size < 1:
        raise ConfigError("training.batch_size must be at least 1.")
    if model.get("use_batchnorm") and batch_size < 8:
        concerns.append("Course CNN-2 p.25: avoid batch normalization when the batch size "
                        f"is below 8 (current batch_size={batch_size}). Consider "
                        "model.use_batchnorm=false or a larger batch.")
    class_weight = training.get("class_weight")
    if class_weight not in (None, "balanced") and not isinstance(class_weight, dict):
        raise ConfigError("training.class_weight must be null, balanced or a {0: w0, 1: w1} mapping.")

    for message in concerns:
        warnings.warn(message, UserWarning, stacklevel=2)
    return concerns


# ---------------------------------------------------------------------------
# Saving, hashing and output folders
# ---------------------------------------------------------------------------
def config_hash(cfg: dict[str, Any]) -> str:
    """Short fingerprint of the settings, stored in the experiment log."""
    text = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def save_config(cfg: dict[str, Any], path: str | Path) -> Path:
    """Write the resolved config next to a run's results."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    return out


def resolve_repo_path(path: str | Path) -> Path:
    """Relative paths in the config are relative to the repository root."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


def resolve_output_dirs(cfg: dict[str, Any]) -> dict[str, Path]:
    """Return absolute output folders (created if needed).

    Checkpoints belong in Google Drive (``/content/drive/...``). On a computer
    without a ``/content`` folder (not Colab), they go to ``local_models/cnn``
    inside the repository instead; that folder is listed in .gitignore so
    checkpoints still never reach Git.
    """
    out = cfg["output"]
    model_dir = Path(str(out["model_dir"])).expanduser()
    if not model_dir.is_absolute():
        model_dir = REPO_ROOT / model_dir
    if str(model_dir).startswith("/content") and not Path("/content").exists():
        fallback = REPO_ROOT / "local_models" / "cnn"
        warnings.warn(f"{model_dir} is a Colab/Google Drive path, but this computer has no "
                      f"/content folder. Saving checkpoints to {fallback} instead "
                      "(ignored by Git).", UserWarning, stacklevel=2)
        model_dir = fallback
    dirs = {
        "model_dir": model_dir,
        "experiments_dir": resolve_repo_path(out["experiments_dir"]),
        "figures_dir": resolve_repo_path(out["figures_dir"]),
        "metrics_dir": resolve_repo_path(out["metrics_dir"]),
    }
    for folder in dirs.values():
        folder.mkdir(parents=True, exist_ok=True)
    return dirs


def copy_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Deep copy, so a quick run's changes never leak into the main config."""
    return copy.deepcopy(cfg)
