"""Train the Role 2 CNN and record everything about the run.

One call does it all:
    result = train(cfg, source)      # source comes from data_access.get_clean_data

Command line (the launcher calls the same function):
    python -m src.training.train --clean-data <folder> --yes
    python -m src.training.train --override training.learning_rate=0.0005

What gets saved (team guide Steps 16, 21, 22):
  <model_dir>/<run_id>/best.keras                  best epoch (ModelCheckpoint)
  <model_dir>/<run_id>/last.keras                  final epoch
  <model_dir>/<run_id>/smoke_feature_extractor.keras   for Role 5
  experiments/runs/<run_id>/  config.yaml, data_source.json, summary.txt,
      params.json, versions.json, history.csv, metrics.json, run_info.json,
      learning-curve PNGs
  experiments/experiment_log.csv                   one row per run

scikit-learn analogy: ``model.fit(train, validation_data=val)`` is
``estimator.fit(X_train, y_train)`` plus scoring on a validation set after
every pass over the data (an "epoch").
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import keras
import matplotlib

matplotlib.use("Agg")  # save figures to files; no screen needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.models import cnn  # noqa: E402
from src.models.extractor import save_extractor  # noqa: E402
from src.training import config as config_mod  # noqa: E402
from src.training import data as data_mod  # noqa: E402
from src.training import utils  # noqa: E402
from src.training.data_access import CleanDataSource  # noqa: E402

log = logging.getLogger("role2.train")

LOG_COLUMNS = [
    "run_id", "timestamp", "run_name", "config_hash", "dataset_version", "manifest_sha256",
    "input_size", "block_filters", "dense_units", "dropout_rate", "use_batchnorm",
    "learning_rate", "batch_size", "epochs_max", "epochs_run", "best_epoch", "monitor",
    "best_val_loss", "best_val_pr_auc", "best_val_roc_auc", "best_val_recall",
    "best_val_precision", "training_time_s", "train_images", "val_images",
    "checkpoint_path", "extractor_path", "notes",
]


class EpochTimer(keras.callbacks.Callback):
    """Record how long each epoch takes (course NN-6 p.22: measure run time)."""

    def __init__(self) -> None:
        super().__init__()
        self.epoch_seconds: list[float] = []
        self._start = 0.0

    def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
        self._start = time.perf_counter()

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        self.epoch_seconds.append(round(time.perf_counter() - self._start, 3))


def class_weights_from(train_df: pd.DataFrame, setting: Any) -> dict[int, float] | None:
    """None, 'balanced' (like scikit-learn's class_weight='balanced') or a mapping."""
    if setting in (None, "none"):
        return None
    if setting == "balanced":
        counts = train_df["smoke_label"].value_counts()
        total = len(train_df)
        return {int(label): total / (2.0 * int(counts.get(label, 1))) for label in (0, 1)}
    return {int(k): float(v) for k, v in dict(setting).items()}


def plot_learning_curves(history: Mapping[str, list[float]], out_dir: Path, prefix: str) -> list[Path]:
    """Training vs. validation curves for loss and PR-AUC (course NN-1 p.25)."""
    paths = []
    for metric, title in (("loss", "Binary cross-entropy loss"), ("pr_auc", "PR-AUC")):
        if metric not in history:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        epochs = range(1, len(history[metric]) + 1)
        ax.plot(epochs, history[metric], marker="o", label="training")
        if f"val_{metric}" in history:
            ax.plot(epochs, history[f"val_{metric}"], marker="o", label="validation")
        ax.set_xlabel("epoch")
        ax.set_ylabel(metric)
        ax.set_title(f"{title} — {prefix}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = out_dir / f"{prefix}_{metric}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def append_experiment_log(path: Path, row: Mapping[str, Any]) -> None:
    """Add one row to experiments/experiment_log.csv (header written once)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def _summary_text(model: keras.Model) -> str:
    lines: list[str] = []
    # print_fn receives each chunk of the summary text (Keras 2 and 3 call it differently).
    model.summary(print_fn=lambda *args, **_: lines.append(str(args[0]) if args else ""),
                  expand_nested=True)
    return "\n".join(lines)


def train(cfg: Mapping[str, Any], source: CleanDataSource, *, notes: str = "",
          run_name: str | None = None) -> dict[str, Any]:
    """Build, train and save the CNN. Returns paths and best validation metrics."""
    cfg = config_mod.copy_config(dict(cfg))
    config_mod.validate_config(cfg)
    t = cfg["training"]
    seed = int(cfg.get("seed", 42))
    utils.set_seeds(seed, bool(cfg.get("deterministic", False)))
    utils.warn_if_old_keras(log)

    dirs = config_mod.resolve_output_dirs(cfg)
    run_id = utils.make_run_id(run_name or cfg.get("run_name", "cnn"))
    run_dir = utils.ensure_dir(dirs["experiments_dir"] / "runs" / run_id)
    ckpt_dir = utils.ensure_dir(dirs["model_dir"] / run_id)
    log.info("Run %s: logs in %s, checkpoints in %s", run_id, run_dir, ckpt_dir)

    datasets = data_mod.make_datasets(source, cfg)
    train_df, val_df = datasets["frames"]["train"], datasets["frames"]["validation"]

    model, extractor = cnn.build_and_compile(cfg)
    expected = cnn.expected_param_count(cfg)
    actual = cnn.count_weights(model)
    if actual["total"] != expected["total"]:
        log.warning("Keras counts %d parameters but the hand calculation gives %d. "
                    "Investigate before trusting the run.", actual["total"], expected["total"])

    # --- Record the setup before training (so a crash still leaves a trace) --
    config_mod.save_config(cfg, run_dir / "config.yaml")
    source.save_json(run_dir / "data_source.json")
    (run_dir / "summary.txt").write_text(_summary_text(model), encoding="utf-8")
    utils.write_json(run_dir / "params.json", {
        "model": actual, "extractor": cnn.count_weights(extractor), "expected": expected})
    utils.write_json(run_dir / "versions.json", utils.collect_versions())

    # --- Callbacks ------------------------------------------------------------
    monitor, mode = t["checkpoint_monitor"], t["checkpoint_mode"]
    best_path, last_path = ckpt_dir / "best.keras", ckpt_dir / "last.keras"
    timer = EpochTimer()
    callbacks: list[keras.callbacks.Callback] = [
        # Saved every epoch BEFORE early stopping can restore the best weights,
        # so last.keras really is the final epoch.
        keras.callbacks.ModelCheckpoint(str(last_path), save_best_only=False, verbose=0),
        # Course NN-6 p.11 (C8): keep the best model, not only the last one.
        keras.callbacks.ModelCheckpoint(str(best_path), monitor=monitor, mode=mode,
                                        save_best_only=True, verbose=1),
        keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
        timer,
    ]
    if t.get("early_stopping", True):
        # Course NN-6 p.7: stopping does not prove the model cannot improve —
        # it only means validation stopped improving for `patience` epochs.
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor=monitor, mode=mode, patience=int(t["early_stopping_patience"]),
            restore_best_weights=True, verbose=1))

    weights = class_weights_from(train_df, t.get("class_weight"))
    log.info("Training on %d images, validating on %d images, class weights: %s",
             len(train_df), len(val_df), weights)
    started = time.perf_counter()
    history = model.fit(datasets["train"], validation_data=datasets["validation"],
                        epochs=int(t["epochs"]), class_weight=weights,
                        callbacks=callbacks, verbose=2)
    training_time = round(time.perf_counter() - started, 1)
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    # --- Best epoch and its validation metrics --------------------------------
    values = hist[monitor]
    best_index = values.index(min(values) if mode == "min" else max(values))
    best_metrics = {k: v[best_index] for k, v in hist.items() if k.startswith("val_")}

    # --- Feature extractor from the BEST model, for Role 5 --------------------
    best_model = keras.models.load_model(best_path)
    extractor_path = save_extractor(best_model, ckpt_dir / "smoke_feature_extractor.keras")

    figures = plot_learning_curves(hist, run_dir, run_id)
    for fig_path in figures:  # also copy into results/figures for the report
        (dirs["figures_dir"] / fig_path.name).write_bytes(fig_path.read_bytes())

    metrics = {
        "run_id": run_id,
        "monitor": monitor,
        "best_epoch": best_index + 1,
        "epochs_run": len(values),
        "best_validation_metrics": best_metrics,
        "training_time_s": training_time,
        "epoch_seconds": timer.epoch_seconds,
        "train_images": len(train_df),
        "val_images": len(val_df),
        "note": "Validation metrics only. Precision/recall here use a 0.5 threshold; the "
                "final threshold and the test evaluation belong to the team (Role 6).",
    }
    utils.write_json(run_dir / "metrics.json", metrics)
    run_info = {
        "run_id": run_id, "run_dir": str(run_dir), "checkpoint_dir": str(ckpt_dir),
        "best_model": str(best_path), "last_model": str(last_path),
        "extractor": str(extractor_path), "config": str(run_dir / "config.yaml"),
        "dataset_version": source.dataset_version, "manifest_sha256": source.manifest_sha256,
    }
    utils.write_json(run_dir / "run_info.json", run_info)

    m = cfg["model"]
    append_experiment_log(dirs["experiments_dir"] / "experiment_log.csv", {
        "run_id": run_id, "timestamp": utils.now_stamp(), "run_name": cfg.get("run_name"),
        "config_hash": config_mod.config_hash(cfg), "dataset_version": source.dataset_version,
        "manifest_sha256": source.manifest_sha256[:16],
        "input_size": f"{cfg['data']['input_height']}x{cfg['data']['input_width']}",
        "block_filters": m["block_filters"], "dense_units": m["dense_units"],
        "dropout_rate": m["dropout_rate"], "use_batchnorm": m["use_batchnorm"],
        "learning_rate": t["learning_rate"], "batch_size": t["batch_size"],
        "epochs_max": t["epochs"], "epochs_run": len(values), "best_epoch": best_index + 1,
        "monitor": monitor,
        **{f"best_{k}": round(v, 5) for k, v in best_metrics.items() if f"best_{k}" in LOG_COLUMNS},
        "training_time_s": training_time, "train_images": len(train_df), "val_images": len(val_df),
        "checkpoint_path": str(best_path), "extractor_path": str(extractor_path), "notes": notes,
    })
    utils.tell(f"\nTraining finished in {training_time} s. Best epoch {best_index + 1} by {monitor}.")
    utils.tell(f"  Best model:        {best_path}")
    utils.tell(f"  Feature extractor: {extractor_path}")
    utils.tell(f"  Run records:       {run_dir}")
    return {"run_id": run_id, "run_dir": run_dir, **run_info, "metrics": metrics}


def main(argv: list[str] | None = None) -> int:
    from src.training.data_access import CleanDataError, add_data_arguments, get_clean_data_from_args

    parser = argparse.ArgumentParser(description="Train the Role 2 custom CNN.")
    add_data_arguments(parser)
    parser.add_argument("--notes", default="", help="Short note stored in the experiment log.")
    args = parser.parse_args(argv)
    utils.setup_logging()
    cfg = config_mod.load_config(args.config, args.override)
    try:
        source = get_clean_data_from_args(args, cfg)
    except CleanDataError as exc:
        utils.tell(f"\nDATA PROBLEM\n{exc}")
        return 2
    train(cfg, source, notes=args.notes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
