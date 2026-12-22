"""Role 3 experiment runner (needs TensorFlow / Keras 3).

``run_experiment`` trains one configuration, evaluates the saved best checkpoint on the
validation split, writes everything to disk and appends one row to ``experiment_log.csv``
so all runs can be compared in one table for the report.

Outputs (under ``out_root``, normally the shared Drive project folder):

    results/cnn_role3/experiment_log.csv                  one row per run (the report table)
    results/cnn_role3/<run>/config.json, history.csv, metrics.json,
                            learning_curves.png, val_predictions.csv, val_by_offset.csv,
                            handoff.json
    model_checkpoints/cnn_role3/<run>/best.keras, feature_extractor.keras

The test split is never touched here.
"""
from __future__ import annotations

import gc
import json
import re
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.models import smoke_cnn
from src.training import batching, metrics
from src.training.plan import (MODEL_KEYS, SELECTION_METRIC, config_from_json, config_to_json,
                               make_config)

MONITOR_MODE = {"val_loss": "min", "val_roc_auc": "max", "val_pr_auc": "max",
                "val_accuracy": "max", "val_recall": "max", "val_precision": "max"}
LOG_NAME = "experiment_log.csv"


def role3_dirs(out_root: str | Path) -> tuple[Path, Path]:
    out_root = Path(out_root)
    return out_root / "results" / "cnn_role3", out_root / "model_checkpoints" / "cnn_role3"


# ---------------------------------------------------------------------------
# Compile / callbacks
# ---------------------------------------------------------------------------
def make_optimizer(cfg: Mapping[str, Any], steps: int):
    import keras
    lr: Any = float(cfg["learning_rate"])
    if cfg["lr_schedule"] == "cosine":
        lr = keras.optimizers.schedules.CosineDecay(lr, decay_steps=int(cfg["epochs"]) * steps, alpha=0.01)
    kw: dict[str, Any] = {}
    if cfg.get("clipnorm"):
        kw["clipnorm"] = float(cfg["clipnorm"])
    name = str(cfg["optimizer"]).lower()
    if name == "adam":
        return keras.optimizers.Adam(learning_rate=lr, **kw)
    if name == "adamw":
        return keras.optimizers.AdamW(learning_rate=lr, weight_decay=float(cfg["weight_decay"] or 1e-4), **kw)
    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=lr, momentum=float(cfg["momentum"]), nesterov=True, **kw)
    if name == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=lr, **kw)
    raise ValueError(f"Unsupported optimizer {name!r} (adam, adamw, sgd, rmsprop)")


def compile_model(model, cfg: Mapping[str, Any], steps: int):
    """Same loss and metrics as the Role 2 baseline; optimiser comes from the config."""
    import keras
    model.compile(
        optimizer=make_optimizer(cfg, steps),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="roc_auc"),
            keras.metrics.AUC(name="pr_auc", curve="PR"),
        ],
    )
    return model


def make_callbacks(cfg: Mapping[str, Any], ckpt_path: Path, history_csv: Path):
    import keras
    mode = MONITOR_MODE[cfg["monitor"]]

    class EpochTimer(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self._t = time.perf_counter()

        def on_epoch_end(self, epoch, logs=None):
            if logs is not None:
                logs["epoch_seconds"] = time.perf_counter() - self._t

    callbacks = [
        EpochTimer(),
        keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor=cfg["monitor"], mode=mode,
                                        save_best_only=True, verbose=0),
        # The best weights are reloaded from the checkpoint file after training, so
        # restore_best_weights is False here (its behaviour differs between Keras versions).
        keras.callbacks.EarlyStopping(monitor=cfg["monitor"], mode=mode, patience=int(cfg["patience"]),
                                      min_delta=float(cfg["min_delta"]),
                                      start_from_epoch=int(cfg["start_from_epoch"]),
                                      restore_best_weights=False, verbose=1),
        keras.callbacks.CSVLogger(str(history_csv)),
    ]
    if cfg["lr_schedule"] == "plateau":
        callbacks.append(keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=max(1, int(cfg["patience"]) // 3), min_lr=1e-6, verbose=1))
    return callbacks


def _tf_datasets(train_gen_factory, val_data: batching.SplitData, batch_size: int, hw_c, has_weights=True):
    import tensorflow as tf
    h, w, c = hw_c
    train_sig = (tf.TensorSpec((None, h, w, c), tf.float32), tf.TensorSpec((None, 1), tf.float32),
                 tf.TensorSpec((None,), tf.float32))
    val_sig = (tf.TensorSpec((None, h, w, c), tf.float32), tf.TensorSpec((None, 1), tf.float32))
    train_ds = tf.data.Dataset.from_generator(train_gen_factory, output_signature=train_sig).prefetch(2)
    val_ds = tf.data.Dataset.from_generator(lambda: batching.eval_batches(val_data, batch_size),
                                            output_signature=val_sig).prefetch(2)
    return train_ds, val_ds


def predict_probs(model, data: batching.SplitData, batch_size: int = 64, limit: int | None = None) -> np.ndarray:
    """Eval-mode probabilities in the data's own order."""
    out = [np.asarray(model.predict_on_batch(xb)).reshape(-1) for xb, _ in
           batching.eval_batches(data, batch_size, limit)]
    return np.concatenate(out)


# ---------------------------------------------------------------------------
# One experiment
# ---------------------------------------------------------------------------
def run_experiment(cfg: Mapping[str, Any], train_data: batching.SplitData, val_data: batching.SplitData,
                   metadata_dir: str | Path, out_root: str | Path, run_id: str, phase: str = "",
                   tag: str = "", note: str = "", smoke_test: bool = False, verbose: int = 2) -> dict[str, Any]:
    """Train + evaluate one config. Returns the metrics row that was appended to the log."""
    import keras

    cfg = make_config(cfg)  # validates keys, deep-copies
    if smoke_test:  # pipeline check only: 2 epochs on a few images
        cfg.update(epochs=2, patience=2)
    results_root, ckpt_root = role3_dirs(out_root)
    run_dir, ckpt_dir = results_root / run_id, ckpt_root / run_id   # final homes (Drive)
    # Everything is written to fast LOCAL disk first and copied to Drive at the end:
    # writing many files straight into a Drive-mounted folder can fail with "No such file".
    work = Path(tempfile.gettempdir()) / "role3_work" / run_id
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    ckpt_path = work / "best.keras"
    history_csv = work / "history.csv"
    (work / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True, default=list))

    # ---- data for this run ---------------------------------------------------------
    idx = batching.manifest_indices(train_data.meta, metadata_dir, cfg["train_manifest"])
    if smoke_test:
        idx = np.random.default_rng(0).choice(idx, size=min(len(idx), 4 * cfg["batch_size"]), replace=False)
        idx.sort()
        val_data = val_data.subset(np.random.default_rng(0).choice(len(val_data), size=min(len(val_data), 96),
                                                                   replace=False).tolist())
    y_tr = train_data.y[idx]
    pos_frac = float(y_tr.mean())
    steps = batching.steps_per_epoch(len(idx), cfg["batch_size"])
    aug = {"flip": cfg["aug_flip"], "brightness": cfg["aug_brightness"],
           "contrast": cfg["aug_contrast"], "shift_px": cfg["aug_shift_px"]}

    def train_factory():
        return batching.train_batches(train_data, idx, cfg["batch_size"], cfg["seed"], cfg["epoch_order"],
                                      cfg["class_weight"], aug, cfg["shuffle_buffer"])

    train_ds, val_ds = _tf_datasets(train_factory, val_data, cfg["batch_size"], cfg["input_shape"])

    # ---- model ---------------------------------------------------------------------
    keras.utils.set_random_seed(int(cfg["seed"]))
    model_cfg = {k: cfg[k] for k in MODEL_KEYS}
    model = compile_model(smoke_cnn.build_smoke_cnn(model_cfg, name=re.sub(r"[^A-Za-z0-9_]", "_", run_id)[:60]), cfg, steps)
    n_params = int(model.count_params())
    print(f"\n=== {run_id} ===\n{smoke_cnn.describe(model_cfg)}\n"
          f"train rows {len(idx)} (smoke {pos_frac:.1%}), {steps} steps/epoch, val rows {len(val_data)}")

    started = time.time()
    history = model.fit(train_ds, validation_data=val_ds, epochs=int(cfg["epochs"]), steps_per_epoch=steps,
                        callbacks=make_callbacks(cfg, ckpt_path, history_csv), verbose=verbose)
    minutes = (time.time() - started) / 60
    hist = history.history
    epochs_run = len(hist["loss"])
    monitor = cfg["monitor"]
    series = np.asarray(hist[monitor])
    best_epoch = int(np.argmin(series) if MONITOR_MODE[monitor] == "min" else np.argmax(series)) + 1

    # ---- evaluate the SAVED best checkpoint (what teammates would receive) ------------
    best = keras.models.load_model(ckpt_path, compile=False)
    val_probs = predict_probs(best, val_data)
    y_val = val_data.y
    m05 = metrics.compute_metrics(y_val, val_probs, 0.5)
    thr, f1_at_thr = metrics.best_f1_threshold(y_val, val_probs)
    m_thr = metrics.compute_metrics(y_val, val_probs, thr)

    rng = np.random.default_rng(0)  # same training sample for every run -> comparable
    tr_sel = np.sort(rng.choice(idx, size=min(len(idx), 1024), replace=False))
    tr_probs = predict_probs(best, train_data.subset(tr_sel))
    m_tr = metrics.compute_metrics(train_data.y[tr_sel], tr_probs, 0.5)

    row: dict[str, Any] = {
        "run_id": run_id, "phase": phase, "tag": tag, "note": note,
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "smoke_test": bool(smoke_test), "status": "ok",
        "architecture": smoke_cnn.describe(model_cfg), "params": n_params,
        "train_rows": len(idx), "train_smoke_fraction": round(pos_frac, 4),
        "epochs_requested": int(cfg["epochs"]), "epochs_run": epochs_run, "best_epoch": best_epoch,
        "minutes": round(minutes, 1),
        # headline validation numbers (best checkpoint, threshold 0.5)
        **{f"val_{k}": v for k, v in m05.items()},
        # threshold picked on validation (optimistic; for reference only)
        "val_best_f1_threshold": thr, "val_best_f1": f1_at_thr,
        "val_accuracy_at_best_f1_thr": m_thr["accuracy"],
        # same checkpoint on training images in eval mode: ~0.69 here means underfitting
        **{f"train_eval_{k}": m_tr[k] for k in ("loss", "accuracy", "roc_auc", "prob_std")},
        "last_epoch_train_loss": float(hist["loss"][-1]), "last_epoch_val_loss": float(hist["val_loss"][-1]),
        "min_val_loss": float(np.min(hist["val_loss"])), "max_val_roc_auc": float(np.max(hist["val_roc_auc"])),
        "config_json": config_to_json(cfg),
    }
    for k in ("train_manifest", "epoch_order", "batch_size", "class_weight", "learning_rate", "optimizer",
              "lr_schedule", "dropout_rate", "global_pool", "monitor", "patience", "seed"):
        row[f"cfg_{k}"] = cfg[k]
    row["cfg_pool_blocks"] = "-".join(map(str, cfg["pool_blocks"]))
    row["cfg_n_pools"] = len(cfg["pool_blocks"])
    row["cfg_convs_per_block"] = cfg["convs_per_block"]
    row["cfg_augmentation"] = "+".join(k for k, v in aug.items() if v) or "none"

    # prior-matched validation metrics for imbalanced training sets
    if abs(pos_frac - 0.5) > 0.02:
        keep = metrics.matched_prior_subset(y_val, pos_frac, seed=0)
        mm = metrics.compute_metrics(y_val[keep], val_probs[keep], 0.5)
        _, f1_mp = metrics.best_f1_threshold(y_val[keep], val_probs[keep])
        row.update({"valmp_n": len(keep), "valmp_roc_auc": mm["roc_auc"], "valmp_pr_auc": mm["pr_auc"],
                    "valmp_f1_at_0.5": mm["f1"], "valmp_best_f1": f1_mp, "valmp_recall": mm["recall"],
                    "valmp_precision": mm["precision"]})

    # ---- save artefacts ------------------------------------------------------------
    pd.DataFrame({"evaluation_key": val_data.meta["sequence_id"] + "||" + val_data.meta["image_filename"],
                  "label": y_val.astype(int), "predicted_probability": val_probs}
                 ).to_csv(work / "val_predictions.csv", index=False)
    metrics.offset_report(val_data.meta, val_probs, 0.5).to_csv(work / "val_by_offset.csv", index=False)
    (work / "metrics.json").write_text(json.dumps({k: v for k, v in row.items() if k != "config_json"},
                                                      indent=2, default=str))
    _plot_curves(pd.DataFrame(hist), best_epoch, work / "learning_curves.png", run_id)
    extractor = smoke_cnn.build_feature_extractor(best)
    extractor_path = work / "feature_extractor.keras"
    extractor.save(extractor_path)
    # the handoff file records the FINAL (Drive) locations of the models
    _write_handoff(work / "handoff.json", run_id, cfg, row, best, extractor,
                   ckpt_dir / "best.keras", ckpt_dir / "feature_extractor.keras")
    _publish(work, run_dir, ckpt_dir)
    append_log(results_root / LOG_NAME, row)

    print(f"[{run_id}] best epoch {best_epoch}/{epochs_run} | val loss {m05['loss']:.4f} acc {m05['accuracy']:.3f} "
          f"ROC-AUC {m05['roc_auc']:.3f} PR-AUC {m05['pr_auc']:.3f} | train(eval-mode) acc "
          f"{m_tr['accuracy']:.3f} | prob std {m05['prob_std']:.3f} | {minutes:.1f} min")
    del model, best, extractor, train_ds, val_ds
    keras.backend.clear_session()
    gc.collect()
    return row


# ---------------------------------------------------------------------------
# Logging and selection helpers
# ---------------------------------------------------------------------------
def copy_with_retry(src: Path, dst: Path, tries: int = 5, wait: float = 3.0) -> None:
    """Copy one file, re-creating the destination folder and retrying (Drive can be briefly flaky)."""
    last: Exception | None = None
    for attempt in range(tries):
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            if dst.stat().st_size == src.stat().st_size:
                return
            raise OSError(f"size mismatch after copying {src.name}")
        except OSError as err:
            last = err
            time.sleep(wait * (attempt + 1))
    raise RuntimeError(f"Could not copy {src} to {dst} after {tries} tries ({last}). "
                       f"The finished files are still safe in {src.parent}") from last


def _publish(work: Path, run_dir: Path, ckpt_dir: Path) -> None:
    """Models (*.keras) go to the checkpoint folder, everything else to the results folder."""
    for f in sorted(work.iterdir()):
        if f.is_file():
            copy_with_retry(f, (ckpt_dir if f.suffix == ".keras" else run_dir) / f.name)


def append_log(path: Path, row: Mapping[str, Any]) -> None:
    """Append one row; replaces an earlier row with the same run_id (re-runs overwrite)."""
    new = pd.DataFrame([row])
    if path.is_file():
        old = pd.read_csv(path)
        old = old[old["run_id"] != row["run_id"]]
        new = pd.concat([old, new], ignore_index=True, sort=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.gettempdir()) / f"role3_{path.name}"
    new.to_csv(tmp, index=False)
    copy_with_retry(tmp, path)


def read_log(out_root: str | Path, include_smoke_tests: bool = False) -> pd.DataFrame:
    path = role3_dirs(out_root)[0] / LOG_NAME
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if not include_smoke_tests and "smoke_test" in df:
        df = df[~df["smoke_test"].astype(bool)]
    return df.reset_index(drop=True)


def already_done(out_root: str | Path, run_id: str) -> bool:
    log = read_log(out_root)
    return not log.empty and bool((log["run_id"] == run_id).any())


def best_config(out_root: str | Path, phases: list[str] | None = None, metric: str = SELECTION_METRIC,
                min_params_note: bool = False) -> tuple[str, dict[str, Any]]:
    """(run_id, config) of the run with the highest ``metric`` among ``phases`` (default: all)."""
    log = read_log(out_root)
    if phases:
        log = log[log["phase"].isin(phases)]
    if log.empty:
        raise ValueError("No matching runs in the experiment log yet.")
    top = log.sort_values(metric, ascending=False).iloc[0]
    return str(top["run_id"]), config_from_json(top["config_json"])


def summary_table(out_root: str | Path, phases: list[str] | None = None) -> pd.DataFrame:
    """Compact comparison table for notebooks and the report."""
    log = read_log(out_root)
    if phases:
        log = log[log["phase"].isin(phases)]
    cols = ["phase", "tag", "cfg_train_manifest", "cfg_n_pools", "cfg_global_pool", "cfg_learning_rate",
            "cfg_batch_size", "cfg_optimizer", "cfg_dropout_rate", "cfg_monitor", "cfg_patience",
            "cfg_augmentation", "cfg_class_weight", "epochs_run", "best_epoch", "train_eval_accuracy",
            "val_loss", "val_accuracy", "val_precision", "val_recall", "val_f1", "val_roc_auc",
            "val_pr_auc", "val_prob_std", "minutes"]
    cols = [c for c in cols if c in log.columns]
    return log[cols].sort_values(["phase", "val_roc_auc"], ascending=[True, False]).reset_index(drop=True)


def export_best(out_root: str | Path, run_id: str, name: str = "role3_best") -> dict[str, str]:
    """Copy one run's model + feature extractor + handoff JSON to stable file names for Roles 5 and 6."""
    results_root, ckpt_root = role3_dirs(out_root)
    dest = ckpt_root / "best"
    dest.mkdir(parents=True, exist_ok=True)
    files = {
        "model": (ckpt_root / run_id / "best.keras", dest / f"{name}_cnn.keras"),
        "feature_extractor": (ckpt_root / run_id / "feature_extractor.keras", dest / f"{name}_feature_extractor.keras"),
        "handoff": (results_root / run_id / "handoff.json", dest / f"{name}_handoff.json"),
        "config": (results_root / run_id / "config.json", dest / f"{name}_config.json"),
    }
    for src, dst in files.values():
        copy_with_retry(src, dst)
    return {k: str(v[1]) for k, v in files.items()}


# ---------------------------------------------------------------------------
# Plots and handoff
# ---------------------------------------------------------------------------
def _plot_curves(hist: pd.DataFrame, best_epoch: int, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = np.arange(1, len(hist) + 1)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ep, hist["loss"], marker="o", label="train")
    ax[0].plot(ep, hist["val_loss"], marker="o", label="validation")
    ax[0].axhline(np.log(2), color="grey", ls=":", label="ln 2 = 0.693 (chance)")
    ax[0].set(title="Loss", xlabel="epoch")
    ax[1].plot(ep, hist["accuracy"], marker="o", label="train")
    ax[1].plot(ep, hist["val_accuracy"], marker="o", label="validation")
    ax[1].set(title="Accuracy (0.5 threshold)", xlabel="epoch", ylim=(0.3, 1.0))
    ax[2].plot(ep, hist["roc_auc"], marker="o", label="train")
    ax[2].plot(ep, hist["val_roc_auc"], marker="o", label="validation")
    ax[2].set(title="ROC-AUC (0.5 = chance)", xlabel="epoch", ylim=(0.4, 1.0))
    for a in ax:
        a.axvline(best_epoch, color="green", ls="--", alpha=0.5, label="saved epoch" if a is ax[0] else None)
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _write_handoff(path: Path, run_id: str, cfg: Mapping[str, Any], row: Mapping[str, Any], model, extractor,
                   model_path: Path, extractor_path: Path) -> None:
    handoff = {
        "run_id": run_id,
        "model_file": str(model_path), "feature_extractor_file": str(extractor_path),
        "input_shape_height_width_channels": list(cfg["input_shape"]),
        "input_pixel_range": "0-255 (the model divides by 255 internally; do not rescale first)",
        "output": "one sigmoid value per image = probability of smoke (label 1)",
        "feature_vector_layer": smoke_cnn.FEATURE_LAYER,
        "feature_vector_length": int(extractor.output.shape[-1]),
        "total_parameters": int(model.count_params()),
        "architecture": row["architecture"],
        "trained_on": f"train split, manifest '{cfg['train_manifest']}' ({row['train_rows']} images); "
                      "validation split used for checkpoint selection; test split NOT used",
        "test_split_used": False,
        "config": json.loads(config_to_json(cfg)),
        "validation_metrics_at_0.5": {k: row[k] for k in row if k.startswith("val_") and isinstance(row[k], (int, float))},
    }
    path.write_text(json.dumps(handoff, indent=2, default=str))


# keep the baseline loader signature available for teammates who only need to open the files
def load_model_and_extractor(model_path: str | Path, extractor_path: str | Path):
    import keras
    return keras.models.load_model(model_path, compile=False), keras.models.load_model(extractor_path, compile=False)