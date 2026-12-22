"""Write per-frame predictions in the team's Step 23 format (hand-off to Role 6).

Columns: event_group_id, camera_id, capture_epoch_s, true_label,
predicted_probability, model_name  (team guide Step 23)
plus image_path, sequence_id, offset_s, split, run_id  (added by Role 2 so
every row can be joined back to the manifest without ambiguity).

Predictions are made on the UNSHUFFLED evaluation stream (course CNN-2 p.16),
so row i of the output is row i of the manifest; this is verified before the
file is written.

The test split is refused unless --allow-test is given; each use is logged in
experiments/test_split_use.log because the test set is used only once.

Command line:
    python -m src.evaluation.predict --clean-data <folder>              # validation
    python -m src.evaluation.predict --split test --allow-test ...      # final, once
"""
from __future__ import annotations

import argparse
import getpass
import logging
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

log = logging.getLogger("role2.predict")

PRED_COLUMNS = [
    "event_group_id", "camera_id", "capture_epoch_s", "true_label",
    "predicted_probability", "model_name",
    "image_path", "sequence_id", "offset_s", "split", "run_id",
]


class TestSplitBlocked(PermissionError):
    """Raised when the test split is requested without --allow-test."""

    __test__ = False  # tell pytest this is not a test class


def check_split_allowed(split: str, cfg: Mapping[str, Any], allow_test: bool) -> None:
    """The test set is only used with an explicit, logged decision."""
    if split == cfg["data"].get("test_split", "test") and not allow_test:
        raise TestSplitBlocked("Predictions on the test split need --allow-test. The test set is "
                               "used once, for the team's final evaluation (Role 6).")


def build_prediction_frame(df: pd.DataFrame, probabilities: np.ndarray, run_id: str,
                           model_name: str = "CNN") -> pd.DataFrame:
    """Combine manifest rows and predicted probabilities, in manifest order."""
    probs = np.asarray(probabilities, dtype=float).reshape(-1)
    if len(probs) != len(df):
        raise ValueError(f"{len(probs)} predictions for {len(df)} rows: the order cannot be trusted.")
    out = pd.DataFrame({
        "event_group_id": df["event_group_id"].to_numpy(),
        "camera_id": df["camera_id"].to_numpy(),
        "capture_epoch_s": df["capture_epoch_s"].to_numpy(),
        "true_label": df["smoke_label"].astype(int).to_numpy(),
        "predicted_probability": probs,
        "model_name": model_name,
        "image_path": df["image_path"].astype(str).to_numpy(),
        "sequence_id": df["sequence_id"].to_numpy(),
        "offset_s": df["offset_s"].to_numpy(),
        "split": df["split"].to_numpy(),
        "run_id": run_id,
    })
    return out[PRED_COLUMNS]


def verify_alignment(pred_df: pd.DataFrame, manifest_df: pd.DataFrame) -> None:
    """Check row count, image order and labels against the manifest rows."""
    if len(pred_df) != len(manifest_df):
        raise ValueError(f"Row count mismatch: {len(pred_df)} predictions vs {len(manifest_df)} rows.")
    same_paths = (pred_df["image_path"].astype(str).to_numpy()
                  == manifest_df["image_path"].astype(str).to_numpy())
    if not same_paths.all():
        first = int(np.argmin(same_paths))
        raise ValueError(f"Prediction rows are not in manifest order (first mismatch at row {first}).")
    if not (pred_df["true_label"].to_numpy() == manifest_df["smoke_label"].astype(int).to_numpy()).all():
        raise ValueError("Labels in the predictions do not match the manifest.")


def log_test_use(experiments_dir: Path, run_id: str, model_path: str, out_path: Path) -> None:
    """Dated record of every use of the test split."""
    experiments_dir.mkdir(parents=True, exist_ok=True)
    from src.training.utils import now_stamp

    with open(experiments_dir / "test_split_use.log", "a", encoding="utf-8") as fh:
        fh.write(f"{now_stamp()}\tuser={getpass.getuser()}\trun={run_id}\tmodel={model_path}\t"
                 f"output={out_path}\n")


def predict_split(model_path: str | Path, source: Any, cfg: Mapping[str, Any], *,
                  split: str | None = None, run_id: str = "unknown",
                  allow_test: bool = False, out_dir: str | Path | None = None) -> Path:
    """Predict every frame of one split and write the CSV. Returns its path."""
    import keras

    from src.training import config as config_mod
    from src.training.data import images_only, make_eval_dataset

    split = split or cfg["data"]["val_split"]
    check_split_allowed(split, cfg, allow_test)
    df = source.split_frame(split)
    model = keras.models.load_model(model_path)
    probabilities = model.predict(images_only(make_eval_dataset(df, cfg)), verbose=0)
    pred_df = build_prediction_frame(df, probabilities, run_id)
    verify_alignment(pred_df, df)

    dirs = config_mod.resolve_output_dirs(cfg)
    out_folder = Path(out_dir) if out_dir else dirs["metrics_dir"]
    out_folder.mkdir(parents=True, exist_ok=True)
    out_path = out_folder / f"predictions_{run_id}_{split}.csv"
    pred_df.to_csv(out_path, index=False)
    if split == cfg["data"].get("test_split", "test"):
        log_test_use(dirs["experiments_dir"], run_id, str(model_path), out_path)
    log.info("Wrote %d predictions to %s", len(pred_df), out_path)
    return out_path


def main(argv: list[str] | None = None) -> int:
    from src.training import config as config_mod
    from src.training import utils
    from src.training.data_access import CleanDataError, add_data_arguments, get_clean_data_from_args

    parser = argparse.ArgumentParser(description="Write per-frame predictions (Step 23 format).")
    add_data_arguments(parser)
    parser.add_argument("--run-dir", help="Run folder (default: most recent run).")
    parser.add_argument("--model", help="A .keras file to use instead of the run's best model.")
    parser.add_argument("--split", default=None, help="Split to predict (default: validation).")
    parser.add_argument("--allow-test", action="store_true", help="Allow the test split (used once).")
    args = parser.parse_args(argv)
    utils.setup_logging()
    cfg = config_mod.load_config(args.config, args.override)
    split = args.split or cfg["data"]["val_split"]
    try:
        check_split_allowed(split, cfg, args.allow_test)
    except TestSplitBlocked as exc:
        utils.tell(str(exc))
        return 2
    dirs = config_mod.resolve_output_dirs(cfg)
    run_dir = Path(args.run_dir) if args.run_dir else utils.latest_run_dir(dirs["experiments_dir"])
    if args.model:
        model_path, run_id = args.model, Path(args.model).parent.name
    elif run_dir is not None:
        info = utils.load_run_info(run_dir)
        model_path, run_id = info["best_model"], info["run_id"]
    else:
        utils.tell("No trained model found. Train first, or pass --model <file.keras>.")
        return 2
    include_test = split == cfg["data"].get("test_split", "test")
    try:
        source = get_clean_data_from_args(args, cfg, include_test=include_test, offer_local_copy=False)
    except CleanDataError as exc:
        utils.tell(f"DATA PROBLEM: {exc}")
        return 2
    out = predict_split(model_path, source, cfg, split=split, run_id=run_id, allow_test=args.allow_test)
    utils.tell(f"Predictions saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
