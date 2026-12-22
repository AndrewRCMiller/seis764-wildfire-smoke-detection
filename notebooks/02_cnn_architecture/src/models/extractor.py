"""Feature-extractor hand-off to Role 5 (CNN-LSTM).

What Role 5 receives (see docs/role2/FEATURE_EXTRACTOR_CONTRACT.md):
* ``smoke_feature_extractor.keras``: one frame -> 128-number Z-code, taken
  after global average pooling (course CNN-4 p.11: pooled Z-codes are the
  robust choice as input to another network such as an RNN).
* ``zcodes_<split>.npz``: pre-computed Z-codes for every frame, keyed by
  image_path in manifest order (useful for weights option 2).

Course CNN-3 pp.16-21 describes the three ways to reuse a trained CNN, which
map onto the team's weights options:
  option 1  same design, trained separately  -> call build_feature_extractor()
  option 2  frozen trained extractor         -> load_extractor(path, trainable=False)
  option 3  fine-tune the trained extractor  -> load_extractor(path, trainable=True),
            and call it with training=False so BatchNorm keeps its statistics.

Command line:
    python -m src.models.extractor --run-dir experiments/runs/<run_id> --clean-data <folder>
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Mapping

import keras
import numpy as np
import pandas as pd
from keras import layers

from src.models.cnn import EXTRACTOR_NAME, get_extractor

log = logging.getLogger("role2.extractor")
ZCODE_COLUMNS = ("image_path", "event_group_id", "sequence_id", "camera_id",
                 "capture_epoch_s", "offset_s", "smoke_label", "split")


def save_extractor(model: keras.Model, path: str | Path) -> Path:
    """Save the extractor part of a full model (or an extractor) as .keras."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    get_extractor(model).save(out)
    return out


def load_extractor(path: str | Path, trainable: bool = False) -> keras.Model:
    """Load the saved extractor; freeze it unless ``trainable`` is True.

    Freezing = ``model.trainable = False`` (course CNN-3 pp.23, 36). A frozen
    Keras BatchNormalization layer always runs in inference mode, so its
    moving mean and variance do not change during Role 5's training.
    """
    extractor = keras.models.load_model(path, compile=False)
    if extractor.name != EXTRACTOR_NAME:
        log.warning("Loaded model is named %s, expected %s.", extractor.name, EXTRACTOR_NAME)
    extractor.trainable = bool(trainable)
    return extractor


def freeze(extractor: keras.Model) -> keras.Model:
    """Freeze all extractor weights (weights option 2)."""
    extractor.trainable = False
    return extractor


def wrap_for_sequences(extractor: keras.Model, seq_len: int = 5) -> keras.Model:
    """SHAPE CHECK ONLY: apply the extractor to each of ``seq_len`` frames.

    (batch, 5, H, W, 3) -> (batch, 5, 128). Role 5 owns the real CNN-LSTM;
    this exists so both roles can test that the hand-off fits.
    """
    frame_shape = tuple(int(d) for d in extractor.inputs[0].shape[1:])
    frames = keras.Input(shape=(seq_len, *frame_shape), name="frames")
    zcodes = layers.TimeDistributed(extractor, name="per_frame_extractor")(frames)
    return keras.Model(frames, zcodes, name="sequence_shape_check")


def compute_zcodes(extractor: keras.Model, df: pd.DataFrame, cfg: Mapping[str, Any],
                   out_path: str | Path) -> dict[str, Any]:
    """Z-code for every row of ``df`` (manifest order) saved to ``.npz``.

    Same idea as the course's ``Z_Mdl.predict(X)`` (CNN-3 p.18, CNN-4 p.5).
    """
    from src.training.data import images_only, make_eval_dataset

    ds = images_only(make_eval_dataset(df, cfg))
    zcodes = extractor.predict(ds, verbose=0)
    if zcodes.shape[0] != len(df):
        raise RuntimeError(f"Got {zcodes.shape[0]} Z-codes for {len(df)} rows; order cannot be trusted.")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = {c: df[c].to_numpy() for c in ZCODE_COLUMNS if c in df.columns}
    columns["image_path"] = df["image_path"].astype(str).to_numpy()
    np.savez_compressed(out, zcodes=zcodes.astype("float32"), **columns)
    log.info("Saved %s Z-codes of length %d to %s", len(df), zcodes.shape[1], out)
    return {"path": out, "rows": int(zcodes.shape[0]), "dim": int(zcodes.shape[1])}


def export_for_role5(model_path: str | Path, source: Any, cfg: Mapping[str, Any],
                     out_dir: str | Path, splits: list[str] | None = None,
                     allow_test: bool = False) -> dict[str, Any]:
    """Save the extractor and Z-code files for the chosen splits."""
    data_cfg = cfg["data"]
    splits = splits or [data_cfg["train_split"], data_cfg["val_split"]]
    if data_cfg.get("test_split", "test") in splits and not allow_test:
        raise PermissionError("Z-codes for the test split need --allow-test (test data is used once).")
    out = Path(out_dir)
    model = keras.models.load_model(model_path)
    extractor = get_extractor(model)
    result: dict[str, Any] = {"extractor": str(save_extractor(model, out / "smoke_feature_extractor.keras")),
                              "zcodes": {}}
    for split in splits:
        info = compute_zcodes(extractor, source.split_frame(split), cfg, out / f"zcodes_{split}.npz")
        result["zcodes"][split] = {"path": str(info["path"]), "rows": info["rows"], "dim": info["dim"]}
    return result


def main(argv: list[str] | None = None) -> int:
    from src.training import config as config_mod
    from src.training import utils
    from src.training.data_access import CleanDataError, add_data_arguments, get_clean_data_from_args

    parser = argparse.ArgumentParser(description="Export the feature extractor and Z-codes for Role 5.")
    add_data_arguments(parser)
    parser.add_argument("--run-dir", help="Run folder (default: most recent run).")
    parser.add_argument("--split", action="append", help="Split(s) to export (default: train and validation).")
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args(argv)
    utils.setup_logging()
    cfg = config_mod.load_config(args.config, args.override)
    dirs = config_mod.resolve_output_dirs(cfg)
    run_dir = Path(args.run_dir) if args.run_dir else utils.latest_run_dir(dirs["experiments_dir"])
    if run_dir is None:
        utils.tell("No trained run found. Train first: python run_role2.py train")
        return 2
    info = utils.load_run_info(run_dir)
    include_test = bool(args.allow_test and args.split and cfg["data"]["test_split"] in args.split)
    try:
        source = get_clean_data_from_args(args, cfg, include_test=include_test, offer_local_copy=False)
    except CleanDataError as exc:
        utils.tell(f"DATA PROBLEM: {exc}")
        return 2
    result = export_for_role5(info["best_model"], source, cfg, Path(info["checkpoint_dir"]) / "role5_export",
                              args.split, args.allow_test)
    utils.write_json(Path(run_dir) / "role5_export.json", result)
    utils.tell(f"Exported for Role 5: {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
