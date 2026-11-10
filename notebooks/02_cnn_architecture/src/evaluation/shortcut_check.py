"""Lighting-shortcut check: can brightness alone predict the label?

Why: in every FIgLib sequence all no-smoke frames come BEFORE all smoke
frames, so light changes over those ~80 minutes. If plain brightness
predicts the label well, a CNN could "cheat" by learning time of day
instead of smoke (a shortcut).

Method: compute each image's mean brightness and mean red/green/blue on a
small thumbnail, fit a logistic regression on the training split (scaled
features, like a scikit-learn pipeline), and report ROC-AUC on validation.

How to read the ROC-AUC (no pass/fail rule is claimed):
  ~0.5      brightness carries little label information
  well >0.5 lighting differs systematically between smoke and no-smoke
            frames: investigate (time-of-day analysis, feature maps)

No TensorFlow needed. Command line:
    python -m src.evaluation.shortcut_check --clean-data <folder>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

INTERPRETATION = ("ROC-AUC near 0.5 means brightness alone carries little label information. "
                  "Values well above 0.5 mean lighting differs systematically between smoke and "
                  "no-smoke frames, so the CNN could use lighting as a shortcut — a reason to "
                  "investigate, not a pass/fail test.")


def brightness_features(paths: list[str], size: int = 64) -> np.ndarray:
    """Per image: [mean gray, mean red, mean green, mean blue] on a thumbnail (0-1)."""
    rows = []
    for p in paths:
        with Image.open(p) as img:
            small = img.convert("RGB").resize((size, size))
            arr = np.asarray(small, dtype=np.float32) / 255.0
        rows.append([arr.mean(), *arr.reshape(-1, 3).mean(axis=0)])
    return np.array(rows)


def _sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n=n, random_state=seed)


def run_shortcut_check(source: Any, cfg: Mapping[str, Any], out_dir: str | Path | None = None, *,
                       max_per_split: int = 3000, seed: int = 42) -> dict[str, Any]:
    """Fit brightness-only models on training images; score validation images."""
    data_cfg = cfg["data"]
    train = _sample(source.split_frame(data_cfg["train_split"]), max_per_split, seed)
    val = _sample(source.split_frame(data_cfg["val_split"]), max_per_split, seed)
    x_train, x_val = brightness_features(train["abs_path"].tolist()), brightness_features(val["abs_path"].tolist())
    y_train, y_val = train["smoke_label"].astype(int).to_numpy(), val["smoke_label"].astype(int).to_numpy()
    result: dict[str, Any] = {"train_images": len(train), "validation_images": len(val),
                              "interpretation": INTERPRETATION}
    for name, columns in (("brightness_only", [0]), ("rgb_channel_means", [1, 2, 3])):
        if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
            result[name] = None
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(x_train[:, columns], y_train)
        result[name] = {"validation_roc_auc": round(float(roc_auc_score(y_val, model.predict_proba(x_val[:, columns])[:, 1])), 4)}
    result["mean_brightness"] = {
        "train_smoke": float(x_train[y_train == 1, 0].mean()) if (y_train == 1).any() else None,
        "train_no_smoke": float(x_train[y_train == 0, 0].mean()) if (y_train == 0).any() else None,
    }
    if out_dir is not None:
        from src.training.utils import write_json

        write_json(Path(out_dir) / "shortcut_check.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    from src.training import config as config_mod
    from src.training import utils
    from src.training.data_access import CleanDataError, add_data_arguments, get_clean_data_from_args

    parser = argparse.ArgumentParser(description="Brightness-only baseline (lighting shortcut check).")
    add_data_arguments(parser)
    args = parser.parse_args(argv)
    utils.setup_logging()
    cfg = config_mod.load_config(args.config, args.override)
    try:
        source = get_clean_data_from_args(args, cfg, offer_local_copy=False)
    except CleanDataError as exc:
        utils.tell(f"DATA PROBLEM: {exc}")
        return 2
    dirs = config_mod.resolve_output_dirs(cfg)
    result = run_shortcut_check(source, cfg, dirs["metrics_dir"],
                                max_per_split=int(cfg.get("evaluation", {}).get("shortcut_max_images_per_split", 3000)),
                                seed=int(cfg.get("seed", 42)))
    utils.tell(f"Brightness-only ROC-AUC: {result['brightness_only']}; "
               f"RGB-means ROC-AUC: {result['rgb_channel_means']}")
    utils.tell(INTERPRETATION)
    return 0


if __name__ == "__main__":
    sys.exit(main())
