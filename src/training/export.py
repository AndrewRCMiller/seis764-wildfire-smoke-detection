"""Final-model export helpers for Roles 5 and 6.

``write_test_predictions`` is the ONLY place the test split is read. Run it once, after the
model is frozen, never to tune anything (see results/evaluation/prediction_handoff_instructions.txt).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.training import batching

REQUIRED_COLUMNS = ["evaluation_key", "sequence_id", "camera_id", "capture_epoch_s", "image_filename",
                    "predicted_probability"]


def write_test_predictions(model_path: str | Path, metadata_dir: str | Path, project_dir: str | Path,
                           out_csv: str | Path, batch_size: int = 32,
                           manifest_csv: str | Path | None = None) -> pd.DataFrame:
    """Predict P(smoke) for every row of test_evaluation_manifest.csv and save cnn_predictions.csv."""
    import keras

    if manifest_csv is None:  # repo layout: data/metadata -> ../../results/evaluation
        manifest_csv = Path(metadata_dir).parent.parent / "results" / "evaluation" / "test_evaluation_manifest.csv"
    manifest = pd.read_csv(manifest_csv)
    df = batching.load_metadata(metadata_dir)
    test = df[df["_split"] == "test"].copy()
    test["evaluation_key"] = test["sequence_id"] + "||" + test["image_filename"]
    test = test.set_index("evaluation_key").loc[manifest["evaluation_key"]].reset_index()
    paths = batching.resolve_image_paths(test, project_dir)
    x = batching.load_images(paths, label="test")
    model = keras.models.load_model(model_path, compile=False)
    probs = np.concatenate([np.asarray(model.predict_on_batch(x[i:i + batch_size].astype(np.float32))).reshape(-1)
                            for i in range(0, len(x), batch_size)])
    out = manifest[["evaluation_key", "sequence_id", "camera_id", "capture_epoch_s", "image_filename"]].copy()
    out["predicted_probability"] = probs
    assert list(out.columns) == REQUIRED_COLUMNS
    assert out["evaluation_key"].is_unique and len(out) == len(manifest)
    assert out["predicted_probability"].between(0, 1).all()
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out
