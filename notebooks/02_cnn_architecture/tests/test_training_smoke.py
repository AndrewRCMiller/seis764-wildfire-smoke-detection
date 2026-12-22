"""Slow end-to-end tests (run with: pytest -m slow). Need TensorFlow."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from conftest import needs_tf

pytestmark = [pytest.mark.slow, needs_tf]


def test_tiny_batch_can_be_memorized(test_cfg):
    """If 32 easy images cannot be memorized, something is broken (labels,
    pipeline, learning rate or architecture). Dropout off on purpose."""
    from src.models import cnn

    test_cfg["model"]["dropout_rate"] = 0.0
    rng = np.random.default_rng(0)
    x = rng.uniform(0.3, 0.5, (32, 64, 64, 3)).astype("float32")
    y = np.array([0, 1] * 16, dtype="float32").reshape(-1, 1)
    x[1::2, 20:44, 20:44, :] += 0.4          # smoke-like bright patch on the positives
    model, _ = cnn.build_and_compile(test_cfg)
    history = model.fit(x, y, epochs=60, batch_size=8, verbose=0)
    final_loss = history.history["loss"][-1]
    final_acc = history.history["accuracy"][-1]
    assert final_loss < 0.1 or final_acc == 1.0, (final_loss, final_acc)


def test_launcher_train_end_to_end(clean_dataset_dir, tmp_path):
    import run_role2

    overrides = [
        "data.input_height=64", "data.input_width=64", "training.batch_size=8",
        "training.epochs=2", f"output.model_dir={tmp_path / 'models'}",
        f"output.experiments_dir={tmp_path / 'experiments'}",
        f"output.figures_dir={tmp_path / 'figures'}", f"output.metrics_dir={tmp_path / 'metrics'}",
    ]
    argv = ["train", "--clean-data", str(clean_dataset_dir), "--yes", "--no-prompt"]
    for item in overrides:
        argv += ["--override", item]
    assert run_role2.main(argv) == 0

    run_dir = next((tmp_path / "experiments" / "runs").iterdir())
    for name in ("config.yaml", "data_source.json", "summary.txt", "params.json",
                 "versions.json", "history.csv", "metrics.json", "run_info.json"):
        assert (run_dir / name).is_file(), name
    info = json.loads((run_dir / "run_info.json").read_text())
    for key in ("best_model", "last_model", "extractor"):
        assert Path(info[key]).is_file(), key
    assert (tmp_path / "experiments" / "experiment_log.csv").is_file()
    data_source = json.loads((run_dir / "data_source.json").read_text())
    assert data_source["dataset_version"] == "figlib-clean-synthetic-v1"
