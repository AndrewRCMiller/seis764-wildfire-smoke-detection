"""Evaluation and diagram tools that work without TensorFlow.

(An addition to the master prompt's test list: validate.py, shortcut_check.py,
zcode_tsne.py and the diagram text are plain Python, so they are tested here.)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.predict import build_prediction_frame
from src.evaluation.validate import analyze_predictions, threshold_table
from src.models.diagram import expected_layer_table, make_diagrams, mermaid_diagram
from src.training import config as config_mod


@pytest.fixture
def val_predictions(source, tmp_path):
    val = source.split_frame("validation")
    rng = np.random.default_rng(0)
    probs = np.clip(0.25 + 0.5 * val["smoke_label"].to_numpy() + rng.normal(0, 0.15, len(val)), 0, 1)
    path = tmp_path / "predictions_run_validation.csv"
    build_prediction_frame(val, probs, run_id="run").to_csv(path, index=False)
    return path


def test_validation_analysis_writes_tables_and_figures(val_predictions, tmp_path):
    report = analyze_predictions(val_predictions, tmp_path / "out", threshold=0.5, recall_target=0.9)
    assert 0.0 <= report["roc_auc"] <= 1.0
    for key in ("pr_curve", "roc_curve", "confusion_matrix"):
        assert (tmp_path / "out" / f"{key}.png").is_file()
    table = pd.read_csv(tmp_path / "out" / "threshold_table.csv")
    assert len(table) == 9 and {"precision", "recall", "false_positive_rate", "f1"} <= set(table.columns)
    minutes = pd.read_csv(tmp_path / "out" / "recall_by_minutes.csv")
    assert minutes["frames"].sum() == 12          # all validation smoke frames, binned by minutes
    events = pd.read_csv(tmp_path / "out" / "per_event_summary.csv")
    assert len(events) == 2
    saved = json.loads((tmp_path / "out" / "validation_report.json").read_text())
    assert "Role 6" in saved["note"]


def test_validation_analysis_refuses_test_rows(val_predictions, tmp_path):
    df = pd.read_csv(val_predictions)
    df.loc[0, "split"] = "test"
    df.to_csv(val_predictions, index=False)
    with pytest.raises(PermissionError, match="test"):
        analyze_predictions(val_predictions, tmp_path / "out")


def test_threshold_table_counts_are_consistent():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    row = threshold_table(y, p, [0.5]).iloc[0]
    assert (row.tp, row.fp, row.tn, row.fn) == (1, 1, 1, 1)
    assert row.precision == 0.5 and row.recall == 0.5 and row.false_positive_rate == 0.5


def test_shortcut_check_runs_on_clean_data(source, test_cfg, tmp_path):
    from src.evaluation.shortcut_check import run_shortcut_check

    result = run_shortcut_check(source, test_cfg, tmp_path)
    for key in ("brightness_only", "rgb_channel_means"):
        assert 0.0 <= result[key]["validation_roc_auc"] <= 1.0
    assert (tmp_path / "shortcut_check.json").is_file()


def test_tsne_from_npz_writes_a_figure(tmp_path):
    from src.evaluation.zcode_tsne import tsne_from_npz

    rng = np.random.default_rng(0)
    n = 40
    labels = np.array([0, 1] * (n // 2))
    np.savez_compressed(tmp_path / "z.npz", zcodes=rng.normal(size=(n, 128)) + labels[:, None],
                        smoke_label=labels, camera_id=np.array(["a", "b"] * (n // 2)),
                        capture_epoch_s=np.arange(n) * 60 + 1_560_000_000,
                        image_path=np.array([f"img_{i}.jpg" for i in range(n)]))
    out = tsne_from_npz(tmp_path / "z.npz", tmp_path / "tsne.png", max_points=30)
    assert out.is_file()


def test_diagram_text_outputs_without_keras(tmp_path):
    cfg = config_mod.load_config()
    rows = expected_layer_table(cfg)
    assert sum(r["params"] for r in rows) == 303_761
    assert [r["output"] for r in rows if r["layer"] == "b4_pool"] == ["14x14x128"]
    text = mermaid_diagram(cfg)
    assert "Feature extractor (shared with Role 5)" in text and "303,761" in text
    result = make_diagrams(cfg, out_dir=tmp_path)
    assert (tmp_path / "architecture_shapes.md").is_file()
    assert (tmp_path / "architecture_mermaid.md").is_file()
    assert result["shape_table"].endswith("architecture_shapes.md")
