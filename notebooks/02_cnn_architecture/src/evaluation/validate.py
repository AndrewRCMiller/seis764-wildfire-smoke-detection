"""Validation-only analysis of a predictions CSV (no TensorFlow needed).

Produces, for the VALIDATION split only:
* precision-recall and ROC curves (PR is more informative when smoke is rare)
* a confusion matrix at one threshold
* a threshold table (0.1 ... 0.9) plus the highest threshold that reaches the
  recall target
* per-event summaries
* recall by minutes since the first visible smoke (0-5, 5-10, 10-20, 20+)

IMPORTANT: this helps Role 2 and Role 3 understand the model. The final
threshold and the single test-set evaluation belong to the team process
(Role 6). This script refuses any file containing test-split rows.

Command line:
    python -m src.evaluation.validate --predictions results/metrics/predictions_<run>_validation.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (average_precision_score, confusion_matrix,  # noqa: E402
                             precision_recall_curve, roc_auc_score, roc_curve)

MINUTE_BINS = [0, 5, 10, 20, np.inf]
MINUTE_LABELS = ["0-5 min", "5-10 min", "10-20 min", "20+ min"]
OWNERSHIP_NOTE = ("Validation analysis only. The final decision threshold and the one-time "
                  "test-set evaluation belong to the team process (Role 6).")


def _counts(y: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    tp = int(((flagged == 1) & (y == 1)).sum())
    fp = int(((flagged == 1) & (y == 0)).sum())
    tn = int(((flagged == 0) & (y == 0)).sum())
    fn = int(((flagged == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if precision == precision and recall == recall and precision + recall else float("nan"))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision,
            "recall": recall, "false_positive_rate": fpr, "f1": f1}


def threshold_table(y: np.ndarray, p: np.ndarray,
                    thresholds: list[float] | None = None) -> pd.DataFrame:
    """Precision, recall, false-positive rate and F1 at several thresholds."""
    thresholds = thresholds or [round(t, 1) for t in np.arange(0.1, 1.0, 0.1)]
    rows = [{"threshold": t, **_counts(y, (p >= t).astype(int))} for t in thresholds]
    return pd.DataFrame(rows)


def threshold_for_recall(y: np.ndarray, p: np.ndarray, target: float) -> dict[str, float] | None:
    """Highest threshold whose recall is still >= target (keeps precision as high as possible)."""
    if y.sum() == 0:
        return None
    precision, recall, thresholds = precision_recall_curve(y, p)
    ok = np.where(recall[:-1] >= target)[0]
    if len(ok) == 0:
        return None
    i = ok[-1]
    return {"threshold": float(thresholds[i]), "precision": float(precision[i]),
            "recall": float(recall[i]), "recall_target": target}


def recall_by_minutes(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Recall for smoke frames grouped by minutes since first visible smoke."""
    smoke = df[df["true_label"] == 1].copy()
    smoke["minutes"] = smoke["offset_s"].astype(float) / 60.0
    smoke["bin"] = pd.cut(smoke["minutes"], bins=MINUTE_BINS, labels=MINUTE_LABELS, right=False)
    smoke["detected"] = (smoke["predicted_probability"] >= threshold).astype(int)
    out = smoke.groupby("bin", observed=False).agg(frames=("detected", "size"),
                                                   detected=("detected", "sum"))
    out["recall"] = out["detected"] / out["frames"].replace(0, np.nan)
    return out.reset_index()


def per_event_summary(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """One row per fire event: frames, recall, false-positive rate, first flag.

    ``first_flagged_offset_s`` is the earliest smoke frame (offset >= 0) the
    model flags at this threshold, using a single-frame rule. It is a
    diagnostic, NOT the team's official time-to-detection (Role 6 defines that).
    """
    rows = []
    for event, g in df.groupby("event_group_id"):
        flagged = (g["predicted_probability"] >= threshold).astype(int)
        smoke, clear = g["true_label"] == 1, g["true_label"] == 0
        hits = g[smoke & (flagged == 1)]
        rows.append({
            "event_group_id": event,
            "frames": len(g),
            "smoke_frames": int(smoke.sum()),
            "recall": float(flagged[smoke].mean()) if smoke.any() else np.nan,
            "false_positive_rate": float(flagged[clear].mean()) if clear.any() else np.nan,
            "mean_prob_smoke": float(g.loc[smoke, "predicted_probability"].mean()) if smoke.any() else np.nan,
            "mean_prob_no_smoke": float(g.loc[clear, "predicted_probability"].mean()) if clear.any() else np.nan,
            "first_flagged_offset_s": float(hits["offset_s"].min()) if len(hits) else np.nan,
        })
    return pd.DataFrame(rows).sort_values("recall", na_position="last")


def _plot_curves(y: np.ndarray, p: np.ndarray, out_dir: Path) -> dict[str, str]:
    paths = {}
    precision, recall, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision)
    ax.axhline(y.mean(), linestyle="--", color="grey", label=f"no-skill = {y.mean():.2f}")
    ax.set(xlabel="recall", ylabel="precision", title="Precision-recall (validation)")
    ax.legend()
    fig.tight_layout()
    paths["pr_curve"] = str(out_dir / "pr_curve.png")
    fig.savefig(paths["pr_curve"], dpi=150)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set(xlabel="false-positive rate", ylabel="true-positive rate (recall)",
           title="ROC (validation)")
    fig.tight_layout()
    paths["roc_curve"] = str(out_dir / "roc_curve.png")
    fig.savefig(paths["roc_curve"], dpi=150)
    plt.close(fig)
    return paths


def _plot_confusion(cm: np.ndarray, threshold: float, out_path: Path) -> str:
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center")
    ax.set_xticks([0, 1], labels=["no smoke", "smoke"])
    ax.set_yticks([0, 1], labels=["no smoke", "smoke"])
    ax.set(xlabel="predicted", ylabel="true", title=f"Validation, threshold {threshold}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def analyze_predictions(pred_csv: str | Path, out_dir: str | Path | None = None, *,
                        threshold: float = 0.5, recall_target: float = 0.9,
                        test_split: str = "test") -> dict[str, Any]:
    """Run the full validation analysis and write tables and figures."""
    pred_csv = Path(pred_csv)
    df = pd.read_csv(pred_csv)
    if (df["split"].astype(str) == test_split).any():
        raise PermissionError("This file contains test-split rows. Validation analysis never uses "
                              "the test set; the final test evaluation is the team's (Role 6).")
    out = Path(out_dir) if out_dir else pred_csv.parent / f"validation_{pred_csv.stem}"
    out.mkdir(parents=True, exist_ok=True)
    y = df["true_label"].astype(int).to_numpy()
    p = df["predicted_probability"].astype(float).to_numpy()

    report: dict[str, Any] = {"predictions_file": str(pred_csv), "rows": len(df),
                              "smoke_share": float(y.mean()), "note": OWNERSHIP_NOTE}
    if len(np.unique(y)) == 2:
        report["roc_auc"] = float(roc_auc_score(y, p))
        report["pr_auc_average_precision"] = float(average_precision_score(y, p))
        report["figures"] = _plot_curves(y, p, out)
    else:
        report["warning"] = "Only one class present; curves and AUC cannot be computed."
    flagged = (p >= threshold).astype(int)
    cm = confusion_matrix(y, flagged, labels=[0, 1])
    report["threshold"] = threshold
    report["at_threshold"] = _counts(y, flagged)
    report["confusion_matrix"] = {"labels": ["no smoke", "smoke"], "rows_true_cols_predicted": cm.tolist()}
    report.setdefault("figures", {})["confusion_matrix"] = _plot_confusion(cm, threshold, out / "confusion_matrix.png")
    report["threshold_for_recall_target"] = threshold_for_recall(y, p, recall_target)

    table = threshold_table(y, p)
    table.to_csv(out / "threshold_table.csv", index=False)
    minutes = recall_by_minutes(df, threshold)
    minutes.to_csv(out / "recall_by_minutes.csv", index=False)
    events = per_event_summary(df, threshold)
    events.to_csv(out / "per_event_summary.csv", index=False)
    report["tables"] = {"threshold_table": str(out / "threshold_table.csv"),
                        "recall_by_minutes": str(out / "recall_by_minutes.csv"),
                        "per_event_summary": str(out / "per_event_summary.csv")}

    from src.training.utils import write_json

    write_json(out / "validation_report.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    from src.training import config as config_mod
    from src.training import utils

    parser = argparse.ArgumentParser(description="Validation-only analysis of a predictions CSV.")
    parser.add_argument("--predictions", required=True, help="predictions_<run>_validation.csv")
    parser.add_argument("--config", default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--recall-target", type=float, default=None)
    args = parser.parse_args(argv)
    cfg = config_mod.load_config(args.config)
    ev = cfg.get("evaluation", {})
    report = analyze_predictions(
        args.predictions,
        threshold=args.threshold if args.threshold is not None else float(ev.get("threshold", 0.5)),
        recall_target=args.recall_target if args.recall_target is not None
        else float(ev.get("recall_target", 0.9)),
        test_split=cfg["data"].get("test_split", "test"))
    utils.tell(f"ROC-AUC {report.get('roc_auc')}, PR-AUC {report.get('pr_auc_average_precision')}")
    utils.tell(f"Tables and figures: {Path(report['tables']['threshold_table']).parent}")
    utils.tell(OWNERSHIP_NOTE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
