#!/usr/bin/env python
"""Role 2 launcher — custom CNN for wildfire smoke detection (SEIS 764, Team A).

START HERE
    python run_role2.py            # asks where the clean data is, checks it, shows a menu
    %run run_role2.py              # the same, inside Colab or Jupyter

NO QUESTIONS (scripts, Role 3 experiment sweeps, CI)
    python run_role2.py train --clean-data /path/to/clean_data --yes
    python run_role2.py quick-train --clean-data /path/to/clean_data --yes
    python run_role2.py predict --clean-data /path --yes          # validation predictions
    python run_role2.py summary | diagram | benchmark             # no data needed

Every command accepts --config, --override section.key=value, --no-prompt,
--yes and --debug. See docs/role2/README.md for the full list.
"""
from __future__ import annotations

import argparse
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training import config as config_mod  # noqa: E402
from src.training import utils  # noqa: E402
from src.training.data_access import (CleanDataError, CleanDataSource,  # noqa: E402
                                      add_data_arguments, get_clean_data, get_clean_data_from_args)

WELCOME = """
==============================================================================
 ROLE 2 — CUSTOM CNN (from scratch) FOR WILDFIRE SMOKE DETECTION
 SEIS 764 Team A · single-image model (Model A) · feeds the CNN-LSTM (Role 5)
==============================================================================
 First, the program needs Role 1's CLEANED dataset: a folder containing the
 manifest (images.csv) and the images. It will check the data (read-only),
 show a summary, and ask before continuing. Nothing in that folder is changed.
"""

MENU = [
    ("1", "Check the clean data again (full file check)", "check"),
    ("2", "Show model summary and parameter counts", "summary"),
    ("3", "Draw the architecture diagram", "diagram"),
    ("4", "Quick training run (a few fire events, 2 epochs)", "quick-train"),
    ("5", "Full training run", "train"),
    ("6", "Write validation predictions", "predict"),
    ("7", "Validation analysis (curves, threshold table)", "validate"),
    ("8", "Export the feature extractor and Z-codes for Role 5", "export"),
    ("9", "Visualize feature maps", "feature-maps"),
    ("10", "Benchmark inference speed", "benchmark"),
    ("11", "Change the clean-data location", "change-data"),
    ("0", "Quit", "quit"),
]
NEEDS_DATA = {"check", "quick-train", "train", "predict", "export", "feature-maps", "shortcut-check"}


@dataclass
class Session:
    """What the launcher remembers between menu choices."""

    cfg: dict[str, Any]
    args: argparse.Namespace
    interactive: bool
    source: CleanDataSource | None = None
    run_dir: Path | None = None
    predictions: dict[str, Path] = field(default_factory=dict)

    @property
    def debug(self) -> bool:
        return bool(getattr(self.args, "debug", False))

    def confirm(self, title: str, details: list[str]) -> bool:
        """Describe what will happen, then ask (skipped with --yes)."""
        utils.tell(f"\n{title}")
        for line in details:
            utils.tell(f"  - {line}")
        return utils.ask_yes_no("Continue?", True, interactive=self.interactive,
                                assume_yes=self.args.yes)

    def ensure_data(self, *, include_test: bool = False, full_check: bool = False) -> CleanDataSource:
        """Find and check the clean data once; reuse it afterwards.

        ``full_check`` re-checks every file (menu option 1). A later call that
        needs the test split reloads the data with the test split included.
        """
        if self.source is not None and not full_check and (self.source.includes_test or not include_test):
            return self.source
        previous = self.source
        if previous is None:
            self.source = get_clean_data_from_args(self.args, self.cfg, interactive=self.interactive,
                                                   include_test=include_test)
        else:  # same folder as before; do not ask for the location again
            self.source = get_clean_data(
                self.cfg, cli_path=str(previous.clean_data_dir), cli_manifest=str(previous.manifest_path),
                cli_splits=str(previous.splits_file) if previous.splits_file else None,
                interactive=self.interactive, assume_yes=self.args.yes,
                quick_check=False if full_check else self.args.quick_check,
                include_test=include_test, offer_local_copy=False)
            self.source.location_source = previous.location_source
        return self.source

    def current_run(self) -> Path:
        """The run chosen with --run-dir, the one trained in this session, or the latest."""
        if getattr(self.args, "run_dir", None):
            return Path(self.args.run_dir)
        if self.run_dir is not None:
            return self.run_dir
        dirs = config_mod.resolve_output_dirs(self.cfg)
        latest = utils.latest_run_dir(dirs["experiments_dir"])
        if latest is None:
            raise FileNotFoundError("No trained model yet. Run a quick (4) or full (5) training first.")
        return latest


# ---------------------------------------------------------------------------
# Actions (one per menu item / command)
# ---------------------------------------------------------------------------
def action_check(s: Session) -> None:
    s.ensure_data(full_check=True)  # existence check of every file, not a sample


def action_summary(s: Session) -> None:
    from src.models import cnn

    counts = cnn.expected_param_count(s.cfg)
    h, w, c = cnn.input_shape_from_cfg(s.cfg)
    utils.tell(f"\nInput {h}x{w}x{c}; filters {s.cfg['model']['block_filters']}; "
               f"Z-code length {counts['zcode_dim']}.")
    utils.tell(f"Hand-calculated parameters (course CNN-2 p.43): total {counts['total']:,}, "
               f"trainable {counts['trainable']:,}, non-trainable {counts['non_trainable']:,} "
               f"(BatchNorm moving statistics); feature extractor {counts['extractor_total']:,}.")
    if not cnn.KERAS_AVAILABLE:
        utils.tell("Keras is not installed here, so the Keras summary is skipped.")
        return
    model = cnn.build_cnn(s.cfg)
    model.summary(expand_nested=True)
    built = cnn.count_weights(model)
    match = "MATCH" if built["total"] == counts["total"] else "MISMATCH — investigate"
    utils.tell(f"Keras counts {built['total']:,} total / {built['trainable']:,} trainable / "
               f"{built['non_trainable']:,} non-trainable: {match}.")


def action_diagram(s: Session) -> None:
    from src.models.diagram import make_diagrams

    model_path = None
    if getattr(s.args, "run_dir", None) or s.run_dir:
        model_path = utils.load_run_info(s.current_run())["best_model"]
    for key, value in make_diagrams(s.cfg, model_path).items():
        utils.tell(f"  {key}: {value}")


def _train(s: Session, quick: bool) -> None:
    from src.training.train import train

    cfg = config_mod.copy_config(s.cfg)
    if quick:
        cfg["data"]["max_events_per_split"] = cfg["training"].get("quick_run_max_events", 6)
        cfg["training"]["epochs"] = cfg["training"].get("quick_run_epochs", 2)
        cfg["run_name"] = f"{cfg.get('run_name', 'cnn')}_quick"
    source = s.ensure_data()
    t, d = cfg["training"], cfg["data"]
    train_rows = int((source.manifest["split"] == d["train_split"]).sum())
    details = [
        f"{'QUICK run: ' + str(d['max_events_per_split']) + ' fire events per split, ' if quick else ''}"
        f"up to {t['epochs']} epochs, batch {t['batch_size']}, learning rate {t['learning_rate']}",
        f"input {d['input_height']}x{d['input_width']}, filters {cfg['model']['block_filters']}",
        f"training images available: {train_rows:,} (dataset {source.dataset_version})",
        f"checkpoints -> {config_mod.resolve_output_dirs(cfg)['model_dir']}",
    ]
    if not s.confirm("Training will start:", details):
        utils.tell("Training cancelled.")
        return
    result = train(cfg, source, notes=getattr(s.args, "notes", "") or ("quick run" if quick else ""))
    s.run_dir = Path(result["run_dir"])


def action_quick_train(s: Session) -> None:
    _train(s, quick=True)


def action_train(s: Session) -> None:
    _train(s, quick=False)


def action_predict(s: Session) -> None:
    from src.evaluation.predict import check_split_allowed, predict_split

    split = getattr(s.args, "split", None) or s.cfg["data"]["val_split"]
    allow_test = bool(getattr(s.args, "allow_test", False))
    check_split_allowed(split, s.cfg, allow_test)
    is_test = split == s.cfg["data"].get("test_split", "test")
    source = s.ensure_data(include_test=is_test)
    info = utils.load_run_info(s.current_run())
    if not s.confirm(f"Write {split} predictions:", [f"model {info['best_model']}",
                                                   f"{int((source.manifest['split'] == split).sum()):,} images"]):
        return
    out = predict_split(info["best_model"], source, s.cfg, split=split, run_id=info["run_id"],
                        allow_test=allow_test)
    s.predictions[split] = out
    utils.tell(f"Predictions saved: {out}")


def action_validate(s: Session) -> None:
    from src.evaluation.validate import OWNERSHIP_NOTE, analyze_predictions

    val_split = s.cfg["data"]["val_split"]
    pred = s.predictions.get(val_split) or (Path(s.args.predictions) if getattr(s.args, "predictions", None) else None)
    if pred is None:
        info = utils.load_run_info(s.current_run())
        candidate = config_mod.resolve_output_dirs(s.cfg)["metrics_dir"] / f"predictions_{info['run_id']}_{val_split}.csv"
        if not candidate.exists():
            utils.tell("No validation predictions yet; writing them first (menu option 6).")
            action_predict(s)
            candidate = s.predictions.get(val_split, candidate)
        pred = candidate
    ev = s.cfg.get("evaluation", {})
    report = analyze_predictions(pred, threshold=float(ev.get("threshold", 0.5)),
                                 recall_target=float(ev.get("recall_target", 0.9)),
                                 test_split=s.cfg["data"].get("test_split", "test"))
    utils.tell(f"ROC-AUC {report.get('roc_auc')}, PR-AUC (average precision) "
               f"{report.get('pr_auc_average_precision')}")
    utils.tell(f"At threshold {report['threshold']}: {report['at_threshold']}")
    utils.tell(f"Recall target {ev.get('recall_target', 0.9)}: {report['threshold_for_recall_target']}")
    utils.tell(f"Tables and figures: {Path(report['tables']['threshold_table']).parent}")
    utils.tell(OWNERSHIP_NOTE)


def action_export(s: Session) -> None:
    from src.models.extractor import export_for_role5

    source = s.ensure_data()
    info = utils.load_run_info(s.current_run())
    out_dir = Path(info["checkpoint_dir"]) / "role5_export"
    if not s.confirm("Export for Role 5:", [f"extractor from {info['best_model']}",
                                           "Z-codes for the train and validation splits",
                                           f"output folder {out_dir}"]):
        return
    result = export_for_role5(info["best_model"], source, s.cfg, out_dir)
    utils.write_json(Path(info["run_dir"]) / "role5_export.json", result)
    utils.tell(f"Extractor: {result['extractor']}")
    for split, z in result["zcodes"].items():
        utils.tell(f"Z-codes {split}: {z['rows']} x {z['dim']} -> {z['path']}")
    utils.tell("Share docs/role2/FEATURE_EXTRACTOR_CONTRACT.md with Role 5.")


def action_feature_maps(s: Session) -> None:
    from src.evaluation.feature_maps import choose_default_images, plot_feature_maps

    source = s.ensure_data()
    info = utils.load_run_info(s.current_run())
    preds = None
    pred_path = s.predictions.get(s.cfg["data"]["val_split"])
    if pred_path and Path(pred_path).exists():
        import pandas as pd

        preds = pd.read_csv(pred_path)
    items = choose_default_images(source.split_frame(s.cfg["data"]["val_split"]), preds)
    ev = s.cfg.get("evaluation", {})
    paths = plot_feature_maps(info["best_model"], s.cfg, items, ev.get("feature_map_layers"),
                              int(ev.get("feature_map_channels", 8)))
    utils.tell("Feature-map figures: " + ", ".join(str(p) for p in paths))


def action_benchmark(s: Session) -> None:
    from src.evaluation.benchmark import benchmark_model

    info = utils.load_run_info(s.current_run())
    ev = s.cfg.get("evaluation", {})
    paths = None
    if getattr(s.args, "include_preprocessing", False):
        val = s.ensure_data().split_frame(s.cfg["data"]["val_split"])
        paths = val["abs_path"].sample(n=min(100, len(val)), random_state=0).tolist()
    result = benchmark_model(info["best_model"], s.cfg, warmup=int(ev.get("benchmark_warmup", 10)),
                             runs=int(ev.get("benchmark_runs", 200)),
                             include_preprocessing=paths is not None, sample_paths=paths)
    out = utils.write_json(config_mod.resolve_output_dirs(s.cfg)["metrics_dir"]
                           / f"benchmark_{info['run_id']}_{utils.now_stamp()}.json", result)
    stats = result["model_only"]
    utils.tell(f"Model only, batch 1: median {stats['median_ms']} ms, mean {stats['mean_ms']} ms, "
               f"95th percentile {stats['p95_ms']} ms on {result['device']['gpus'] or 'CPU'}.")
    utils.tell(f"Model file size: {result['model_file_size_mb']} MB. Saved: {out}")


def action_shortcut_check(s: Session) -> None:
    from src.evaluation.shortcut_check import run_shortcut_check

    result = run_shortcut_check(s.ensure_data(), s.cfg, config_mod.resolve_output_dirs(s.cfg)["metrics_dir"],
                                seed=int(s.cfg.get("seed", 42)))
    utils.tell(f"Brightness-only ROC-AUC: {result['brightness_only']}; RGB means: {result['rgb_channel_means']}")
    utils.tell(result["interpretation"])


def action_change_data(s: Session) -> None:
    s.source = get_clean_data(s.cfg, interactive=s.interactive, assume_yes=s.args.yes,
                              force_prompt=s.interactive, cli_path=None if s.interactive else s.args.clean_data,
                              quick_check=s.args.quick_check)


ACTIONS: dict[str, Callable[[Session], None]] = {
    "check": action_check, "summary": action_summary, "diagram": action_diagram,
    "quick-train": action_quick_train, "train": action_train, "predict": action_predict,
    "validate": action_validate, "export": action_export, "feature-maps": action_feature_maps,
    "benchmark": action_benchmark, "shortcut-check": action_shortcut_check,
    "change-data": action_change_data,
}


def run_action(s: Session, name: str) -> bool:
    """Run one action; explain expected problems in plain language."""
    try:
        ACTIONS[name](s)
        return True
    except CleanDataError as exc:
        utils.tell(f"\nDATA PROBLEM\n{exc}")
    except PermissionError as exc:  # e.g. test split without --allow-test
        utils.tell(f"\nNOT ALLOWED: {exc}")
    except ImportError as exc:
        utils.tell(f"\nA required package is missing ({exc}).\nInstall everything with: "
                   "pip install -r requirements-role2.txt  (Colab already has TensorFlow).")
    except FileNotFoundError as exc:
        utils.tell(f"\nFILE NOT FOUND: {exc}")
    except KeyboardInterrupt:
        utils.tell("\nStopped. Back to the menu.")
    except Exception as exc:  # noqa: BLE001 - translate to plain language, keep --debug for details
        text = f"{type(exc).__name__}: {exc}"
        if "ResourceExhausted" in type(exc).__name__ or "out of memory" in str(exc).lower() or "OOM" in str(exc):
            utils.tell("\nThe GPU/computer ran out of memory. Try a smaller batch, for example "
                       "--override training.batch_size=16, or a smaller input size, then restart "
                       "the runtime to free memory.")
        else:
            utils.tell(f"\nSomething went wrong: {text}\nRun again with --debug to see the full details.")
    if s.debug:
        traceback.print_exc()
    return False


def menu_loop(s: Session) -> None:
    while True:
        utils.tell("\nWhat would you like to do?")
        for key, label, _ in MENU:
            utils.tell(f"  {key:>2}. {label}")
        choice = input("Enter a number: ").strip()
        action = next((name for key, _, name in MENU if key == choice), None)
        if action is None:
            utils.tell("Please enter one of the numbers shown.")
            continue
        if action == "quit":
            utils.tell("Goodbye.")
            return
        run_action(s, action)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Role 2 custom CNN: check the clean data, train, predict, export for Role 5.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("command", nargs="?", choices=[n for n in ACTIONS if n != "change-data"],
                        help="Run one step without the menu (omit for the interactive menu).")
    add_data_arguments(parser)
    extra = parser.add_argument_group("steps")
    extra.add_argument("--run-dir", help="Use this run folder (default: the most recent run).")
    extra.add_argument("--split", help="Split for predict (default: validation).")
    extra.add_argument("--allow-test", action="store_true",
                       help="Allow predictions on the test split (used once; logged).")
    extra.add_argument("--predictions", help="Predictions CSV for validate.")
    extra.add_argument("--include-preprocessing", action="store_true",
                       help="benchmark: also time JPEG reading and resizing.")
    extra.add_argument("--notes", default="", help="Note stored in the experiment log.")
    extra.add_argument("--debug", action="store_true", help="Show full error details.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    utils.setup_logging(args.debug)
    try:
        cfg = config_mod.load_config(args.config, args.override)
    except config_mod.ConfigError as exc:
        utils.tell(f"CONFIG PROBLEM: {exc}")
        return 2
    interactive = utils.is_interactive(no_prompt=args.no_prompt)
    session = Session(cfg=cfg, args=args, interactive=interactive)

    if args.command is None:
        if not interactive:
            utils.tell("No command given and nobody to answer questions. Example:\n"
                       "  python run_role2.py train --clean-data <folder> --yes")
            return 2
        utils.tell(WELCOME)
        try:
            session.ensure_data()
        except CleanDataError as exc:
            utils.tell(f"\nDATA PROBLEM\n{exc}\n\nYou can still use options that need no data "
                       "(2, 3, 10) or choose 11 to try another location.")
        menu_loop(session)
        return 0

    if args.command in NEEDS_DATA and args.command != "check":
        is_test = (args.command == "predict" and args.split == cfg["data"].get("test_split", "test")
                   and args.allow_test)
        try:
            session.ensure_data(include_test=is_test)
        except CleanDataError as exc:
            utils.tell(f"\nDATA PROBLEM\n{exc}")
            return 2
    return 0 if run_action(session, args.command) else 1


if __name__ == "__main__":
    sys.exit(main())
