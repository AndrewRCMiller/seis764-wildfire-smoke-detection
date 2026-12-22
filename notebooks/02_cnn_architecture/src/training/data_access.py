"""Locate, check, summarize and record Role 1's cleaned dataset (requirement U1).

Every Role 2 script that reads images goes through :func:`get_clean_data`.
Before anything slow starts, it answers four questions:

1. WHERE is the clean data?   command line > environment variable > config > ask
2. IS IT USABLE?              columns, splits, leakage, labels, filters, files
3. WHAT IS IN IT?             a summary table per split
4. WHICH VERSION WAS USED?    version tag + SHA-256 fingerprint, saved per run

scikit-learn analogy: these are the checks you would make with ``df.info()``,
``value_counts()`` and a GroupShuffleSplit sanity check before calling
``fit()`` — automated, so nobody skips them.

Rules (master prompt Sections 6 and 12):
* Read-only: nothing is ever written, renamed or deleted in the clean-data folder.
* Leakage across splits, missing required columns or invalid labels stop the run.
* Labels are never changed; disagreements are reported for Role 1 to review.
* The test split is counted but not loaded unless explicitly requested.
* Nobody is asked a question in a non-interactive session.

This module does not need TensorFlow, so the data check runs on any laptop:
    python -m src.training.data_access --clean-data /path/to/clean_data
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd
from PIL import Image

from src.training import config as config_mod
from src.training import utils

ENV_VAR = "WILDFIRE_CLEAN_DATA"
MAX_PROMPT_ATTEMPTS = 3
MAX_EXAMPLES = 10

# Columns the code cannot work without. ``split`` may instead come from a
# separate splits file; ``image_path`` may be rebuilt from sequence_id/image_file.
REQUIRED_COLUMNS = (
    "image_path", "smoke_label", "event_group_id", "sequence_id",
    "camera_id", "capture_epoch_s", "offset_s", "split",
)
# Columns from the team guide's manifest that we report on if they are missing.
RECOMMENDED_COLUMNS = (
    "event_date", "event_name", "image_file", "width_px", "height_px",
    "channels", "quality_status", "label_status",
)


class CleanDataError(RuntimeError):
    """A problem with the clean data that must be fixed before continuing."""


# ---------------------------------------------------------------------------
# The record of which data was used
# ---------------------------------------------------------------------------
@dataclass
class CleanDataSource:
    """Everything later steps need to know about the checked clean data.

    ``manifest`` holds only the usable rows (after filters and file checks),
    with an extra ``abs_path`` column giving each image's full path.
    """

    clean_data_dir: Path
    manifest_path: Path
    images_root: Path
    dataset_version: str
    manifest_sha256: str
    manifest: pd.DataFrame = field(repr=False)
    summary: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    location_source: str = "unknown"
    splits_file: Path | None = None
    local_copy_dir: Path | None = None
    includes_test: bool = False
    split_names: dict[str, str] = field(default_factory=dict)

    def split_frame(self, split: str) -> pd.DataFrame:
        """Rows for one split, in manifest order (sorted by sequence and time)."""
        frame = self.manifest[self.manifest["split"] == split]
        if frame.empty:
            loaded = sorted(self.manifest["split"].unique())
            raise CleanDataError(f"No usable rows for split '{split}'. Loaded splits: {loaded}. "
                                 "The test split is only loaded with --allow-test.")
        return frame.reset_index(drop=True)

    def to_json_dict(self) -> dict[str, Any]:
        """Everything except the DataFrame, for data_source.json."""
        return {
            "clean_data_dir": str(self.clean_data_dir),
            "manifest_path": str(self.manifest_path),
            "images_root": str(self.images_root),
            "splits_file": str(self.splits_file) if self.splits_file else None,
            "local_copy_dir": str(self.local_copy_dir) if self.local_copy_dir else None,
            "location_source": self.location_source,
            "dataset_version": self.dataset_version,
            "manifest_sha256": self.manifest_sha256,
            "includes_test": self.includes_test,
            "split_names": self.split_names,
            "usable_rows": int(len(self.manifest)),
            "summary": self.summary,
            "warnings": self.warnings,
            "checked_at": utils.now_stamp(),
        }

    def save_json(self, path: str | Path) -> Path:
        return utils.write_json(path, self.to_json_dict())


# ---------------------------------------------------------------------------
# 1. WHERE is the clean data?
# ---------------------------------------------------------------------------
def find_manifest(location: str | Path, manifest_name: str = "images.csv") -> tuple[Path, Path]:
    """Return ``(clean_data_dir, manifest_path)`` or explain what is wrong.

    ``location`` may be the clean-data folder or the manifest CSV itself.
    The manifest is searched in the folder, then in its ``manifests/``
    subfolder. Image paths in the manifest are relative to the clean-data
    folder, so for ``<root>/manifests/images.csv`` the folder is ``<root>``.
    """
    loc = Path(str(location).strip()).expanduser()
    if loc.is_file():
        if loc.suffix.lower() != ".csv":
            raise CleanDataError(f"'{loc}' is a file but not a CSV manifest.")
        root = loc.parent.parent if loc.parent.name == "manifests" else loc.parent
        return root, loc
    if not loc.exists():
        raise CleanDataError(f"Folder not found: {loc}")
    if not loc.is_dir():
        raise CleanDataError(f"'{loc}' is not a folder.")
    name = Path(manifest_name)
    if name.is_absolute():
        if name.is_file():
            return loc, name
        raise CleanDataError(f"Manifest file not found: {name}")
    for candidate in (loc / name, loc / "manifests" / name):
        if candidate.is_file():
            return loc, candidate
    raise CleanDataError(f"No {name} in {loc} or in its manifests/ subfolder. "
                         "Check the folder, or name the file with --manifest.")


def maybe_mount_drive(path: str | Path, *, interactive: bool, assume_yes: bool,
                      input_fn: Callable[[str], str] = input) -> None:
    """In Colab, offer to mount Google Drive when a /content/drive path is used."""
    if not str(path).startswith("/content/drive") or Path("/content/drive/MyDrive").exists():
        return
    try:
        from google.colab import drive  # only importable inside Google Colab
    except ImportError:
        return
    if utils.ask_yes_no("Google Drive is not mounted. Mount Google Drive now?", True,
                        interactive=interactive, assume_yes=assume_yes, input_fn=input_fn):
        drive.mount("/content/drive")


def prompt_for_location(*, default: str | None, manifest_name: str,
                        input_fn: Callable[[str], str], interactive: bool = True,
                        assume_yes: bool = False,
                        max_attempts: int = MAX_PROMPT_ATTEMPTS) -> tuple[Path, Path, str]:
    """Ask for the clean-data folder, explaining each failed attempt."""
    for attempt in range(1, max_attempts + 1):
        hint = f" (press Enter for: {default})" if default else ""
        answer = input_fn(f"Where is the cleaned dataset? Enter the folder that contains "
                          f"{manifest_name}{hint}: ").strip().strip('"').strip("'")
        value = answer or default
        if not value:
            utils.tell(f"  ! Attempt {attempt} of {max_attempts}: nothing was entered.")
            continue
        maybe_mount_drive(value, interactive=interactive, assume_yes=assume_yes, input_fn=input_fn)
        try:
            root, manifest = find_manifest(value, manifest_name)
            return root, manifest, "keyboard prompt"
        except CleanDataError as exc:
            utils.tell(f"  ! Attempt {attempt} of {max_attempts}: {exc}")
    raise CleanDataError(f"No usable clean-data location after {max_attempts} attempts. "
                         "Ask Role 1 for the folder path, then run again with "
                         "--clean-data <folder>.")


def resolve_location(*, cfg: Mapping[str, Any], cli_path: str | None = None,
                     manifest_name: str = "images.csv", interactive: bool = False,
                     assume_yes: bool = False, force_prompt: bool = False,
                     input_fn: Callable[[str], str] = input,
                     environ: Mapping[str, str] | None = None) -> tuple[Path, Path, str]:
    """Find the clean data. First valid source wins (master prompt 6.1).

    Order: ``--clean-data`` > WILDFIRE_CLEAN_DATA > config ``data.clean_data_dir``
    > keyboard prompt (interactive sessions only). An explicit ``--clean-data``
    that is wrong is never silently replaced by a default.
    """
    environ = os.environ if environ is None else environ
    config_default = cfg.get("data", {}).get("clean_data_dir")
    problems: list[str] = []
    if not force_prompt:
        candidates = [
            ("command line (--clean-data)", cli_path),
            (f"environment variable {ENV_VAR}", environ.get(ENV_VAR)),
            ("config file (data.clean_data_dir)", config_default),
        ]
        for label, value in candidates:
            if not value:
                continue
            maybe_mount_drive(value, interactive=interactive, assume_yes=assume_yes,
                              input_fn=input_fn)
            try:
                root, manifest = find_manifest(value, manifest_name)
                return root, manifest, label
            except CleanDataError as exc:
                problems.append(f"{label}: {exc}")
                if label.startswith("command line"):
                    break  # explicit choice failed: ask or stop, never fall back silently
    if interactive:
        for problem in problems:
            utils.tell(f"  ! {problem}")
        return prompt_for_location(default=str(config_default) if config_default else None,
                                   manifest_name=manifest_name, input_fn=input_fn,
                                   interactive=interactive, assume_yes=assume_yes)
    details = "\n".join(f"  - {p}" for p in problems) or "  - no location was given"
    raise CleanDataError("Could not find the cleaned dataset.\n" + details +
                         "\nGive the folder that contains the manifest with "
                         "--clean-data <folder> (or set WILDFIRE_CLEAN_DATA).")


# ---------------------------------------------------------------------------
# 2. IS IT USABLE?
# ---------------------------------------------------------------------------
def read_dataset_version(root: Path, filename: str = "DATASET_VERSION.txt") -> str:
    """First non-empty line of DATASET_VERSION.txt, or 'unversioned'."""
    version_file = root / filename
    if version_file.is_file():
        for line in version_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                return line.strip()
    return "unversioned"


def load_manifest(manifest_path: Path, splits_file: Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Read the manifest; merge a splits file if the manifest has no split column."""
    notes: list[str] = []
    try:
        df = pd.read_csv(manifest_path)
    except Exception as exc:  # unreadable or malformed CSV
        raise CleanDataError(f"Could not read the manifest {manifest_path}: {exc}") from exc
    if df.empty:
        raise CleanDataError(f"The manifest {manifest_path} has no rows.")

    if "split" not in df.columns and splits_file is not None:
        try:
            splits = pd.read_csv(splits_file)
        except Exception as exc:
            raise CleanDataError(f"Could not read the splits file {splits_file}: {exc}") from exc
        if not {"event_group_id", "split"} <= set(splits.columns):
            raise CleanDataError("The splits file needs the columns event_group_id and split.")
        if splits.groupby("event_group_id")["split"].nunique().gt(1).any():
            raise CleanDataError("The splits file assigns an event to more than one split (leakage).")
        df = df.merge(splits[["event_group_id", "split"]].drop_duplicates(),
                      on="event_group_id", how="left")
        unmatched = int(df["split"].isna().sum())
        if unmatched:
            notes.append(f"{unmatched} manifest row(s) had no split in the splits file and were excluded.")
            df = df[df["split"].notna()]
    elif "split" in df.columns and splits_file is not None:
        notes.append("The manifest already has a split column; the splits file was ignored.")

    if "image_path" not in df.columns and {"sequence_id", "image_file"} <= set(df.columns):
        df["image_path"] = df["sequence_id"].astype(str) + "/" + df["image_file"].astype(str)
        notes.append("image_path was built as <sequence_id>/<image_file> (no image_path column).")
    return df, notes


def resolve_image_path(image_path: str, images_root: Path) -> str:
    """Absolute paths stay as they are; relative ones are joined to the root."""
    p = Path(str(image_path))
    return str(p if p.is_absolute() else images_root / p)


def _examples(values: Any, n: int = MAX_EXAMPLES) -> str:
    items = [str(v) for v in list(values)[:n]]
    return ", ".join(items) + (" ..." if len(list(values)) > n else "")


def _split_stats(frame: pd.DataFrame) -> dict[str, Any]:
    smoke = int((frame["smoke_label"] == 1).sum())
    rows = int(len(frame))
    return {
        "images": rows,
        "events": int(frame["event_group_id"].nunique()),
        "sequences": int(frame["sequence_id"].nunique()),
        "cameras": int(frame["camera_id"].nunique()),
        "smoke": smoke,
        "no_smoke": rows - smoke,
        "smoke_pct": round(100.0 * smoke / rows, 1) if rows else 0.0,
    }


def check_clean_data(df: pd.DataFrame, *, cfg: Mapping[str, Any], images_root: Path,
                     quick_check: bool = False, include_test: bool = False,
                     seed: int = 42) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    """Run every check in master prompt 6.4. Never modifies files.

    Returns ``(usable_rows, summary, warnings)``. Raises CleanDataError for
    problems that must stop the run (missing columns, invalid labels,
    leakage, an empty training or validation split).
    """
    data_cfg = cfg["data"]
    train_s, val_s = data_cfg["train_split"], data_cfg["val_split"]
    test_s = data_cfg.get("test_split", "test")
    found_warnings: list[str] = []
    total_rows = int(len(df))

    # --- Columns -------------------------------------------------------------
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        hint = " (or give a splits file with --splits)" if "split" in missing else ""
        raise CleanDataError("The manifest is missing required column(s): "
                             + ", ".join(missing) + hint + ". Ask Role 1 to add them.")
    missing_recommended = [c for c in RECOMMENDED_COLUMNS if c not in df.columns]
    if missing_recommended:
        found_warnings.append("Recommended column(s) missing (checks that need them are skipped): "
                              + ", ".join(missing_recommended))

    df = df.copy()
    df["split"] = df["split"].astype(str).str.strip()

    # --- Labels: must be 0 or 1; never changed here --------------------------
    labels = pd.to_numeric(df["smoke_label"], errors="coerce")
    invalid = df[~labels.isin([0, 1])]
    if len(invalid):
        raise CleanDataError(f"{len(invalid)} row(s) have a smoke_label that is not 0 or 1 "
                             f"(examples: {_examples(invalid['image_path'])}). Labels are "
                             "Role 1's responsibility; ask Role 1 to fix them.")
    df["smoke_label"] = labels.astype(int)
    offsets = pd.to_numeric(df["offset_s"], errors="coerce")
    disagree = df[(offsets >= 0).astype(int) != df["smoke_label"]]
    if len(disagree):
        found_warnings.append(
            f"{len(disagree)} row(s) have a label that disagrees with the offset rule "
            f"(offset >= 0 means smoke), e.g. {_examples(disagree['image_path'], 3)}. Labels were "
            "NOT changed; confirm with Role 1 that these were reviewed on purpose.")

    # --- Leakage: one fire event (and one sequence) must stay in one split ---
    for column in ("event_group_id", "sequence_id"):
        per_value = df.groupby(column)["split"].nunique()
        leaked = per_value[per_value > 1]
        if len(leaked):
            raise CleanDataError(
                f"Data leakage: {len(leaked)} {column} value(s) appear in more than one split "
                f"(examples: {_examples(leaked.index)}). All images of one fire event must stay "
                "in one split, or test scores will look better than they really are. "
                "Contact Role 1 before training.")

    known = {train_s, val_s, test_s}
    unknown_rows = df[~df["split"].isin(known)]
    if len(unknown_rows):
        found_warnings.append(f"{len(unknown_rows)} row(s) have an unknown split name "
                              f"({_examples(sorted(unknown_rows['split'].unique()))}); they are not used.")

    # --- Filters from the config ---------------------------------------------
    filters_removed: dict[str, Any] = {}
    for column, key in (("quality_status", "allowed_quality_status"),
                        ("label_status", "allowed_label_status")):
        allowed = data_cfg.get(key)
        if column not in df.columns or not allowed:
            filters_removed[column] = "not applied"
            continue
        keep = df[column].astype(str).isin([str(a) for a in allowed])
        removed = int((~keep).sum())
        filters_removed[column] = removed
        if removed:
            seen = sorted(df.loc[~keep, column].astype(str).unique())
            found_warnings.append(f"Filter {column} in {list(allowed)} removed {removed} row(s) "
                                  f"(values removed: {_examples(seen)}).")
        df = df[keep]

    after_filters = df
    use_splits = [train_s, val_s] + ([test_s] if include_test else [])
    usable = after_filters[after_filters["split"].isin(use_splits)].copy()
    for split in (train_s, val_s):
        if not (usable["split"] == split).any():
            raise CleanDataError(f"No usable rows in the '{split}' split after filtering. Check the "
                                 "split names and the allowed_quality_status / allowed_label_status "
                                 "settings in configs/cnn_baseline.yaml.")

    # --- Files: exist? readable? 3 channels? ---------------------------------
    usable["abs_path"] = [resolve_image_path(p, images_root) for p in usable["image_path"]]
    if quick_check:
        n = min(int(data_cfg.get("quick_check_sample", 500)), len(usable))
        to_check = usable["abs_path"].sample(n=n, random_state=seed).tolist()
    else:
        to_check = usable["abs_path"].tolist()
    missing_files = [p for p in to_check if not Path(p).is_file()]
    missing_set = set(missing_files)
    existing = [p for p in to_check if p not in missing_set]
    n_decode = min(int(data_cfg.get("decode_check_sample", 20)), len(existing))
    decode_sample = (pd.Series(existing).sample(n=n_decode, random_state=seed).tolist()
                     if n_decode else [])
    unreadable, wrong_channels = [], []
    for path in decode_sample:
        try:
            with Image.open(path) as img:
                img.load()  # forces a full decode, not just the header
                if len(img.getbands()) != 3:
                    wrong_channels.append(path)
        except Exception:  # truncated, corrupt or not an image at all
            unreadable.append(path)

    bad = set(missing_files) | set(unreadable) | set(wrong_channels)
    if missing_files:
        found_warnings.append(f"{len(missing_files)} image file(s) are missing and were excluded, "
                              f"e.g. {_examples(missing_files)}")
    if unreadable:
        found_warnings.append(f"{len(unreadable)} image file(s) could not be opened and were "
                              f"excluded, e.g. {_examples(unreadable)}")
    if wrong_channels:
        found_warnings.append(f"{len(wrong_channels)} image(s) are not 3-channel color and were "
                              f"excluded, e.g. {_examples(wrong_channels)}")
    if quick_check:
        found_warnings.append(f"Quick check: only {len(to_check)} of {len(usable)} files were checked "
                              "for existence. Use menu option 1 for a full check.")
    usable = usable[~usable["abs_path"].isin(bad)].reset_index(drop=True)

    # --- Summary --------------------------------------------------------------
    splits_summary = {s: _split_stats(usable[usable["split"] == s]) for s in (train_s, val_s)}
    test_rows = after_filters[after_filters["split"] == test_s]
    if len(test_rows):
        splits_summary[test_s] = {**_split_stats(test_rows),
                                  "note": "loaded" if include_test else "counted only, not loaded"}
    summary = {
        "splits": splits_summary,
        "manifest_rows": total_rows,
        "filters_removed": filters_removed,
        "offset_label_disagreements": int(len(disagree)),
        "unknown_split_rows": int(len(unknown_rows)),
        "file_check_mode": "sample" if quick_check else "all",
        "files_checked": len(to_check),
        "images_decoded": len(decode_sample),
        "missing_files": len(missing_files),
        "unreadable_files": len(unreadable),
        "wrong_channel_files": len(wrong_channels),
        "excluded_rows": len(bad),
        "test_split_loaded": include_test,
    }
    return usable, summary, found_warnings


# ---------------------------------------------------------------------------
# 3. WHAT IS IN IT?
# ---------------------------------------------------------------------------
def format_summary(source: CleanDataSource) -> str:
    """Plain-text table printed before anything long-running starts."""
    s = source.summary
    lines = [
        "",
        "=" * 78,
        "CLEAN-DATA SUMMARY (read-only check)",
        f"  Folder:           {source.clean_data_dir}",
        f"  Manifest:         {source.manifest_path}",
        f"  Found via:        {source.location_source}",
        f"  Dataset version:  {source.dataset_version}",
        f"  Fingerprint:      {source.manifest_sha256[:16]}... (SHA-256 of the manifest)",
        "",
        f"  {'split':<12}{'images':>8}{'events':>8}{'sequences':>11}{'cameras':>9}"
        f"{'smoke':>8}{'no smoke':>10}{'smoke %':>9}",
    ]
    for split, st in s.get("splits", {}).items():
        lines.append(f"  {split:<12}{st['images']:>8}{st['events']:>8}{st['sequences']:>11}"
                     f"{st['cameras']:>9}{st['smoke']:>8}{st['no_smoke']:>10}{st['smoke_pct']:>9}"
                     + (f"   ({st['note']})" if "note" in st else ""))
    lines += [
        "",
        f"  Files checked: {s.get('files_checked')} ({s.get('file_check_mode')}); "
        f"images opened: {s.get('images_decoded')}; excluded rows: {s.get('excluded_rows')}",
        f"  Filter removals: {s.get('filters_removed')}",
    ]
    if source.warnings:
        lines.append("")
        lines.append("  Warnings:")
        lines += [f"   - {w}" for w in source.warnings]
    lines.append("=" * 78)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main entry point used by every script
# ---------------------------------------------------------------------------
def get_clean_data(cfg: Mapping[str, Any], *, cli_path: str | None = None,
                   cli_manifest: str | None = None, cli_splits: str | None = None,
                   interactive: bool | None = None, no_prompt: bool = False,
                   assume_yes: bool = False, quick_check: bool = False,
                   include_test: bool = False, offer_local_copy: bool = True,
                   force_prompt: bool = False, show_summary: bool = True,
                   input_fn: Callable[[str], str] = input,
                   environ: Mapping[str, str] | None = None) -> CleanDataSource:
    """Find, check, summarize and (after confirmation) return the clean data.

    Args:
        cfg: Loaded config (see configs/cnn_baseline.yaml).
        cli_path / cli_manifest / cli_splits: Values of --clean-data, --manifest, --splits.
        interactive: None = detect automatically; True/False to force.
        no_prompt: The --no-prompt flag (never ask anything).
        assume_yes: The --yes flag (skip confirmations, use defaults).
        quick_check: Check a sample of files instead of all of them.
        include_test: Load the test split too (only for predict --allow-test).
        offer_local_copy: Offer to copy images to local disk when on Google Drive.
        force_prompt: Ignore CLI/env/config and ask (menu "Change the clean-data location").
        input_fn / environ: Replaceable for tests.
    """
    if interactive is None:
        interactive = utils.is_interactive(no_prompt=no_prompt)
    elif no_prompt:
        interactive = False
    data_cfg = cfg["data"]
    manifest_name = cli_manifest or data_cfg.get("manifest_name") or "images.csv"

    root, manifest_path, how = resolve_location(
        cfg=cfg, cli_path=cli_path, manifest_name=manifest_name, interactive=interactive,
        assume_yes=assume_yes, force_prompt=force_prompt, input_fn=input_fn, environ=environ)

    splits_value = cli_splits or data_cfg.get("splits_file")
    splits_file = None
    if splits_value:
        splits_file = Path(str(splits_value)).expanduser()
        if not splits_file.is_absolute():
            splits_file = root / splits_file
        if not splits_file.is_file():
            raise CleanDataError(f"Splits file not found: {splits_file}")

    raw, notes = load_manifest(manifest_path, splits_file)
    usable, summary, found_warnings = check_clean_data(
        raw, cfg=cfg, images_root=root, quick_check=quick_check,
        include_test=include_test, seed=int(cfg.get("seed", 42)))

    source = CleanDataSource(
        clean_data_dir=root,
        manifest_path=manifest_path,
        images_root=root,
        dataset_version=read_dataset_version(root, data_cfg.get("dataset_version_file",
                                                                "DATASET_VERSION.txt")),
        manifest_sha256=utils.sha256_file(manifest_path, [splits_file] if splits_file else []),
        manifest=usable,
        summary=summary,
        warnings=notes + found_warnings,
        location_source=how,
        splits_file=splits_file,
        includes_test=include_test,
        split_names={"train": data_cfg["train_split"], "validation": data_cfg["val_split"],
                     "test": data_cfg.get("test_split", "test")},
    )
    if show_summary:
        utils.tell(format_summary(source))
    if not utils.ask_yes_no("Proceed with this data?", True, interactive=interactive,
                            assume_yes=assume_yes, input_fn=input_fn):
        raise CleanDataError("Stopped at your request after the data check. Nothing was trained "
                             "or written.")
    if (offer_local_copy and interactive and not assume_yes
            and str(root).startswith("/content/drive")):
        if utils.ask_yes_no("Copy the train and validation images to local disk for faster "
                            "training? (Course CNN-2 p.18: reading many images from Drive is slow.)",
                            False, interactive=interactive, input_fn=input_fn):
            copy_to_local(source, data_cfg.get("local_cache_dir") or "/content/clean_data_local")
    return source


# ---------------------------------------------------------------------------
# Optional local copy (Colab speed-up)
# ---------------------------------------------------------------------------
def _relative_for_copy(image_path: str, abs_path: str, root: Path) -> Path:
    p = Path(str(image_path))
    if not p.is_absolute():
        return p
    try:
        return Path(abs_path).relative_to(root)
    except ValueError:
        return Path(Path(abs_path).parent.name) / Path(abs_path).name


def copy_to_local(source: CleanDataSource, dest_dir: str | Path,
                  splits: list[str] | None = None, progress_every: int = 1000) -> Path:
    """Copy the needed splits' images to local disk and point the manifest at them.

    Only training and validation images are copied (test only if it was
    loaded with --allow-test). Relative paths are preserved, files already
    copied are skipped, and the final count is verified. The clean-data
    folder itself is only read.
    """
    dest = Path(dest_dir).expanduser().resolve()
    root = source.clean_data_dir.resolve()
    if dest == root or root in dest.parents:
        raise CleanDataError("The local copy folder must be outside the clean-data folder "
                             "(the clean data is read-only).")
    if splits is None:
        splits = [source.split_names["train"], source.split_names["validation"]]
        if source.includes_test:
            splits.append(source.split_names["test"])
    rows = source.manifest[source.manifest["split"].isin(splits)]
    mapping: dict[str, str] = {}
    copied = skipped = 0
    utils.tell(f"Copying {len(rows)} images ({', '.join(splits)}) to {dest} ...")
    for i, (image_path, abs_path) in enumerate(zip(rows["image_path"], rows["abs_path"]), start=1):
        target = dest / _relative_for_copy(image_path, abs_path, source.images_root)
        if target.is_file() and target.stat().st_size == Path(abs_path).stat().st_size:
            skipped += 1
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(abs_path, target)
            copied += 1
        mapping[abs_path] = str(target)
        if i % progress_every == 0:
            utils.tell(f"  {i}/{len(rows)} images ...")
    not_there = [t for t in mapping.values() if not Path(t).is_file()]
    if not_there or len(mapping) != len(rows):
        raise CleanDataError(f"Local copy incomplete: {len(not_there)} file(s) missing in {dest}.")
    source.manifest["abs_path"] = source.manifest["abs_path"].map(lambda p: mapping.get(p, p))
    source.local_copy_dir = dest
    source.summary["local_copy"] = {"folder": str(dest), "copied": copied,
                                    "already_present": skipped, "splits": splits}
    utils.tell(f"Local copy ready: {copied} copied, {skipped} already present.")
    return dest


# ---------------------------------------------------------------------------
# Helpers for quick runs, argument parsing and notebooks
# ---------------------------------------------------------------------------
def subsample_events(df: pd.DataFrame, max_events: int | None, seed: int = 42) -> pd.DataFrame:
    """Keep at most ``max_events`` whole fire events per split (for quick runs).

    Sampling whole events (never single images) keeps the split leakage-free.
    """
    if not max_events:
        return df
    kept = []
    for _, frame in df.groupby("split", sort=False):
        events = pd.Series(frame["event_group_id"].unique())
        chosen = set(events.sample(n=min(int(max_events), len(events)), random_state=seed))
        kept.append(frame[frame["event_group_id"].isin(chosen)])
    return pd.concat(kept).sort_index()


def add_data_arguments(parser: argparse.ArgumentParser) -> None:
    """Arguments shared by every script that reads the clean data."""
    group = parser.add_argument_group("clean data")
    group.add_argument("--clean-data", dest="clean_data",
                       help="Folder with Role 1's cleaned images and manifest (or the manifest CSV).")
    group.add_argument("--manifest", help="Manifest file name or path (default: images.csv).")
    group.add_argument("--splits", help="CSV mapping event_group_id -> split, if the manifest "
                                        "has no split column.")
    group.add_argument("--quick-check", action="store_true",
                       help="Check a sample of image files instead of all of them.")
    general = parser.add_argument_group("general")
    general.add_argument("--config", default=None, help="Config YAML (default: configs/cnn_baseline.yaml).")
    general.add_argument("--override", action="append", default=[],
                         help="Change one setting, e.g. --override training.batch_size=16 (repeatable).")
    general.add_argument("--no-prompt", action="store_true",
                         help="Never ask questions; fail with a clear message instead.")
    general.add_argument("--yes", action="store_true",
                         help="Skip confirmation questions and use the defaults.")


def get_clean_data_from_args(args: argparse.Namespace, cfg: Mapping[str, Any],
                             **kwargs: Any) -> CleanDataSource:
    """Call get_clean_data with the values of the shared arguments."""
    return get_clean_data(cfg, cli_path=args.clean_data, cli_manifest=args.manifest,
                          cli_splits=args.splits, no_prompt=args.no_prompt,
                          assume_yes=args.yes, quick_check=args.quick_check, **kwargs)


def select_clean_data(config_path: str | None = None, overrides: list[str] | None = None,
                      **kwargs: Any) -> CleanDataSource:
    """Notebook helper: ``source = select_clean_data()`` in a Colab cell.

    Follows exactly the same rules and questions as the launcher.
    """
    cfg = config_mod.load_config(config_path, overrides)
    return get_clean_data(cfg, **kwargs)


def main(argv: list[str] | None = None) -> int:
    """``python -m src.training.data_access --clean-data <folder>``: check only."""
    parser = argparse.ArgumentParser(
        description="Check Role 1's cleaned dataset without training (read-only).")
    add_data_arguments(parser)
    args = parser.parse_args(argv)
    utils.setup_logging()
    cfg = config_mod.load_config(args.config, args.override)
    try:
        source = get_clean_data_from_args(args, cfg, offer_local_copy=False)
    except CleanDataError as exc:
        utils.tell(f"\nDATA CHECK FAILED\n{exc}")
        return 2
    out = config_mod.resolve_repo_path(cfg["output"]["metrics_dir"]) / f"data_check_{utils.now_stamp()}.json"
    source.save_json(out)
    utils.tell(f"\nData check report saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
