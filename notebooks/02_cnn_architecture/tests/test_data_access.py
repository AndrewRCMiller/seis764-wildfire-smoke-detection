"""Tests for clean-data access and checks (requirement U1). No TensorFlow needed."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from conftest import VERSION_TAG, make_broken_variant
from src.training import data_access as da
from src.training import utils
from src.training.data_access import CleanDataError


def load(cfg, **kwargs):
    """Non-interactive by default, no environment variables, no summary printout."""
    kwargs.setdefault("interactive", False)
    kwargs.setdefault("assume_yes", True)
    kwargs.setdefault("environ", {})
    kwargs.setdefault("show_summary", False)
    return da.get_clean_data(cfg, **kwargs)


def snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(folder.rglob("*")) if p.is_file()}


# --- 6.1 Where the location comes from ----------------------------------------
def test_cli_argument_wins_over_environment_and_config(test_cfg, clean_dataset_dir, dataset_copy):
    test_cfg["data"]["clean_data_dir"] = str(dataset_copy)
    src = load(test_cfg, cli_path=str(clean_dataset_dir), environ={da.ENV_VAR: str(dataset_copy)})
    assert src.clean_data_dir == clean_dataset_dir
    assert src.location_source.startswith("command line")


def test_environment_wins_over_config(test_cfg, clean_dataset_dir, dataset_copy):
    test_cfg["data"]["clean_data_dir"] = str(dataset_copy)
    src = load(test_cfg, environ={da.ENV_VAR: str(clean_dataset_dir)})
    assert src.clean_data_dir == clean_dataset_dir
    assert src.location_source.startswith("environment")


def test_config_used_when_nothing_else_given(test_cfg, clean_dataset_dir):
    test_cfg["data"]["clean_data_dir"] = str(clean_dataset_dir)
    src = load(test_cfg)
    assert src.location_source.startswith("config")


def test_prompt_used_when_nothing_valid_and_retries(test_cfg, clean_dataset_dir, tmp_path):
    answers = iter([str(tmp_path / "does_not_exist"), str(clean_dataset_dir)])
    asked = []

    def fake_input(question: str) -> str:
        asked.append(question)
        return next(answers)

    src = load(test_cfg, interactive=True, input_fn=fake_input)
    assert src.location_source == "keyboard prompt"
    assert len(asked) == 2 and "Where is the cleaned dataset?" in asked[0]


def test_prompt_gives_up_after_three_attempts(test_cfg, tmp_path):
    with pytest.raises(CleanDataError, match="3 attempts"):
        load(test_cfg, interactive=True, input_fn=lambda _q: str(tmp_path / "nope"))


def test_wrong_cli_path_is_not_silently_replaced_by_config(test_cfg, clean_dataset_dir, tmp_path):
    test_cfg["data"]["clean_data_dir"] = str(clean_dataset_dir)
    with pytest.raises(CleanDataError, match="--clean-data"):
        load(test_cfg, cli_path=str(tmp_path / "typo"))


def test_no_prompt_fails_fast_without_asking(test_cfg):
    def must_not_be_called(_q: str) -> str:
        raise AssertionError("input() was called in a non-interactive session")

    with pytest.raises(CleanDataError, match="--clean-data"):
        da.get_clean_data(test_cfg, no_prompt=True, interactive=None, environ={},
                          input_fn=must_not_be_called, show_summary=False)


def test_pytest_session_is_never_interactive():
    # PYTEST_CURRENT_TEST is set by pytest itself, so auto-detection says "no".
    assert utils.is_interactive() is False


def test_manifest_csv_path_works(test_cfg, clean_dataset_dir):
    src = load(test_cfg, cli_path=str(clean_dataset_dir / "images.csv"))
    assert src.clean_data_dir == clean_dataset_dir


def test_manifest_found_in_manifests_subfolder(test_cfg, dataset_copy):
    (dataset_copy / "manifests").mkdir()
    shutil.move(str(dataset_copy / "images.csv"), dataset_copy / "manifests" / "images.csv")
    from_folder = load(test_cfg, cli_path=str(dataset_copy))
    from_csv = load(test_cfg, cli_path=str(dataset_copy / "manifests" / "images.csv"))
    assert from_folder.manifest_path.parent.name == "manifests"
    assert from_csv.clean_data_dir == dataset_copy  # image paths stay relative to the root
    assert from_folder.summary["missing_files"] == 0


# --- 6.4 Checks ---------------------------------------------------------------------
@pytest.mark.parametrize("kind, pattern", [
    ("missing_column", "event_group_id"),
    ("cross_split", "leakage"),
    ("bad_label", "not 0 or 1"),
])
def test_fatal_problems_stop_the_run(test_cfg, dataset_copy, kind, pattern):
    make_broken_variant(dataset_copy, kind)
    with pytest.raises(CleanDataError, match=pattern):
        load(test_cfg, cli_path=str(dataset_copy))


def test_missing_file_is_counted_reported_and_excluded(test_cfg, dataset_copy, clean_dataset_dir):
    make_broken_variant(dataset_copy, "missing_file")
    src = load(test_cfg, cli_path=str(dataset_copy))
    clean = load(test_cfg, cli_path=str(clean_dataset_dir))
    assert src.summary["missing_files"] == 1
    assert any("missing" in w for w in src.warnings)
    assert len(src.manifest) == len(clean.manifest) - 1


def test_unreadable_image_is_counted_and_excluded(test_cfg, dataset_copy):
    make_broken_variant(dataset_copy, "unreadable")
    src = load(test_cfg, cli_path=str(dataset_copy))
    assert src.summary["unreadable_files"] == 1
    assert any("could not be opened" in w for w in src.warnings)


def test_offset_disagreement_warns_but_never_changes_labels(test_cfg, dataset_copy):
    make_broken_variant(dataset_copy, "offset_disagree")
    src = load(test_cfg, cli_path=str(dataset_copy))
    assert src.summary["offset_label_disagreements"] == 2
    original = pd.read_csv(dataset_copy / "images.csv").set_index("image_path")["smoke_label"]
    loaded = src.manifest.set_index("image_path")["smoke_label"]
    assert (loaded == original.loc[loaded.index]).all()


def test_summary_counts_per_split(test_cfg, clean_dataset_dir):
    src = load(test_cfg, cli_path=str(clean_dataset_dir))
    train, val, test = (src.summary["splits"][s] for s in ("train", "validation", "test"))
    # train: 3 events, 4 sequences x 11 frames; 6 smoke frames per sequence
    assert (train["images"], train["events"], train["sequences"], train["smoke"]) == (44, 3, 4, 24)
    assert (val["images"], val["events"], val["sequences"], val["smoke"]) == (22, 2, 2, 12)
    assert test["images"] == 11 and test["note"] == "counted only, not loaded"
    assert train["smoke_pct"] == pytest.approx(54.5)
    assert set(src.manifest["split"]) == {"train", "validation"}  # test not loaded


def test_test_split_loaded_only_when_requested(test_cfg, clean_dataset_dir):
    src = load(test_cfg, cli_path=str(clean_dataset_dir), include_test=True)
    assert "test" in set(src.manifest["split"])


def test_quick_check_only_samples_files(test_cfg, clean_dataset_dir):
    src = load(test_cfg, cli_path=str(clean_dataset_dir), quick_check=True)
    assert src.summary["file_check_mode"] == "sample"
    assert src.summary["files_checked"] == test_cfg["data"]["quick_check_sample"]


def test_status_filter_counts_removed_rows(test_cfg, dataset_copy):
    df = pd.read_csv(dataset_copy / "images.csv")
    df.loc[df.index[:3], "quality_status"] = "blurry"
    df.to_csv(dataset_copy / "images.csv", index=False)
    src = load(test_cfg, cli_path=str(dataset_copy))
    assert src.summary["filters_removed"]["quality_status"] == 3


# --- 6.5 Record of what was used ---------------------------------------------------
def test_data_source_json_version_and_fingerprint(test_cfg, dataset_copy, tmp_path):
    src = load(test_cfg, cli_path=str(dataset_copy))
    saved = json.loads(src.save_json(tmp_path / "data_source.json").read_text())
    expected = hashlib.sha256((dataset_copy / "images.csv").read_bytes()).hexdigest()
    assert saved["dataset_version"] == VERSION_TAG
    assert saved["manifest_sha256"] == expected
    df = pd.read_csv(dataset_copy / "images.csv")
    df.loc[0, "event_name"] = "Renamed"
    df.to_csv(dataset_copy / "images.csv", index=False)
    assert load(test_cfg, cli_path=str(dataset_copy)).manifest_sha256 != expected


def test_clean_data_folder_is_never_modified(test_cfg, dataset_copy):
    before = snapshot(dataset_copy)
    load(test_cfg, cli_path=str(dataset_copy))
    assert snapshot(dataset_copy) == before


def test_local_copy_only_train_and_validation(test_cfg, dataset_copy, tmp_path):
    src = load(test_cfg, cli_path=str(dataset_copy))
    before = snapshot(dataset_copy)
    dest = da.copy_to_local(src, tmp_path / "local")
    copied = list(dest.rglob("*.jpg"))
    assert len(copied) == len(src.manifest) == 66
    assert not any("Valley" in str(p) for p in copied)  # the test event is not copied
    assert all(str(p).startswith(str(dest)) for p in src.manifest["abs_path"])
    assert snapshot(dataset_copy) == before


def test_local_copy_refuses_folder_inside_clean_data(test_cfg, dataset_copy):
    src = load(test_cfg, cli_path=str(dataset_copy))
    with pytest.raises(CleanDataError, match="outside"):
        da.copy_to_local(src, dataset_copy / "copy")


def test_splits_file_merged_when_manifest_has_no_split(test_cfg, dataset_copy):
    df = pd.read_csv(dataset_copy / "images.csv")
    df[["event_group_id", "split"]].drop_duplicates().to_csv(dataset_copy / "splits.csv", index=False)
    df.drop(columns=["split"]).to_csv(dataset_copy / "images.csv", index=False)
    src = load(test_cfg, cli_path=str(dataset_copy), cli_splits="splits.csv")
    assert src.summary["splits"]["train"]["images"] == 44
