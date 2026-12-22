"""Shared test fixtures: synthetic images and manifests (no real FIgLib data needed).

The synthetic dataset imitates the real one closely enough to test the code:
* 6 fire events, 7 camera sequences (one event seen by two cameras)
* 11 frames per sequence, offsets -300 ... +300 s in 60 s steps
* label = 1 when offset >= 0 (the team's rule); positives contain a soft
  gray "plume" blob that grows with time
* two aspect ratios (4:3 and 3:2, like the two FIgLib camera models)
* splits by event: 3 train events, 2 validation events, 1 test event
* manifest sorted by sequence and capture time, like Role 1's manifest

``make_broken_variant`` creates the deliberately broken versions used to
test that the data check catches each problem.
"""
from __future__ import annotations

import copy
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training import config as config_mod  # noqa: E402

HAS_TF = (importlib.util.find_spec("tensorflow") is not None
          and importlib.util.find_spec("keras") is not None)
needs_tf = pytest.mark.skipif(not HAS_TF, reason="needs TensorFlow + Keras "
                                                 "(pip install -r requirements-role2.txt)")

# (event_group_id, event_date, event_name, cameras, split)
EVENTS = [
    ("20200806_BorderFire", "2020-08-06", "BorderFire", ["om-e-mobo-c", "sm-s-mobo-c"], "train"),
    ("20190610_Pauma", "2019-06-10", "Pauma", ["pi-s-mobo-c"], "train"),
    ("20210711_Lyons", "2021-07-11", "Lyons", ["lp-n-mobo-c"], "train"),
    ("20200822_Wilson", "2020-08-22", "Wilson", ["wc-e-mobo-c"], "validation"),
    ("20191001_Ridge", "2019-10-01", "Ridge", ["ml-w-mobo-c"], "validation"),
    ("20201015_Valley", "2020-10-15", "Valley", ["sp-n-mobo-c"], "test"),
]
OFFSETS = list(range(-300, 301, 60))      # 11 frames: 5 before smoke, 6 with smoke
SIZES = [(64, 48), (72, 48)]              # (width, height): 4:3 and 3:2
VERSION_TAG = "figlib-clean-synthetic-v1"


def make_image(width: int, height: int, smoke: bool, offset: int, rng: np.random.Generator) -> Image.Image:
    """Sky-to-ground gradient; smoke frames add a gray blob near the horizon."""
    yy = np.linspace(0.0, 1.0, height)[:, None, None]
    sky = np.array([110.0, 160.0, 225.0]) * (1 - 0.3 * yy) + 40 * yy
    img = np.repeat(sky, width, axis=1)
    horizon = int(height * 0.6)
    img[horizon:] = np.array([95.0, 85.0, 60.0])
    img += rng.normal(0, 4, img.shape)
    if smoke:
        cy, cx = horizon - 4, width * 0.5
        radius = 3 + offset / 60.0
        y, x = np.mgrid[0:height, 0:width]
        alpha = 0.8 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * radius ** 2))
        img = img * (1 - alpha[..., None]) + 205.0 * alpha[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")


def build_clean_dataset(root: Path) -> Path:
    """Write images, images.csv and DATASET_VERSION.txt under ``root``."""
    rng = np.random.default_rng(0)
    rows = []
    for i_event, (event_id, date, name, cameras, split) in enumerate(EVENTS):
        for i_cam, camera in enumerate(cameras):
            sequence = f"{date.replace('-', '')}_{name}_{camera}"
            width, height = SIZES[(i_event + i_cam) % 2]
            ignition = 1_560_000_000 + i_event * 86_400 + i_cam * 7 + 15 * 3600
            for offset in OFFSETS:
                epoch = ignition + offset
                file_name = f"{epoch}_{offset:+06d}.jpg"
                rel = Path("images") / sequence / file_name
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                make_image(width, height, offset >= 0, offset, rng).save(root / rel, quality=92)
                rows.append({
                    "sequence_id": sequence, "event_date": date, "event_name": name,
                    "camera_id": camera, "image_file": file_name, "capture_epoch_s": epoch,
                    "offset_s": offset, "width_px": width, "height_px": height, "channels": 3,
                    "smoke_label": int(offset >= 0), "event_group_id": event_id,
                    "image_path": rel.as_posix(), "split": split,
                    "quality_status": "valid", "label_status": "verified",
                })
    manifest = pd.DataFrame(rows).sort_values(["sequence_id", "capture_epoch_s"])
    manifest.to_csv(root / "images.csv", index=False)
    (root / "DATASET_VERSION.txt").write_text(VERSION_TAG + "\n", encoding="utf-8")
    return root


def make_broken_variant(dataset_dir: Path, kind: str) -> Path:
    """Break a COPY of the dataset in one specific way (see test_data_access)."""
    manifest_path = dataset_dir / "images.csv"
    df = pd.read_csv(manifest_path)
    if kind == "missing_column":
        df = df.drop(columns=["event_group_id"])
    elif kind == "cross_split":
        # one camera view of the Border Fire moved to validation: same event in two splits
        df.loc[df["sequence_id"].str.contains("sm-s-mobo-c"), "split"] = "validation"
    elif kind == "bad_label":
        df.loc[df.index[0], "smoke_label"] = 2
    elif kind == "offset_disagree":
        smoke_rows = df.index[df["offset_s"] >= 0][:2]
        df.loc[smoke_rows, "smoke_label"] = 0
    elif kind == "missing_file":
        (dataset_dir / df.loc[df["split"] == "train", "image_path"].iloc[3]).unlink()
    elif kind == "unreadable":
        (dataset_dir / df.loc[df["split"] == "train", "image_path"].iloc[4]).write_bytes(b"not a jpeg")
    else:
        raise ValueError(kind)
    df.to_csv(manifest_path, index=False)
    return dataset_dir


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: long-running training tests (run with -m slow)")


@pytest.fixture(scope="session")
def clean_dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The clean synthetic dataset (shared, never modified by tests)."""
    return build_clean_dataset(tmp_path_factory.mktemp("clean_data"))


@pytest.fixture
def dataset_copy(tmp_path: Path, clean_dataset_dir: Path) -> Path:
    """A private copy a test may change or break."""
    dest = tmp_path / "clean_copy"
    shutil.copytree(clean_dataset_dir, dest)
    return dest


@pytest.fixture
def test_cfg(tmp_path: Path) -> dict:
    """Config for fast tests: 64x64 input, batch 8, outputs inside tmp_path."""
    cfg = copy.deepcopy(config_mod.load_config())
    cfg["data"].update({
        "clean_data_dir": None, "input_height": 64, "input_width": 64,
        "decode_check_sample": 1000, "quick_check_sample": 10,
        "local_cache_dir": str(tmp_path / "local_copy"), "cache": "none",
    })
    cfg["training"].update({"batch_size": 8, "epochs": 2})
    cfg["output"].update({
        "model_dir": str(tmp_path / "models"), "experiments_dir": str(tmp_path / "experiments"),
        "figures_dir": str(tmp_path / "figures"), "metrics_dir": str(tmp_path / "metrics"),
    })
    config_mod.validate_config(cfg)
    return cfg


@pytest.fixture
def source(test_cfg: dict, clean_dataset_dir: Path):
    """A checked CleanDataSource for the clean synthetic dataset."""
    from src.training.data_access import get_clean_data

    return get_clean_data(test_cfg, cli_path=str(clean_dataset_dir), interactive=False,
                          assume_yes=True, environ={}, show_summary=False)
