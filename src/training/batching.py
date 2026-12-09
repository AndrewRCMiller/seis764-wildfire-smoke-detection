"""Data loading, epoch ordering, augmentation and batching for Role 3 (NumPy only).

Why this module exists
----------------------
The baseline notebook re-reads every JPEG from Google Drive each epoch and shuffles the
*file list* with a 1000-element buffer. The list is sorted by fire event, so a
buffer shuffle only mixes neighbours: each epoch sweeps through the data in
roughly chronological order (see ``diagnostics.simulate_batch_composition``).

Here all images are decoded ONCE into a uint8 array (about 2.1 GB for the train
split, 0.5 GB for validation) and every experiment in the session reuses it. Each
epoch draws a fresh global random permutation. Nothing here needs TensorFlow, so
it can be unit-tested anywhere.
"""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

IMG_H, IMG_W, IMG_C = 288, 384, 3
SPLIT_NAMES = {"train": "train", "training": "train", "val": "val", "valid": "val",
               "validation": "val", "test": "test", "testing": "test"}
MANIFESTS = {  # experiment training manifests made by Role 1 (all are subsets of the train split)
    "full": None,                                   # every train row in cnn_dataset.csv (the Role 2 baseline)
    "balanced_50_50": "cnn_train_balanced_50_50.csv",
    "imbalanced_80_20": "cnn_train_imbalanced_80_20.csv",
    "imbalanced_90_10": "cnn_train_imbalanced_90_10.csv",
}


@dataclass
class SplitData:
    """Images (uint8, N x H x W x 3), labels (float32, N) and the matching metadata rows."""
    x: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, idx: Sequence[int]) -> "SplitData":
        idx = np.asarray(idx)
        return SplitData(self.x[idx], self.y[idx], self.meta.iloc[idx].reset_index(drop=True))


# ---------------------------------------------------------------------------
# Metadata and paths
# ---------------------------------------------------------------------------
def load_metadata(metadata_dir: str | os.PathLike) -> pd.DataFrame:
    """Read cnn_dataset.csv and add ``_split`` (train/val/test) and ``_label`` (0/1)."""
    df = pd.read_csv(Path(metadata_dir) / "cnn_dataset.csv")
    df["_split"] = df["split"].astype(str).str.lower().str.strip().map(SPLIT_NAMES)
    if df["_split"].isna().any():
        raise ValueError(f"Unrecognised split values: {sorted(df['split'].astype(str).unique())}")
    df["_label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    if not set(df["_label"].unique()) <= {0, 1}:
        raise ValueError("Labels must be 0 (no smoke) or 1 (smoke).")
    df["_key"] = df["image_path"].astype(str).str.replace("\\", "/", regex=False)
    return df


def resolve_image_paths(df: pd.DataFrame, project_dir: str | os.PathLike) -> list[str]:
    """Turn the CSV ``image_path`` values into real files under the Drive project folder.

    Tries the layouts the baseline notebook found (project folder + CSV value), then a
    ``data/`` variant, then falls back to indexing the images folder by file name.
    """
    project = Path(project_dir)
    values = df["_key"].tolist()
    sample = values[:: max(1, len(values) // 25)][:25]
    layouts = [lambda v: project / v,
               lambda v: project / "data" / v.split("/", 1)[-1] if v.startswith("datasets/") else project / v]
    for build in layouts:
        if all(build(v).is_file() for v in sample):
            return [str(build(v)) for v in values]
    index: dict[str, str] = {}
    for sub in ("datasets", "data"):
        root = project / sub / "processed" / "images"
        if root.is_dir():
            for dirpath, _, files in os.walk(root):
                for name in files:
                    index[f"{Path(dirpath).name}/{name}"] = os.path.join(dirpath, name)
    resolved = [index.get(f"{sid}/{fn}") for sid, fn in zip(df["sequence_id"], df["image_filename"])]
    missing = sum(r is None for r in resolved)
    if missing:
        raise FileNotFoundError(
            f"{missing} of {len(values)} images not found under {project}. Example CSV value: {values[0]!r}")
    return resolved  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Loading images once
# ---------------------------------------------------------------------------
def _read_one(path: str) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as img:
        if img.size != (IMG_W, IMG_H):
            raise ValueError(f"{os.path.basename(path)} is {img.size}; expected ({IMG_W}, {IMG_H}).")
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_images(paths: Sequence[str], workers: int = 8, cache_dir: str | os.PathLike | None = None,
                label: str = "images", progress: bool = True) -> np.ndarray:
    """Decode ``paths`` into one uint8 array. Optionally cache as .npy on LOCAL disk."""
    cache_file = None
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha1("\n".join(paths).encode()).hexdigest()[:16]
        cache_file = Path(cache_dir) / f"{label}_{len(paths)}_{digest}.npy"
        if cache_file.is_file():
            print(f"Loading {label} from local cache {cache_file.name}")
            return np.load(cache_file)
    out = np.empty((len(paths), IMG_H, IMG_W, IMG_C), dtype=np.uint8)
    bar = None
    if progress:
        try:
            from tqdm.auto import tqdm
            bar = tqdm(total=len(paths), desc=f"Decoding {label}")
        except ImportError:
            bar = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, arr in enumerate(pool.map(_read_one, paths)):
            out[i] = arr
            if bar is not None:
                bar.update(1)
    if bar is not None:
        bar.close()
    if cache_file is not None:
        np.save(cache_file, out)
    return out


def load_split(df: pd.DataFrame, split: str, project_dir: str | os.PathLike,
               cache_dir: str | os.PathLike | None = None, workers: int = 8,
               limit: int | None = None) -> SplitData:
    """Load one split of cnn_dataset.csv as a SplitData. ``limit`` is for quick smoke tests."""
    rows = df[df["_split"] == split].reset_index(drop=True)
    if limit is not None and limit < len(rows):
        # keep both classes: take the first limit//2 of each label
        rows = pd.concat([rows[rows["_label"] == c].head(limit // 2) for c in (0, 1)]).reset_index(drop=True)
    paths = resolve_image_paths(rows, project_dir)
    x = load_images(paths, workers=workers, cache_dir=cache_dir, label=split)
    y = rows["_label"].to_numpy(dtype=np.float32)
    return SplitData(x, y, rows)


def manifest_indices(train_meta: pd.DataFrame, metadata_dir: str | os.PathLike, name: str) -> np.ndarray:
    """Row positions (inside the loaded train split) of one named training manifest."""
    if name not in MANIFESTS:
        raise KeyError(f"Unknown train_manifest {name!r}; choose from {list(MANIFESTS)}")
    if MANIFESTS[name] is None:
        return np.arange(len(train_meta))
    man = pd.read_csv(Path(metadata_dir) / "experiments" / MANIFESTS[name])
    keys = man["image_path"].astype(str).str.replace("\\", "/", regex=False)
    position = {k: i for i, k in enumerate(train_meta["_key"])}
    idx = [position[k] for k in keys if k in position]
    if len(idx) != len(keys):
        raise ValueError(f"{len(keys) - len(idx)} rows of {MANIFESTS[name]} are not in the loaded train split "
                         "(was the train split loaded with a `limit`?)")
    return np.asarray(sorted(idx))


# ---------------------------------------------------------------------------
# Ordering, weights, augmentation
# ---------------------------------------------------------------------------
def legacy_buffer_order(n: int, buffer: int, rng: np.random.Generator) -> np.ndarray:
    """Order produced by a streaming shuffle buffer over an already-ordered list.

    This is how ``tf.data.Dataset.shuffle(buffer)`` behaves; it is what the Role 2 baseline
    used (buffer 1000 over a list sorted by fire event).
    """
    buf = list(range(min(buffer, n)))
    nxt = len(buf)
    out = []
    while buf:
        j = int(rng.integers(len(buf)))
        out.append(buf[j])
        if nxt < n:
            buf[j] = nxt
            nxt += 1
        else:
            buf.pop(j)
    return np.asarray(out)


def epoch_order(n: int, mode: str, rng: np.random.Generator, buffer: int = 1000) -> np.ndarray:
    """Training order for one epoch: ``global`` (fresh permutation) or ``legacy_buffer``."""
    if mode == "global":
        return rng.permutation(n)
    if mode == "legacy_buffer":
        return legacy_buffer_order(n, buffer, rng)
    raise ValueError(f"epoch_order must be 'global' or 'legacy_buffer', got {mode!r}")


def sample_weights(y: np.ndarray, mode: str | Mapping[int, float] | None) -> np.ndarray:
    """Per-sample weights. ``balanced`` gives n / (2 * count_class), like scikit-learn."""
    y = np.asarray(y).astype(int)
    if mode in (None, "none", False):
        return np.ones(len(y), dtype=np.float32)
    if mode == "balanced":
        counts = np.bincount(y, minlength=2).astype(float)
        weights = {c: len(y) / (2.0 * counts[c]) for c in (0, 1)}
    elif isinstance(mode, Mapping):
        weights = {int(k): float(v) for k, v in mode.items()}
    else:
        raise ValueError(f"class_weight must be None, 'balanced' or a {{0:w0, 1:w1}} dict, got {mode!r}")
    return np.asarray([weights[c] for c in y], dtype=np.float32)


def augment_batch(xb: np.ndarray, rng: np.random.Generator, flip: bool = False,
                  brightness: float = 0.0, contrast: float = 0.0, shift_px: int = 0) -> np.ndarray:
    """Return a float32 batch (0-255). Mild, smoke-safe augmentations only.

    flip        random horizontal flip (p = 0.5)
    brightness  add U(-b, b) * 255 to every pixel of an image          (b in 0..1, e.g. 0.15)
    contrast    scale deviation from the image mean by U(1-c, 1+c)      (e.g. 0.2)
    shift_px    translate by up to this many pixels using edge padding   (e.g. 16)
    """
    out = xb.astype(np.float32)
    n = len(out)
    if flip:
        mask = rng.random(n) < 0.5
        out[mask] = out[mask, :, ::-1, :]
    if shift_px and shift_px > 0:
        s = int(shift_px)
        padded = np.pad(out, ((0, 0), (s, s), (s, s), (0, 0)), mode="edge")
        for i in range(n):
            dy, dx = rng.integers(0, 2 * s + 1, size=2)
            out[i] = padded[i, dy:dy + out.shape[1], dx:dx + out.shape[2], :]
    if contrast and contrast > 0:
        factor = rng.uniform(1 - contrast, 1 + contrast, size=(n, 1, 1, 1)).astype(np.float32)
        mean = out.mean(axis=(1, 2, 3), keepdims=True)
        out = (out - mean) * factor + mean
    if brightness and brightness > 0:
        delta = rng.uniform(-brightness, brightness, size=(n, 1, 1, 1)).astype(np.float32) * 255.0
        out = out + delta
    if contrast or brightness:
        np.clip(out, 0.0, 255.0, out=out)
    return out


def train_batches(data: SplitData, indices: np.ndarray, batch_size: int, seed: int,
                  order: str = "global", weights_mode: Any = None, aug: Mapping[str, Any] | None = None,
                  shuffle_buffer: int = 1000) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Endless iterator of (images float32, labels (B,1), sample weights (B,)).

    One pass over ``indices`` is one epoch; a new order is drawn every epoch.
    The final incomplete batch of an epoch is dropped (keeps BatchNorm statistics stable).
    """
    rng = np.random.default_rng(seed)
    indices = np.asarray(indices)
    if len(indices) < batch_size:
        raise ValueError(f"Only {len(indices)} training rows for batch size {batch_size}.")
    w_all = sample_weights(data.y[indices], weights_mode)
    aug = dict(aug or {})
    while True:
        perm = epoch_order(len(indices), order, rng, shuffle_buffer)
        for start in range(0, len(perm) - batch_size + 1, batch_size):
            sel = perm[start:start + batch_size]
            xb = augment_batch(data.x[indices[sel]], rng, **aug)
            yield xb, data.y[indices[sel]].reshape(-1, 1), w_all[sel]


def eval_batches(data: SplitData, batch_size: int, limit: int | None = None
                 ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """One ordered pass (images float32, labels (B,1)). The order never changes."""
    n = len(data) if limit is None else min(limit, len(data))
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        yield data.x[start:stop].astype(np.float32), data.y[start:stop].reshape(-1, 1)


def steps_per_epoch(n_rows: int, batch_size: int) -> int:
    return max(1, n_rows // batch_size)
