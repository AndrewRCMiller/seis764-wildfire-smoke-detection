"""Diagnostics for the "loss stuck at 0.693, validation accuracy ~50%" plateau.

Pure-Python / NumPy helpers come first (no TensorFlow). The Keras helpers import it lazily.

0.693 = ln 2 is the loss of a model that outputs 0.5 for every image on balanced data,
i.e. it has learned nothing. The baseline log shows the TRAINING loss also stuck near 0.69
(and training accuracy ~51%), so this is under-fitting, not over-fitting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.training import batching


# ---------------------------------------------------------------------------
# 1. What do training batches actually look like?  (no TensorFlow)
# ---------------------------------------------------------------------------
def simulate_batch_composition(train_meta: pd.DataFrame, order: str = "legacy_buffer", batch_size: int = 32,
                               buffer: int = 1000, seed: int = 0) -> dict:
    """Summarise one epoch of batches for a given ordering.

    ``corr_batch_vs_source`` near 1 means the epoch sweeps through the data in file order
    (earliest fire events first, latest last), which is what a small shuffle buffer over a
    list sorted by event does. Near 0 means batches are drawn uniformly from the whole set.
    """
    rng = np.random.default_rng(seed)
    seq = train_meta["sequence_id"].astype("category").cat.codes.to_numpy()
    lab = train_meta["_label"].to_numpy()
    perm = batching.epoch_order(len(train_meta), order, rng, buffer)
    batches = [perm[i:i + batch_size] for i in range(0, len(perm) - batch_size + 1, batch_size)]
    first, last = batches[:20], batches[-20:]
    return {
        "order": order,
        "n_batches": len(batches),
        "unique_sequences_per_batch": float(np.mean([len(set(seq[b])) for b in batches])),
        "corr_batch_vs_source": float(np.corrcoef(np.arange(len(batches)), [b.mean() for b in batches])[0, 1]),
        "sequences_in_first_20_batches": len(set(seq[np.concatenate(first)])),
        "sequences_in_last_20_batches": len(set(seq[np.concatenate(last)])),
        "total_sequences": int(len(set(seq))),
        "smoke_fraction_std_across_batches": float(np.std([lab[b].mean() for b in batches])),
    }


def label_balance_by_sequence(train_meta: pd.DataFrame) -> pd.Series:
    """Fraction of smoke images per sequence. Close to 0.5 everywhere means the scene itself
    carries no label information: the network must find the smoke, not recognise the camera."""
    return train_meta.groupby("sequence_id")["_label"].mean()


# ---------------------------------------------------------------------------
# 2. Learning-rate range test (Keras)
# ---------------------------------------------------------------------------
def lr_range_test(model_cfg: dict, data: batching.SplitData, indices: np.ndarray, batch_size: int = 32,
                  lr_min: float = 1e-6, lr_max: float = 1e-1, steps: int = 120, seed: int = 42,
                  order: str = "global", optimizer: str = "adam") -> pd.DataFrame:
    """Raise the learning rate exponentially over ``steps`` batches and record the batch loss.

    Read it as: loss starts falling at some LR, is steepest a bit below the LR where the
    loss is lowest, and blows up beyond. A flat curve at ~0.69 for every LR means the problem
    is not the learning rate (look at data order, pooling and input signal instead).
    """
    import keras
    from src.models import smoke_cnn

    keras.utils.set_random_seed(seed)
    model = smoke_cnn.build_smoke_cnn(model_cfg, name="lr_range_probe")
    opt = (keras.optimizers.SGD(lr_min, momentum=0.9) if optimizer == "sgd" else keras.optimizers.Adam(lr_min))
    model.compile(optimizer=opt, loss=keras.losses.BinaryCrossentropy())
    gen = batching.train_batches(data, indices, batch_size, seed, order)
    lrs = np.geomspace(lr_min, lr_max, steps)
    rows = []
    for step, lr in enumerate(lrs):
        model.optimizer.learning_rate = float(lr)
        xb, yb, wb = next(gen)
        model.reset_metrics()  # so the returned loss is this batch's loss, not a running mean
        loss = float(np.ravel(model.train_on_batch(xb, yb, sample_weight=wb))[0])
        rows.append({"step": step, "lr": float(lr), "loss": loss})
        if not np.isfinite(loss):
            break
    out = pd.DataFrame(rows)
    out["loss_smooth"] = out["loss"].rolling(9, center=True, min_periods=1).mean()
    keras.backend.clear_session()
    return out


def suggest_lr(curve: pd.DataFrame) -> float:
    """Heuristic: one tenth of the LR at the lowest smoothed loss (clipped to finite values)."""
    c = curve[np.isfinite(curve["loss_smooth"])]
    return float(c.loc[c["loss_smooth"].idxmin(), "lr"] / 10.0)


# ---------------------------------------------------------------------------
# 3. Can the model fit a small, mixed-scene subset?  (Keras)
# ---------------------------------------------------------------------------
def overfit_subset_test(model_cfg: dict, data: batching.SplitData, indices: np.ndarray, n: int = 128,
                        epochs: int = 40, lr: float = 1e-3, seed: int = 42) -> pd.DataFrame:
    """Train on ``n`` images spread over many fire events (dropout off) and watch training accuracy.

    The baseline 16-image test shows the wiring works. With 128 images from many scenes the network
    cannot simply memorise a handful of pictures quickly, so this is a stricter capacity check.
    If training accuracy does not climb well above 90%, the network/optimiser cannot even fit
    training data, which points at the architecture, learning rate or normalisation.
    """
    import keras
    from src.models import smoke_cnn

    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(indices, size=min(n, len(indices)), replace=False))
    x = data.x[pick].astype(np.float32)
    y = data.y[pick].reshape(-1, 1)
    keras.utils.set_random_seed(seed)
    cfg = dict(model_cfg, dropout_rate=0.0)
    model = smoke_cnn.build_smoke_cnn(cfg, name="overfit_probe")
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=keras.losses.BinaryCrossentropy(),
                  metrics=[keras.metrics.BinaryAccuracy(name="accuracy")])
    hist = model.fit(x, y, batch_size=32, epochs=epochs, shuffle=True, verbose=0).history
    keras.backend.clear_session()
    return pd.DataFrame({"epoch": np.arange(1, epochs + 1), "loss": hist["loss"], "accuracy": hist["accuracy"]})


# ---------------------------------------------------------------------------
# 4. What does the image data look like per class?  (no TensorFlow)
# ---------------------------------------------------------------------------
def class_pixel_stats(data: batching.SplitData, n_per_class: int = 400, seed: int = 0) -> pd.DataFrame:
    """Mean / std brightness per class on a sample. Large gaps hint at shortcuts (time of day,
    exposure) rather than smoke; near-identical means the signal is subtle."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in (0, 1):
        pool = np.flatnonzero(data.y == c)
        pick = np.sort(rng.choice(pool, size=min(n_per_class, len(pool)), replace=False))
        x = data.x[pick].astype(np.float32)
        rows.append({"label": c, "n": len(pick), "mean_pixel": float(x.mean()), "std_pixel": float(x.std()),
                     "mean_of_image_std": float(x.std(axis=(1, 2, 3)).mean())})
    return pd.DataFrame(rows)
