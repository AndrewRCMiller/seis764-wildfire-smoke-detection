"""Show what the CNN responds to: feature maps next to the original image.

Course CNN-4 pp.7-11: each filter produces a feature map showing WHERE its
pattern appears. Early layers respond to colors and edges; deeper layers to
more complex patterns. Comparing maps with the image helps spot problems,
for example a filter that lights up on a burned-in timestamp (CNN-1 p.26)
or on bright clouds rather than the smoke plume.

Default images (validation split): the earliest smoke frame, a late smoke
frame, and the no-smoke frame the model scored highest (a likely false
alarm) when a predictions file is given.

Note: ``b1_conv1`` shows the RAW (pre-ReLU) feature map — that is why Conv,
BN and ReLU are separate layers in this model (CNN-4 p.7).

Command line:
    python -m src.evaluation.feature_maps --clean-data <folder> [--predictions <csv>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CAPTION = ("Feature maps (activations, Z) of selected layers. Conv layers show raw pre-ReLU "
           "maps (course CNN-4 p.7); BN maps are scaled versions; ReLU maps keep positives only. "
           "Bright = strong response. First channels of each layer shown.")


def choose_default_images(val_df: pd.DataFrame, pred_df: pd.DataFrame | None = None) -> list[tuple[str, pd.Series]]:
    """Pick (title, row) pairs: early smoke, late smoke, worst-looking no-smoke frame."""
    smoke = val_df[val_df["smoke_label"] == 1].sort_values("offset_s")
    clear = val_df[val_df["smoke_label"] == 0]
    chosen: list[tuple[str, pd.Series]] = []
    if len(smoke):
        chosen.append(("earliest smoke frame", smoke.iloc[0]))
        chosen.append(("late smoke frame", smoke.iloc[-1]))
    if len(clear):
        if pred_df is not None and len(pred_df):
            scored = clear.merge(pred_df[["image_path", "predicted_probability"]], on="image_path")
            if len(scored):
                worst = scored.sort_values("predicted_probability", ascending=False).iloc[0]
                chosen.append((f"no-smoke frame scored {worst['predicted_probability']:.2f}", worst))
                return chosen
        chosen.append(("no-smoke frame", clear.sample(n=1, random_state=0).iloc[0]))
    return chosen


def plot_feature_maps(model_path: str | Path, cfg: Mapping[str, Any], items: list[tuple[str, pd.Series]],
                      layer_names: list[str] | None = None, n_channels: int = 8,
                      out_dir: str | Path | None = None) -> list[Path]:
    """One figure per image: rows = layers, columns = input + first channels."""
    import keras

    from src.models.cnn import make_activation_model
    from src.training.data import preprocess_path

    ev = cfg.get("evaluation", {})
    layer_names = layer_names or list(ev.get("feature_map_layers", ["b1_conv1", "b2_bn2", "b4_relu2"]))
    model = keras.models.load_model(model_path)
    activation_model = make_activation_model(model, layer_names)
    from src.training.config import resolve_repo_path

    out = Path(out_dir) if out_dir else resolve_repo_path(cfg["output"]["figures_dir"]) / "feature_maps"
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    for index, (title, row) in enumerate(items, start=1):
        x = preprocess_path(row["abs_path"], cfg)[None, ...]
        maps = activation_model(x, training=False)
        maps = maps if isinstance(maps, (list, tuple)) else [maps]
        fig, axes = plt.subplots(len(layer_names), n_channels + 1,
                                 figsize=(1.6 * (n_channels + 1), 1.8 * len(layer_names)), squeeze=False)
        image = np.asarray(x[0])
        image = (image - image.min()) / (np.ptp(image) or 1.0)
        for r, (name, fmap) in enumerate(zip(layer_names, maps)):
            fmap = np.asarray(fmap)[0]
            axes[r][0].imshow(image)
            axes[r][0].set_title("input" if r == 0 else "", fontsize=8)
            axes[r][0].set_ylabel(name, fontsize=8)
            for c in range(n_channels):
                ax = axes[r][c + 1]
                if c < fmap.shape[-1]:
                    ax.imshow(fmap[..., c], cmap="viridis")
                    ax.set_title(f"ch {c}", fontsize=7)
            for ax in axes[r]:
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(f"{title} — {Path(str(row['image_path'])).name} (offset {row['offset_s']} s)", fontsize=9)
        fig.text(0.01, 0.005, CAPTION, fontsize=6, wrap=True)
        fig.tight_layout(rect=(0, 0.03, 1, 0.97))
        path = out / f"feature_maps_{index}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        saved.append(path)
    return saved


def main(argv: list[str] | None = None) -> int:
    from src.training import config as config_mod
    from src.training import utils
    from src.training.data_access import CleanDataError, add_data_arguments, get_clean_data_from_args

    parser = argparse.ArgumentParser(description="Plot feature maps for a few validation images.")
    add_data_arguments(parser)
    parser.add_argument("--run-dir", help="Run folder (default: most recent run).")
    parser.add_argument("--predictions", help="Validation predictions CSV (to find a likely false alarm).")
    parser.add_argument("--layers", nargs="+", help="Layer names, e.g. b1_conv1 b3_relu2.")
    args = parser.parse_args(argv)
    utils.setup_logging()
    cfg = config_mod.load_config(args.config, args.override)
    dirs = config_mod.resolve_output_dirs(cfg)
    run_dir = Path(args.run_dir) if args.run_dir else utils.latest_run_dir(dirs["experiments_dir"])
    if run_dir is None:
        utils.tell("No trained run found. Train first.")
        return 2
    info = utils.load_run_info(run_dir)
    try:
        source = get_clean_data_from_args(args, cfg, offer_local_copy=False)
    except CleanDataError as exc:
        utils.tell(f"DATA PROBLEM: {exc}")
        return 2
    preds = pd.read_csv(args.predictions) if args.predictions else None
    items = choose_default_images(source.split_frame(cfg["data"]["val_split"]), preds)
    paths = plot_feature_maps(info["best_model"], cfg, items, args.layers,
                              int(cfg.get("evaluation", {}).get("feature_map_channels", 8)),
                              dirs["figures_dir"] / "feature_maps")
    utils.tell("Saved: " + ", ".join(str(p) for p in paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
