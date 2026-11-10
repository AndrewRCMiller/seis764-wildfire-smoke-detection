"""t-SNE map of the 128-number Z-codes (course NN-4 p.13, CNN-4 p.13).

t-SNE squeezes 128 numbers per image into 2 so similar Z-codes land close
together. Three panels color the same points by:
  1. label (smoke / no smoke)  -> do the classes separate?
  2. camera                    -> clusters by camera suggest the extractor
                                  learned "which view" instead of "smoke"
  3. local hour of day         -> clusters by hour suggest a lighting shortcut

Read it as a hint, not proof: t-SNE distances between far-apart clusters are
not meaningful, and results change with the random seed and perplexity.

Input: a zcodes_<split>.npz file written by src.models.extractor.

Command line:
    python -m src.evaluation.zcode_tsne --npz <checkpoint_dir>/role5_export/zcodes_validation.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

LOCAL_TZ = "America/Los_Angeles"  # HPWREN cameras are in Southern California


def tsne_from_npz(npz_path: str | Path, out_path: str | Path, *, max_points: int = 2000,
                  seed: int = 42) -> Path:
    """Run t-SNE on up to ``max_points`` Z-codes (balanced by label) and save a figure."""
    data = np.load(npz_path, allow_pickle=True)
    z = data["zcodes"]
    meta = pd.DataFrame({k: data[k] for k in data.files if k != "zcodes"})
    rng = np.random.default_rng(seed)
    if len(z) > max_points:
        keep = []
        for _, idx in meta.groupby("smoke_label").groups.items():
            idx = np.array(list(idx))
            keep.extend(rng.choice(idx, size=min(len(idx), max_points // 2), replace=False))
        keep = np.sort(np.array(keep))
        z, meta = z[keep], meta.iloc[keep].reset_index(drop=True)
    perplexity = float(min(30.0, max(5.0, (len(z) - 1) / 3.0)))
    xy = TSNE(n_components=2, perplexity=perplexity, init="pca",
              random_state=seed).fit_transform(z)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    labels = meta["smoke_label"].astype(int).to_numpy()
    for value, name, color in ((0, "no smoke", "tab:blue"), (1, "smoke", "tab:red")):
        sel = labels == value
        axes[0].scatter(xy[sel, 0], xy[sel, 1], s=6, alpha=0.6, c=color, label=name)
    axes[0].set_title("Colored by label")
    axes[0].legend(markerscale=3)

    cams = meta["camera_id"].astype(str)
    top = cams.value_counts().index[:10]
    cams = cams.where(cams.isin(top), "other")
    for cam in sorted(cams.unique()):
        sel = (cams == cam).to_numpy()
        axes[1].scatter(xy[sel, 0], xy[sel, 1], s=6, alpha=0.6, label=cam)
    axes[1].set_title("Colored by camera (top 10)")
    axes[1].legend(fontsize=6, markerscale=3, ncol=2)

    hours = (pd.to_datetime(meta["capture_epoch_s"].astype(float), unit="s", utc=True)
             .dt.tz_convert(LOCAL_TZ).dt.hour)
    points = axes[2].scatter(xy[:, 0], xy[:, 1], s=6, alpha=0.7, c=hours, cmap="twilight", vmin=0, vmax=24)
    fig.colorbar(points, ax=axes[2], label=f"local hour ({LOCAL_TZ})")
    axes[2].set_title("Colored by local hour of day")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"t-SNE of Z-codes ({len(z)} images, perplexity {perplexity:.0f}). "
                 "Clusters by camera or hour rather than label suggest a shortcut.", fontsize=9)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    from src.training import config as config_mod
    from src.training import utils

    parser = argparse.ArgumentParser(description="t-SNE map of Z-codes from a zcodes_<split>.npz file.")
    parser.add_argument("--npz", required=True, help="Z-code file from the Role 5 export (menu option 8).")
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default=None, help="Output PNG path.")
    args = parser.parse_args(argv)
    cfg = config_mod.load_config(args.config)
    dirs = config_mod.resolve_output_dirs(cfg)
    out = Path(args.out) if args.out else dirs["figures_dir"] / f"zcode_tsne_{Path(args.npz).stem}.png"
    path = tsne_from_npz(args.npz, out, max_points=int(cfg.get("evaluation", {}).get("tsne_max_points", 2000)),
                         seed=int(cfg.get("seed", 42)))
    utils.tell(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
