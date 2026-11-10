"""Architecture diagram and shape table (deliverable D2; course NN-1 p.23).

Always produced (no TensorFlow needed):
  results/figures/architecture_shapes.md   layer-by-layer shapes and parameters
  results/figures/architecture_mermaid.md  a Mermaid flowchart (renders on GitHub)
Produced when Keras + pydot + Graphviz are installed:
  results/figures/architecture_full.png       keras.utils.plot_model, nested layers expanded
  results/figures/architecture_extractor.png  the feature extractor alone

Shapes and counts follow course CNN-2 p.43:
  output size = (W - K + 2P) / S + 1  ("same" padding keeps W; 2x2 pooling halves it)
  conv parameters = (k * k * channels_in + 1) * filters

Command line:
    python -m src.models.diagram            # from the config
    python -m src.models.diagram --model <best.keras>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping

from src.models.cnn import (EXTRACTOR_NAME, KERAS_AVAILABLE, OUTPUT_LAYER, ZCODE_LAYER,
                            expected_param_count, input_shape_from_cfg, model_settings)


def expected_layer_table(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every layer with its output shape and parameter count, from the config alone."""
    m = model_settings(cfg)
    h, w, c = input_shape_from_cfg(cfg)
    k = int(m["kernel_size"])
    rows: list[dict[str, Any]] = [{"part": "extractor", "layer": "frame", "type": "Input",
                                   "output": f"{h}x{w}x{c}", "params": 0}]
    if m["include_rescaling"]:
        rows.append({"part": "extractor", "layer": "rescale", "type": "Rescaling",
                     "output": f"{h}x{w}x{c}", "params": 0})
    for i, filters in enumerate(m["block_filters"], start=1):
        filters = int(filters)
        for j in range(1, int(m["convs_per_block"]) + 1):
            rows.append({"part": "extractor", "layer": f"b{i}_conv{j}", "type": f"Conv2D {k}x{k}, same",
                         "output": f"{h}x{w}x{filters}", "params": (k * k * c + 1) * filters})
            c = filters
            if m["use_batchnorm"]:
                rows.append({"part": "extractor", "layer": f"b{i}_bn{j}", "type": "BatchNormalization",
                             "output": f"{h}x{w}x{c}", "params": 4 * c})
            rows.append({"part": "extractor", "layer": f"b{i}_relu{j}", "type": "ReLU",
                         "output": f"{h}x{w}x{c}", "params": 0})
        h, w = h // 2, w // 2
        rows.append({"part": "extractor", "layer": f"b{i}_pool", "type": "MaxPooling2D 2x2",
                     "output": f"{h}x{w}x{c}", "params": 0})
    z_dim = c if m["global_pool"] == "avg" else h * w * c
    rows.append({"part": "extractor", "layer": ZCODE_LAYER,
                 "type": "GlobalAveragePooling2D" if m["global_pool"] == "avg" else "Flatten",
                 "output": str(z_dim), "params": 0})
    rows.append({"part": "head", "layer": "head_dropout", "type": f"Dropout {m['dropout_rate']}",
                 "output": str(z_dim), "params": 0})
    previous = z_dim
    for n, units in enumerate(m["dense_units"], start=1):
        rows.append({"part": "head", "layer": f"head_dense_{n}", "type": "Dense, ReLU",
                     "output": str(units), "params": (previous + 1) * int(units)})
        previous = int(units)
    rows.append({"part": "head", "layer": OUTPUT_LAYER, "type": "Dense, sigmoid",
                 "output": "1", "params": previous + 1})
    return rows


def shape_table_markdown(rows: list[dict[str, Any]], title: str) -> str:
    lines = [f"## {title}", "", "| Part | Layer | Type | Output shape | Parameters |",
             "|---|---|---|---|---:|"]
    lines += [f"| {r['part']} | `{r['layer']}` | {r['type']} | {r['output']} | {r['params']:,} |" for r in rows]
    total = sum(r["params"] for r in rows)
    lines += ["", f"**Total parameters: {total:,}**", ""]
    return "\n".join(lines)


def mermaid_diagram(cfg: Mapping[str, Any]) -> str:
    """Mermaid flowchart with the extractor boundary marked (shared with Role 5)."""
    m = model_settings(cfg)
    h, w, c = input_shape_from_cfg(cfg)
    k = int(m["kernel_size"])
    counts = expected_param_count(cfg)
    norm = " → BN" if m["use_batchnorm"] else ""
    lines = ["```mermaid", "flowchart TD",
             f'  IN["Input image<br/>{h}×{w}×{c}, pixels 0–1"]',
             '  subgraph FE["Feature extractor (shared with Role 5)"]']
    for i, filters in enumerate(m["block_filters"], start=1):
        h, w = h // 2, w // 2
        lines.append(f'    B{i}["Block {i}: {m["convs_per_block"]}× (Conv {k}×{k}, {filters}{norm} → ReLU)'
                     f'<br/>→ MaxPool 2×2 → {h}×{w}×{filters}"]')
    z_dim = counts["zcode_dim"]
    pool = "GlobalAveragePooling2D" if m["global_pool"] == "avg" else "Flatten"
    lines.append(f'    Z["z_code: {pool}<br/>→ {z_dim} numbers"]')
    lines.append("  end")
    lines.append(f'  D0["head_dropout (rate {m["dropout_rate"]})"]')
    chain = ["IN"] + [f"B{i}" for i in range(1, len(m["block_filters"]) + 1)] + ["Z", "D0"]
    for n, units in enumerate(m["dense_units"], start=1):
        lines.append(f'  D{n}["head_dense_{n}: Dense {units}, ReLU"]')
        chain.append(f"D{n}")
    lines.append('  OUT["p_smoke: Dense 1, sigmoid<br/>→ P(smoke)"]')
    chain.append("OUT")
    lines.append("  " + " --> ".join(chain))
    lines.append("```")
    lines.append("")
    lines.append(f"Parameters: {counts['total']:,} total, {counts['trainable']:,} trainable, "
                 f"{counts['non_trainable']:,} non-trainable (BatchNorm moving statistics). "
                 f"Feature extractor: {counts['extractor_total']:,}.")
    return "\n".join(lines)


def _output_shape(layer: Any) -> str:
    try:
        return "x".join(str(d) for d in layer.output.shape[1:])
    except Exception:  # some layer types do not expose .output the same way
        return "?"


def model_layer_table(model: Any) -> list[dict[str, Any]]:
    """Shape table read from a built Keras model (to compare with the expected one)."""
    from src.models.cnn import get_extractor

    rows = []
    extractor = get_extractor(model)
    for layer in extractor.layers:
        rows.append({"part": "extractor", "layer": layer.name, "type": layer.__class__.__name__,
                     "output": _output_shape(layer), "params": int(layer.count_params())})
    if model is not extractor:
        for layer in model.layers:
            if layer.name == EXTRACTOR_NAME or layer.__class__.__name__ == "InputLayer":
                continue
            rows.append({"part": "head", "layer": layer.name, "type": layer.__class__.__name__,
                         "output": _output_shape(layer), "params": int(layer.count_params())})
    return rows


def make_diagrams(cfg: Mapping[str, Any], model_path: str | Path | None = None,
                  out_dir: str | Path | None = None) -> dict[str, Any]:
    """Write the shape table, Mermaid diagram and (if possible) plot_model PNGs."""
    from src.training.config import resolve_repo_path

    out = Path(out_dir) if out_dir else resolve_repo_path(cfg["output"]["figures_dir"])
    out.mkdir(parents=True, exist_ok=True)
    expected_rows = expected_layer_table(cfg)
    text = shape_table_markdown(expected_rows, "Expected layers (computed from the config)")
    result: dict[str, Any] = {"mermaid": str(out / "architecture_mermaid.md")}
    (out / "architecture_mermaid.md").write_text("# Role 2 CNN architecture\n\n" + mermaid_diagram(cfg) + "\n",
                                                 encoding="utf-8")
    if not KERAS_AVAILABLE:
        result["png"] = "skipped: Keras is not installed (pip install -r requirements-role2.txt)"
    else:
        import keras

        from src.models.cnn import build_cnn, get_extractor

        model = keras.models.load_model(model_path) if model_path else build_cnn(cfg)
        built_rows = model_layer_table(model)
        text += "\n" + shape_table_markdown(built_rows, "Layers read from the built Keras model")
        if sum(r["params"] for r in built_rows) != sum(r["params"] for r in expected_rows):
            text += "\n> **Mismatch** between expected and built parameter counts — investigate.\n"
        try:
            keras.utils.plot_model(model, to_file=str(out / "architecture_full.png"), show_shapes=True,
                                   show_layer_names=True, expand_nested=True, dpi=150)
            keras.utils.plot_model(get_extractor(model), to_file=str(out / "architecture_extractor.png"),
                                   show_shapes=True, show_layer_names=True, dpi=150)
            result["png"] = [str(out / "architecture_full.png"), str(out / "architecture_extractor.png")]
        except (ImportError, OSError, FileNotFoundError) as exc:
            result["png"] = (f"skipped ({exc}). Install the drawing tools — Colab: "
                             "!apt-get -qq install graphviz && pip install pydot; "
                             "Mac: brew install graphviz && pip install pydot")
        if not (out / "architecture_full.png").exists() and "png" in result and isinstance(result["png"], list):
            result["png"] = "plot_model returned without writing a file (pydot/Graphviz missing?)"
    (out / "architecture_shapes.md").write_text("# Role 2 CNN — layer shapes\n\n" + text, encoding="utf-8")
    result["shape_table"] = str(out / "architecture_shapes.md")
    return result


def main(argv: list[str] | None = None) -> int:
    from src.training import config as config_mod
    from src.training import utils

    parser = argparse.ArgumentParser(description="Draw the Role 2 architecture diagram.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--model", help="Draw a saved .keras model instead of building from the config.")
    args = parser.parse_args(argv)
    cfg = config_mod.load_config(args.config, args.override)
    result = make_diagrams(cfg, args.model)
    for key, value in result.items():
        utils.tell(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
