"""Measure inference speed and model size (project goal: speed).

Method (state it in the report exactly like this):
* batch size 1 (one camera frame at a time, as in monitoring)
* 10 warm-up calls first (the first calls include one-time graph building)
* then 200 timed calls of ``model(x, training=False)`` with ``time.perf_counter()``
  (course NN-6 p.22 — ``time.clock()`` no longer exists in current Python)
* report mean, median and 95th percentile in milliseconds, plus the hardware
* model-only by default; ``--include-preprocessing`` also times reading,
  decoding and resizing real clean-data JPEGs

Numbers only mean something together with the hardware they were measured on.

Command line:
    python -m src.evaluation.benchmark --run-dir experiments/runs/<run_id>
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def device_description() -> dict[str, Any]:
    from src.training.utils import collect_versions

    info = collect_versions()
    return {"gpus": info.get("gpus"), "platform": info.get("platform"),
            "tensorflow": info.get("tensorflow"), "keras": info.get("keras")}


def _stats(seconds: list[float]) -> dict[str, float]:
    ms = np.array(seconds) * 1000.0
    return {"mean_ms": round(float(ms.mean()), 3), "median_ms": round(float(np.median(ms)), 3),
            "p95_ms": round(float(np.percentile(ms, 95)), 3), "runs": int(len(ms))}


def benchmark_model(model_path: str | Path, cfg: Mapping[str, Any], *, warmup: int = 10,
                    runs: int = 200, include_preprocessing: bool = False,
                    sample_paths: list[str] | None = None) -> dict[str, Any]:
    """Time single-image inference; optionally include JPEG preprocessing."""
    import keras

    from src.models.cnn import input_shape_from_cfg

    model = keras.models.load_model(model_path)
    height, width, channels = input_shape_from_cfg(cfg)
    low, high = cfg["data"].get("pixel_range") or [0.0, 255.0]
    rng = np.random.default_rng(0)
    x = rng.uniform(low, high, size=(1, height, width, channels)).astype("float32")

    for _ in range(warmup):
        model(x, training=False)
    seconds = []
    for _ in range(runs):
        start = time.perf_counter()
        model(x, training=False)
        seconds.append(time.perf_counter() - start)

    path = Path(model_path)
    result: dict[str, Any] = {
        "model_path": str(path),
        "model_file_size_mb": round(path.stat().st_size / 1e6, 3),
        "input_shape": [height, width, channels],
        "batch_size": 1,
        "warmup_calls": warmup,
        "model_only": _stats(seconds),
        "includes": "model call only (no file reading, decoding or resizing)",
        "device": device_description(),
    }
    if include_preprocessing and sample_paths:
        from src.training.data import preprocess_path

        for p in sample_paths[:3]:  # warm up the decoding path too
            model(preprocess_path(p, cfg)[None, ...], training=False)
        end_to_end = []
        for p in sample_paths:
            start = time.perf_counter()
            model(preprocess_path(p, cfg)[None, ...], training=False)
            end_to_end.append(time.perf_counter() - start)
        result["with_preprocessing"] = _stats(end_to_end)
        result["with_preprocessing"]["includes"] = "read JPEG + decode + resize + scale + model call"
    return result


def main(argv: list[str] | None = None) -> int:
    from src.training import config as config_mod
    from src.training import utils
    from src.training.data_access import CleanDataError, add_data_arguments, get_clean_data_from_args

    parser = argparse.ArgumentParser(description="Benchmark single-image inference speed.")
    add_data_arguments(parser)
    parser.add_argument("--run-dir", help="Run folder (default: most recent run).")
    parser.add_argument("--model", help="A .keras file to benchmark instead.")
    parser.add_argument("--include-preprocessing", action="store_true",
                        help="Also time JPEG reading/decoding/resizing (needs the clean data).")
    args = parser.parse_args(argv)
    utils.setup_logging()
    cfg = config_mod.load_config(args.config, args.override)
    dirs = config_mod.resolve_output_dirs(cfg)
    if args.model:
        model_path, run_id = args.model, Path(args.model).parent.name
    else:
        run_dir = Path(args.run_dir) if args.run_dir else utils.latest_run_dir(dirs["experiments_dir"])
        if run_dir is None:
            utils.tell("No trained model found. Train first, or pass --model <file.keras>.")
            return 2
        info = utils.load_run_info(run_dir)
        model_path, run_id = info["best_model"], info["run_id"]
    paths = None
    if args.include_preprocessing:
        try:
            source = get_clean_data_from_args(args, cfg, offer_local_copy=False)
        except CleanDataError as exc:
            utils.tell(f"DATA PROBLEM: {exc}")
            return 2
        val = source.split_frame(cfg["data"]["val_split"])
        paths = val["abs_path"].sample(n=min(100, len(val)), random_state=0).tolist()
    ev = cfg.get("evaluation", {})
    result = benchmark_model(model_path, cfg, warmup=int(ev.get("benchmark_warmup", 10)),
                             runs=int(ev.get("benchmark_runs", 200)),
                             include_preprocessing=args.include_preprocessing, sample_paths=paths)
    out = utils.write_json(dirs["metrics_dir"] / f"benchmark_{run_id}_{utils.now_stamp()}.json", result)
    utils.tell(f"Median {result['model_only']['median_ms']} ms per image (model only); "
               f"file size {result['model_file_size_mb']} MB. Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
