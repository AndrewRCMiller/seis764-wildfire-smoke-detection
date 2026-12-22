"""Small helpers shared by the Role 2 scripts.

Contents: logging, random seeds, run IDs, library/GPU version information,
JSON files, file fingerprints, and the yes/no questions the launcher asks.
Nothing here needs TensorFlow at import time.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import platform
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

LOGGER_NAME = "role2"

# If any of these environment variables is set we never wait for keyboard
# input: CI servers and pytest runs have nobody to answer (master prompt 6.2).
NO_PROMPT_ENV_VARS = ("CI", "PYTEST_CURRENT_TEST")


# ---------------------------------------------------------------------------
# Logging and messages
# ---------------------------------------------------------------------------
def setup_logging(debug: bool = False) -> logging.Logger:
    """Configure the 'role2' logger once (INFO by default, DEBUG with --debug)."""
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(LOGGER_NAME)


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    return logging.getLogger(name)


def tell(message: str = "") -> None:
    """Print a message meant for the person running the program.

    Library code normally uses ``logging``; questions and summaries for the
    user are printed so they always appear, whatever the log level.
    """
    print(message, flush=True)


# ---------------------------------------------------------------------------
# Time stamps, run IDs, seeds
# ---------------------------------------------------------------------------
def now_stamp() -> str:
    """Local time as YYYYMMDD-HHMMSS (sortable, safe in file names)."""
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def make_run_id(run_name: str) -> str:
    """A unique, readable run ID such as ``cnn_baseline_20261109-181500``."""
    return f"{run_name}_{now_stamp()}"


def set_seeds(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and Keras/TensorFlow random numbers.

    Same idea as ``random_state=42`` in scikit-learn. With
    ``deterministic=True`` TensorFlow also uses repeatable (slower) GPU
    operations; without it, GPU runs can still differ slightly.
    """
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    try:
        import keras

        keras.utils.set_random_seed(seed)
    except ImportError:  # data-only tools run without Keras
        pass
    if deterministic:
        import tensorflow as tf

        tf.config.experimental.enable_op_determinism()


# ---------------------------------------------------------------------------
# Versions and hardware (saved with every run: versions.json)
# ---------------------------------------------------------------------------
def _module_version(name: str) -> str:
    try:
        module = __import__(name)
        return str(getattr(module, "__version__", "unknown"))
    except ImportError:
        return "not installed"


def collect_versions() -> dict[str, Any]:
    """Python, library versions and GPU names, for reproducibility."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for name in ("numpy", "pandas", "tensorflow", "keras", "sklearn", "PIL", "yaml"):
        info[name] = _module_version(name)
    info["gpus"] = []
    try:
        import tensorflow as tf

        for gpu in tf.config.list_physical_devices("GPU"):
            details = tf.config.experimental.get_device_details(gpu)
            info["gpus"].append(details.get("device_name", gpu.name))
    except ImportError:
        info["gpus"] = ["TensorFlow not installed"]
    except Exception as exc:  # GPU queries can fail on unusual drivers
        info["gpus"] = [f"could not query GPUs: {exc}"]
    return info


def keras_major_version() -> int | None:
    try:
        import keras

        return int(str(keras.__version__).split(".")[0])
    except (ImportError, ValueError):
        return None


def warn_if_old_keras(logger: logging.Logger | None = None) -> None:
    """This code targets Keras 3 (TensorFlow 2.16+). Explain Keras 2 differences."""
    logger = logger or get_logger()
    major = keras_major_version()
    if major is not None and major < 3:
        logger.warning(
            "Keras %s detected; this code targets Keras 3 (TensorFlow 2.16+). With Keras 2, "
            "the .keras checkpoint format needs TensorFlow 2.12 or newer, and some layer "
            "attributes differ. Upgrade with: pip install -U tensorflow", major)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _json_default(obj: Any) -> Any:
    """Make NumPy numbers, paths and dates JSON-friendly."""
    try:
        import numpy as np

        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (dt.datetime, dt.date)):
        return obj.isoformat()
    return str(obj)


def write_json(path: str | Path, obj: Any) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)
    return out


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path: str | Path, extra_paths: Iterable[str | Path] = ()) -> str:
    """SHA-256 fingerprint of a file (plus optional extra files, e.g. a splits CSV).

    If even one character of the manifest changes, the fingerprint changes,
    so each trained model can be traced to the exact data it saw.
    """
    digest = hashlib.sha256()
    for p in [path, *extra_paths]:
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def latest_run_dir(experiments_dir: str | Path) -> Path | None:
    """Most recent run folder that finished writing run_info.json."""
    runs = Path(experiments_dir) / "runs"
    if not runs.is_dir():
        return None
    finished = [p for p in runs.iterdir() if (p / "run_info.json").is_file()]
    return max(finished, key=lambda p: (p / "run_info.json").stat().st_mtime) if finished else None


def load_run_info(run_dir: str | Path) -> dict[str, Any]:
    info_path = Path(run_dir) / "run_info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"No run_info.json in {run_dir}. Train a model first "
                                "(menu option 4 or 5), or pass --run-dir / --model.")
    return read_json(info_path)


# ---------------------------------------------------------------------------
# Talking to the user
# ---------------------------------------------------------------------------
def is_interactive(no_prompt: bool = False) -> bool:
    """True if a person can answer questions typed at the keyboard.

    Interactive: a terminal, or IPython/Jupyter/Colab (``%run run_role2.py``).
    Never interactive: ``--no-prompt``, or when CI / PYTEST_CURRENT_TEST is set.
    Functions that ask questions accept ``interactive=True`` explicitly so the
    tests can simulate a person typing (with a fake ``input`` function).
    """
    if no_prompt or any(os.environ.get(var) for var in NO_PROMPT_ENV_VARS):
        return False
    try:
        if sys.stdin is not None and sys.stdin.isatty():
            return True
    except (AttributeError, ValueError):
        pass
    try:
        from IPython import get_ipython

        if get_ipython() is not None:
            return True
    except ImportError:
        pass
    return False


def ask_yes_no(question: str, default: bool, *, interactive: bool,
               assume_yes: bool = False,
               input_fn: Callable[[str], str] = input) -> bool:
    """Ask a yes/no question; return ``default`` if nobody can or should answer.

    ``assume_yes`` (the --yes flag) skips the question and uses the default.
    """
    if assume_yes or not interactive:
        return default
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        answer = input_fn(f"{question} {suffix} ").strip().lower()
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        tell("Please answer y or n.")
