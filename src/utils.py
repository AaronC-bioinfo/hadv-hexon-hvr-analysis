"""
utils.py — Shared utilities: config loading, logging setup, path helpers.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load and return the YAML configuration file."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open("r") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str, log_dir: str | Path | None = None) -> logging.Logger:
    """
    Return a configured logger writing to stdout and (optionally) a file.

    Parameters
    ----------
    name    : Logger name (typically the module ``__name__``).
    log_dir : If provided, a rotating file handler is added.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # avoid duplicate handlers on re-import

    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / f"{name.split('.')[-1]}.log")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def ensure_dirs(*paths: str | Path) -> None:
    """Create directories (and parents) if they do not exist."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def project_paths(cfg: dict[str, Any], base: str | Path = ".") -> dict[str, Path]:
    """
    Resolve all configured paths relative to *base* and return as a dict.
    Directories are created automatically.
    """
    base = Path(base)
    paths = {
        key: base / val
        for key, val in cfg["paths"].items()
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths
