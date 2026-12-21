"""Path Resolution Utility for Kidney Disease Multi-Model Classification.

Handles dynamic resolution between Local Windows/Linux environments
and Google Colab (Google Drive mounts), respecting environment variables
and configuration files.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


def is_running_in_colab() -> bool:
    """Detect if code is executing inside Google Colab environment.

    Returns:
        bool: True if running inside Google Colab, False otherwise.
    """
    return "google.colab" in sys.modules or os.path.exists("/content/drive")


def get_project_root() -> Path:
    """Get the absolute path to the project root directory.

    Returns:
        Path: Absolute path to the repository root.
    """
    # This file is located at <project_root>/src/utils/paths.py
    return Path(__file__).resolve().parent.parent.parent


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load the project YAML configuration.

    Args:
        config_path: Optional explicit path to config.yaml.
            If None, default location config/config.yaml is used.

    Returns:
        dict: Parsed configuration dictionary.
    """
    if config_path is None:
        config_path = get_project_root() / "config" / "config.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found at: {config_path}. "
            "Please ensure config/config.yaml exists in your project root."
        )

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config


def resolve_path(
    path_str: str | Path,
    base_dir: Optional[Path] = None,
) -> Path:
    """Resolve a relative or absolute path string into an absolute Path.

    Args:
        path_str: The path string to resolve.
        base_dir: Base directory to resolve relative paths against.
            Defaults to project root.

    Returns:
        Path: Absolute Path object.
    """
    path = Path(path_str)
    if path.is_absolute():
        return path

    if base_dir is None:
        base_dir = get_project_root()

    return (base_dir / path).resolve()


def get_dataset_root(
    config: Optional[Dict[str, Any]] = None,
    custom_root: Optional[str | Path] = None,
) -> Path:
    """Resolve the root directory where raw CT images are stored.

    Precedence:
    1. custom_root argument (if provided)
    2. KIDNEY_DATASET_ROOT environment variable (if set)
    3. config.yaml (auto-detects colab vs local)

    Args:
        config: Optional loaded configuration dictionary.
        custom_root: Explicit dataset root directory override.

    Returns:
        Path: Resolved absolute path to dataset root.
    """
    if custom_root:
        return Path(custom_root).resolve()

    env_override = os.environ.get("KIDNEY_DATASET_ROOT")
    if env_override:
        return resolve_path(env_override)

    if config is None:
        config = load_config()

    env_mode = config.get("paths", {}).get("environment", "auto")
    in_colab = is_running_in_colab() if env_mode == "auto" else (env_mode == "colab")

    if in_colab:
        colab_path = config["paths"]["colab"]["dataset_root"]
        return Path(colab_path)

    local_path = config["paths"]["local"]["dataset_root"]
    return resolve_path(local_path)


def get_manifest_path(
    config: Optional[Dict[str, Any]] = None,
    custom_path: Optional[str | Path] = None,
) -> Path:
    """Resolve the path to the verified CSV dataset manifest.

    Precedence:
    1. custom_path argument (if provided)
    2. MANIFEST_PATH environment variable (if set)
    3. config.yaml (auto-detects colab vs local)

    Args:
        config: Optional loaded configuration dictionary.
        custom_path: Explicit manifest file path override.

    Returns:
        Path: Resolved absolute path to dataset_manifest.csv.
    """
    if custom_path:
        return Path(custom_path).resolve()

    env_override = os.environ.get("MANIFEST_PATH")
    if env_override:
        return resolve_path(env_override)

    if config is None:
        config = load_config()

    env_mode = config.get("paths", {}).get("environment", "auto")
    in_colab = is_running_in_colab() if env_mode == "auto" else (env_mode == "colab")

    if in_colab:
        colab_manifest = config["paths"]["colab"]["manifest_path"]
        return Path(colab_manifest)

    local_manifest = config["paths"]["local"]["manifest_path"]
    return resolve_path(local_manifest)


def get_checkpoint_dir(
    config: Optional[Dict[str, Any]] = None,
    custom_dir: Optional[str | Path] = None,
) -> Path:
    """Resolve the directory where model checkpoints are saved.

    Args:
        config: Optional loaded configuration dictionary.
        custom_dir: Explicit checkpoint directory override.

    Returns:
        Path: Resolved absolute path to checkpoints directory.
    """
    if custom_dir:
        checkpoint_dir = Path(custom_dir).resolve()
    elif os.environ.get("CHECKPOINT_DIR"):
        checkpoint_dir = resolve_path(os.environ["CHECKPOINT_DIR"])
    else:
        if config is None:
            config = load_config()
        env_mode = config.get("paths", {}).get("environment", "auto")
        in_colab = is_running_in_colab() if env_mode == "auto" else (env_mode == "colab")

        if in_colab:
            checkpoint_dir = Path(config["paths"]["colab"]["checkpoint_dir"])
        else:
            checkpoint_dir = resolve_path(config["paths"]["local"]["checkpoint_dir"])

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return checkpoint_dir


def get_results_dir(
    config: Optional[Dict[str, Any]] = None,
    custom_dir: Optional[str | Path] = None,
) -> Path:
    """Resolve the directory for metrics, comparison charts, and artifacts.

    Args:
        config: Optional loaded configuration dictionary.
        custom_dir: Explicit results directory override.

    Returns:
        Path: Resolved absolute path to results directory.
    """
    if custom_dir:
        results_dir = Path(custom_dir).resolve()
    elif os.environ.get("RESULTS_DIR"):
        results_dir = resolve_path(os.environ["RESULTS_DIR"])
    else:
        if config is None:
            config = load_config()
        env_mode = config.get("paths", {}).get("environment", "auto")
        in_colab = is_running_in_colab() if env_mode == "auto" else (env_mode == "colab")

        if in_colab:
            results_dir = Path(config["paths"]["colab"]["results_dir"])
        else:
            results_dir = resolve_path(config["paths"]["local"]["results_dir"])

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "figures").mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics").mkdir(parents=True, exist_ok=True)
    return results_dir


def get_logs_dir(
    config: Optional[Dict[str, Any]] = None,
    custom_dir: Optional[str | Path] = None,
) -> Path:
    """Resolve the directory for application and training execution logs.

    Args:
        config: Optional loaded configuration dictionary.
        custom_dir: Explicit logs directory override.

    Returns:
        Path: Resolved absolute path to logs directory.
    """
    if custom_dir:
        logs_dir = Path(custom_dir).resolve()
    elif os.environ.get("LOGS_DIR"):
        logs_dir = resolve_path(os.environ["LOGS_DIR"])
    else:
        if config is None:
            config = load_config()
        env_mode = config.get("paths", {}).get("environment", "auto")
        in_colab = is_running_in_colab() if env_mode == "auto" else (env_mode == "colab")

        if in_colab:
            logs_dir = Path(config["paths"]["colab"]["logs_dir"])
        else:
            logs_dir = resolve_path(config["paths"]["local"]["logs_dir"])

    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir

