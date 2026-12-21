"""Optional MLflow Experiment Tracking Integration.

Logs hyperparameters, training histories, validation/test metrics,
and model artifacts to an MLflow Tracking Server or local directory.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional
from src.utils.logger import get_logger
from src.utils.paths import load_config

logger = get_logger(__name__)


class ExperimentTracker:
    """Manages experiment logging with MLflow."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_config()
        self.mlflow_cfg = self.config.get("mlflow", {})
        self.enabled = self.mlflow_cfg.get("enabled", False)
        self.tracking_uri = os.environ.get(
            "MLFLOW_TRACKING_URI",
            self.mlflow_cfg.get("tracking_uri", "mlruns"),
        )
        self.experiment_name = os.environ.get(
            "MLFLOW_EXPERIMENT_NAME",
            self.mlflow_cfg.get("experiment_name", "Kidney_CT_Multi_Model_Comparison"),
        )
        self._mlflow = None

        if self.enabled:
            self._setup_mlflow()

    def _setup_mlflow(self):
        try:
            import mlflow

            self._mlflow = mlflow
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)
            logger.info(
                "MLflow tracking initialized: URI=%s, Experiment=%s",
                self.tracking_uri,
                self.experiment_name,
            )
        except ImportError:
            logger.warning(
                "MLflow is not installed. Experiment tracking will be disabled."
            )
            self.enabled = False

    def log_run(
        self,
        architecture: str,
        params: Dict[str, Any],
        metrics: Dict[str, float],
        artifacts: Optional[Dict[str, Path | str]] = None,
        run_name: Optional[str] = None,
    ):
        """Log a complete training or evaluation run to MLflow."""
        if not self.enabled or self._mlflow is None:
            logger.info("MLflow logging disabled. Skipping run logging for %s.", architecture)
            return

        run_title = run_name or f"{architecture}_run"
        with self._mlflow.start_run(run_name=run_title):
            # Log hyperparameters
            self._mlflow.log_param("architecture", architecture)
            for k, v in params.items():
                self._mlflow.log_param(k, v)

            # Log evaluation metrics
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self._mlflow.log_metric(k, float(v))

            # Log artifacts (figures, CSVs, model summaries)
            if artifacts:
                for art_name, art_path in artifacts.items():
                    p = Path(art_path)
                    if p.exists():
                        self._mlflow.log_artifact(str(p), artifact_path=art_name)

            logger.info("Successfully logged %s run to MLflow.", architecture)
