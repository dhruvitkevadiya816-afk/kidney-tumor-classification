"""FastAPI Backend Application for Kidney CT Classification.

Provides endpoints for:
- Health check and GPU inspection: GET /health
- Models listing and availability: GET /models
- Comparative benchmark metrics: GET /comparison
- Real-time CT Image Inference: POST /predict
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from src.utils.logger import get_logger
from src.utils.paths import load_config, get_results_dir, is_running_in_colab
from src.inference.predictor import KidneyPredictor
from api.schemas import (
    HealthResponse,
    ModelsResponse,
    ModelAvailability,
    PredictionResponse,
    ModelComparisonResponse,
    ComparisonMetricItem,
)

logger = get_logger("kidney_api")

app = FastAPI(
    title="Kidney CT Multi-Model Classification API",
    description=(
        "Production-grade REST API serving VGG16, ResNet50, DenseNet121, "
        "and EfficientNetB0 for academic research and comparative benchmarking."
    ),
    version="1.0.0",
)

# Enable Cross-Origin Resource Sharing (CORS) for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows Next.js (http://localhost:3000)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Predictor Engine
predictor = KidneyPredictor()


@app.get("/", summary="API Root Information")
def root():
    return {
        "project": "Kidney Disease Multi-Model Classification",
        "description": "Comparative Deep Learning Study on Kidney CT Scans",
        "models": ["vgg16", "resnet50", "densenet121", "efficientnetb0"],
        "endpoints": {
            "health": "/health",
            "models": "/models",
            "comparison": "/comparison",
            "predict": "/predict [POST]",
            "docs": "/docs",
        },
    }


@app.get("/health", response_model=HealthResponse, summary="System Health & Hardware Check")
def health():
    gpu_found = False
    try:
        import tensorflow as tf

        gpu_found = len(tf.config.list_physical_devices("GPU")) > 0
    except Exception:
        pass

    return HealthResponse(
        status="healthy",
        project="kidney-disease-multi-model-ct",
        version="1.0.0",
        environment="colab" if is_running_in_colab() else "local",
        gpu_available=gpu_found,
    )


@app.get("/models", response_model=ModelsResponse, summary="List Supported Models & Checkpoints")
def get_models():
    available = predictor.get_available_models()
    model_objects = {
        name: ModelAvailability(
            available=info["available"],
            checkpoint_path=info["checkpoint_path"],
            size_mb=info["size_mb"],
        )
        for name, info in available.items()
    }

    # Identify champion model if summary file exists
    config = load_config()
    res_dir = get_results_dir(config)
    champ_json = res_dir / "metrics" / "champion_model.json"
    champion_arch = None
    if champ_json.exists():
        try:
            with open(champ_json, "r", encoding="utf-8") as f:
                champ_data = json.load(f)
                champion_arch = champ_data.get("champion_architecture")
        except Exception:
            pass

    return ModelsResponse(
        supported_models=list(available.keys()),
        models=model_objects,
        champion_model=champion_arch,
    )


@app.get("/comparison", response_model=ModelComparisonResponse, summary="Retrieve Benchmark Metrics")
def get_comparison():
    config = load_config()
    res_dir = get_results_dir(config)
    comp_csv = res_dir / "metrics" / "model_comparison_table.csv"
    champ_json = res_dir / "metrics" / "champion_model.json"

    champion_arch = None
    if champ_json.exists():
        try:
            with open(champ_json, "r", encoding="utf-8") as f:
                champ_data = json.load(f)
                champion_arch = champ_data.get("champion_architecture")
        except Exception:
            pass

    if not comp_csv.exists():
        return ModelComparisonResponse(
            status="no_benchmark_data",
            champion_architecture=None,
            metrics=[],
            source="Benchmark table not yet generated. Run training and evaluation first.",
        )

    try:
        df = pd.read_csv(comp_csv)
        items = []
        for _, row in df.iterrows():
            items.append(
                ComparisonMetricItem(
                    architecture=str(row["architecture"]),
                    accuracy=float(row.get("accuracy", 0.0)),
                    macro_f1=float(row.get("macro_f1", 0.0)),
                    macro_precision=float(row.get("macro_precision", 0.0)),
                    macro_recall=float(row.get("macro_recall", 0.0)),
                    roc_auc_macro=float(row["roc_auc_macro"]) if pd.notnull(row.get("roc_auc_macro")) else None,
                    latency_ms=float(row["latency_ms"]) if pd.notnull(row.get("latency_ms")) else None,
                    is_champion=bool(row.get("is_champion", False)),
                )
            )
        return ModelComparisonResponse(
            status="success",
            champion_architecture=champion_arch,
            metrics=items,
            source=str(comp_csv),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error reading comparison metrics: {str(e)}",
        )


@app.post("/predict", response_model=PredictionResponse, summary="Classify a Kidney CT Image")
async def predict_ct(
    file: UploadFile = File(..., description="CT image file (PNG, JPEG, etc.)"),
    architecture: str = Form("vgg16", description="Target model (vgg16, resnet50, densenet121, efficientnetb0)"),
):
    arch = architecture.strip().lower()
    if arch not in predictor.get_available_models():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported architecture '{architecture}'. Choose from: {list(predictor.get_available_models().keys())}",
        )

    # Validate image content-type
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded file must be an image. Received type: {file.content_type}",
        )

    try:
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty (0 bytes).",
            )

        result = predictor.predict(image_bytes, architecture=arch, filename=file.filename)
        return PredictionResponse(**result)

    except (FileNotFoundError, RuntimeError) as fnf:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(fnf),
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(ve),
        )
    except Exception as e:
        logger.exception("Inference error for architecture %s: %s", arch, str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference execution failed: {str(e)}",
        )
