"""Pydantic Request and Response Schemas for FastAPI."""

from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., json_schema_extra={"example": "healthy"})
    project: str = Field(..., json_schema_extra={"example": "kidney-disease-multi-model-ct"})
    version: str = Field(..., json_schema_extra={"example": "1.0.0"})
    environment: str = Field(..., json_schema_extra={"example": "local"})
    gpu_available: bool = Field(..., json_schema_extra={"example": False})


class ModelAvailability(BaseModel):
    available: bool
    checkpoint_path: Optional[str] = None
    size_mb: Optional[float] = None


class ModelsResponse(BaseModel):
    supported_models: List[str]
    models: Dict[str, ModelAvailability]
    champion_model: Optional[str] = None


class PredictionResponse(BaseModel):
    predicted_class: str = Field(..., description="Predicted diagnosis: Normal, Cyst, Tumor, or Stone")
    class_index: int = Field(..., description="Integer label: 0=Normal, 1=Cyst, 2=Tumor, 3=Stone")
    confidence: float = Field(..., description="Confidence score of top class [0.0 - 1.0]")
    probabilities: Dict[str, float] = Field(..., description="Normalized probability distribution")
    inference_time_ms: float = Field(..., description="Execution time in milliseconds")
    architecture_used: str = Field(..., description="Model architecture used for inference")
    original_image_size: str = Field(..., description="Original width x height before 224x224 resizing")
    disclaimer: str = Field(default="")


class ComparisonMetricItem(BaseModel):
    architecture: str
    accuracy: float
    macro_f1: float
    macro_precision: float
    macro_recall: float
    roc_auc_macro: Optional[float] = None
    latency_ms: Optional[float] = None
    is_champion: Optional[bool] = False


class ModelComparisonResponse(BaseModel):
    status: str
    champion_architecture: Optional[str] = None
    metrics: List[ComparisonMetricItem]
    source: str
