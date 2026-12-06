"""Health check controller."""
from fastapi import APIRouter

from Helper.modelModule.modelHelper import _GLOBAL_MODELS

router = APIRouter()


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "2.0.0",
        "models_loaded": {"vlm", "yolo", "sam"}.issubset(_GLOBAL_MODELS),
    }
