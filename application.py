"""
FastAPI entrypoint for CrashHive backend.
"""
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# CPU-safe defaults (must be set before torch/transformers imports)
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import asyncio
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from API.analyzeController import router as analyze_router
from API.healthController import router as health_router
from API.jobController import router as job_router
from API.verdictController import router as verdict_router
from Config.settings import Settings
from Helper.modelModule.modelHelper import _ensure_models_loaded


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload ML models at startup when PRELOAD_MODELS is enabled."""
    startup_settings = Settings()
    if startup_settings.preload_models:
        await asyncio.to_thread(_ensure_models_loaded, startup_settings)
    yield


application = FastAPI(
    title="CrashHive Backend",
    version="2.0.0",
    description="Modular car damage detection API",
    lifespan=lifespan,
)
app = application

application.include_router(analyze_router)
application.include_router(job_router)
application.include_router(health_router)
application.include_router(verdict_router)


if __name__ == "__main__":
    uvicorn.run(application, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
