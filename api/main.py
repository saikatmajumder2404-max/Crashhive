"""
FastAPI entrypoint for CrashHive backend.
"""
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# CPU-safe defaults (must be set before torch/transformers imports)
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import asyncio
import json
import threading
import traceback
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional
from uuid import uuid4

import uvicorn
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from config.settings import Settings
from core.context import PipelineContext
from drivers.model_driver import load_models_driver
from drivers.pipeline_driver import run_inference_pipeline
from utils.file_utils import load_images_from_bytes, load_images_from_dir

_GLOBAL_MODELS: Dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


class InferenceRequest(BaseModel):
    base_dir: str
    vehicle: str = "truck"
    max_images: int = 0
    output_dir: str = "outputs"


class InferenceResponse(BaseModel):
    status: str
    message: str
    output_dir: str
    job_id: str


def _validate_vehicle(vehicle: str) -> Settings:
    """Validate vehicle type against configured parts mapping."""
    probe = Settings()
    if vehicle not in probe.parts_by_vehicle:
        allowed = ", ".join(sorted(probe.parts_by_vehicle))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported vehicle '{vehicle}'. Choose one of: {allowed}.",
        )
    return probe


def _ensure_models_loaded(settings: Settings) -> Dict[str, Any]:
    """Thread-safe lazy/startup loader for shared model instances."""
    if {"vlm", "yolo", "sam"}.issubset(_GLOBAL_MODELS):
        return _GLOBAL_MODELS

    with _MODEL_LOCK:
        if {"vlm", "yolo", "sam"}.issubset(_GLOBAL_MODELS):
            return _GLOBAL_MODELS
        ctx = PipelineContext(settings=settings, image_paths=[], models=_GLOBAL_MODELS)
        asyncio.run(load_models_driver(ctx))
        _GLOBAL_MODELS.update(ctx.models)
    return _GLOBAL_MODELS


def _run_pipeline_sync(ctx: PipelineContext, persist_output: bool = True) -> PipelineContext:
    """Execute the CPU-heavy inference pipeline inside a worker thread."""
    ctx.models = _ensure_models_loaded(ctx.settings)
    result = asyncio.run(run_inference_pipeline(ctx))
    if persist_output and result.settings.output_dir:
        os.makedirs(result.settings.output_dir, exist_ok=True)
        out_path = os.path.join(result.settings.output_dir, "verdicts.json")
        with open(out_path, "w") as fh:
            json.dump(result.verdicts, fh, indent=2)
    return result


def _set_job(job_id: str, **updates: Any) -> None:
    """Update job metadata safely across threads."""
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update(updates)


async def _run_pipeline_job(job_id: str, ctx: PipelineContext, persist_output: bool = True) -> None:
    """Background task wrapper offloading inference to a thread."""
    _set_job(job_id, status="running")
    try:
        result = await asyncio.to_thread(_run_pipeline_sync, ctx, persist_output)
        _set_job(
            job_id,
            status="completed",
            verdicts=result.verdicts,
            records_count=len(result.records),
        )
    except Exception as exc:
        traceback.print_exc()
        _set_job(job_id, status="failed", error=str(exc))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload ML models at startup when PRELOAD_MODELS is enabled."""
    startup_settings = Settings()
    if startup_settings.preload_models:
        await asyncio.to_thread(_ensure_models_loaded, startup_settings)
    yield


app = FastAPI(
    title="CrashHive Backend",
    version="2.0.0",
    description="Modular car damage detection API",
    lifespan=lifespan,
)


@app.post("/analyze", response_model=InferenceResponse)
async def analyze_fleet(req: InferenceRequest, bg: BackgroundTasks):
    """Kick off the damage detection pipeline from a server-side directory."""
    _validate_vehicle(req.vehicle)
    if not os.path.isdir(req.base_dir):
        raise HTTPException(status_code=400, detail=f"Directory '{req.base_dir}' does not exist.")

    settings = Settings(
        base_dir=req.base_dir,
        vehicle=req.vehicle,
        max_images=req.max_images,
        output_dir=req.output_dir,
    )
    images, files = load_images_from_dir(settings.base_dir, settings.max_images)
    if not images:
        raise HTTPException(status_code=400, detail=f"No supported images found in '{req.base_dir}'.")

    job_id = uuid4().hex
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "vehicle": settings.vehicle,
            "image_count": len(images),
            "output_dir": settings.output_dir,
            "verdicts": None,
            "error": None,
        }

    ctx = PipelineContext(
        settings=settings,
        image_paths=[],
        images=images,
        files=files,
    )
    bg.add_task(_run_pipeline_job, job_id, ctx, True)

    return InferenceResponse(
        status="accepted",
        message="Pipeline started. Poll /jobs/{job_id} or check outputs folder.",
        output_dir=settings.output_dir,
        job_id=job_id,
    )


@app.post("/analyze/upload")
async def analyze_upload(
    bg: BackgroundTasks,
    files: List[UploadFile] = File(...),
    vehicle: str = Form("truck"),
    sync: bool = Form(False),
    output_dir: Optional[str] = Form(None),
):
    """Run or queue damage detection directly from uploaded image files."""
    _validate_vehicle(vehicle)

    raw_items = []
    for upload in files:
        raw_items.append((upload.filename or "upload.png", await upload.read()))

    try:
        images, filenames = load_images_from_bytes(raw_items)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    resolved_output = output_dir or ""
    settings = Settings(vehicle=vehicle, output_dir=resolved_output)
    ctx = PipelineContext(
        settings=settings,
        image_paths=[],
        images=images,
        files=filenames,
    )

    job_id = uuid4().hex
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "vehicle": vehicle,
            "image_count": len(images),
            "output_dir": resolved_output or None,
            "verdicts": None,
            "error": None,
        }

    if sync:
        _set_job(job_id, status="running")
        try:
            result = await asyncio.to_thread(_run_pipeline_sync, ctx, bool(resolved_output))
        except Exception as exc:
            _set_job(job_id, status="failed", error=str(exc))
            raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
        _set_job(
            job_id,
            status="completed",
            verdicts=result.verdicts,
            records_count=len(result.records),
        )
        return _JOBS[job_id]

    bg.add_task(_run_pipeline_job, job_id, ctx, bool(resolved_output))
    return {
        "status": "accepted",
        "job_id": job_id,
        "image_count": len(images),
        "message": "Pipeline started. Poll /jobs/{job_id} for results.",
    }


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    """Return status and verdicts for a queued or completed inference job."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "2.0.0",
        "models_loaded": {"vlm", "yolo", "sam"}.issubset(_GLOBAL_MODELS),
    }


@app.get("/verdicts")
async def get_verdicts(output_dir: str = "outputs"):
    """Fetch verdicts from output directory."""
    path = os.path.join(output_dir, "verdicts.json")
    if not os.path.exists(path):
        raise HTTPException(
            status_code=404,
            detail="Verdicts file not found yet. Analysis may still be in progress.",
        )
    with open(path, "r") as fh:
        return json.load(fh)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
