"""Analysis endpoints controller."""
import asyncio
import os
from typing import List, Optional
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile

from API.schemas import InferenceRequest, InferenceResponse
from Config.settings import Settings
from Helper.pipelineModule.pipelineContext import PipelineContext
from Helper.pipelineModule.pipelineHelper import (
    _run_pipeline_job,
    _run_pipeline_sync,
    _validate_vehicle,
)
from Utils.fileUtils import load_images_from_bytes, load_images_from_dir
from Utils.jobStore import _JOBS, _JOBS_LOCK, _set_job

router = APIRouter()


@router.post("/analyze", response_model=InferenceResponse)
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


@router.post("/analyze/upload")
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
