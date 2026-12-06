"""
Master pipeline helper.
Orchestrates the entire inference pipeline by chaining sub-helpers and running background jobs.
"""
import asyncio
import gc
import json
import os
import time
import traceback

from fastapi import HTTPException

from Config.settings import Settings
from Helper.detectionModule import detectionHelper
from Helper.localizationModule import localizationHelper
from Helper.modelModule import modelHelper
from Helper.pipelineModule.pipelineContext import PipelineContext
from Helper.probingModule import probingHelper
from Helper.verdictModule import verdictHelper
from Utils.jobStore import _set_job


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


async def run_inference_pipeline(ctx: PipelineContext) -> PipelineContext:
    """
    The Master Driver. Chains all sub-drivers in sequence.
    """
    print("Starting CrashHive Inference Pipeline...")
    t0 = time.time()
    # 1. Load models (Heavy, do it once)
    ctx = await modelHelper.load_models_driver(ctx)
    gc.collect()

    # 2. Process each image through the detection & VLM pipeline
    for v_idx, img in enumerate(ctx.images, 1):
        print(f"\n=== Image {v_idx}/{len(ctx.images)}: {ctx.files[v_idx - 1]} ===")

        # Run detection, localization, and probing drivers per image
        ctx = await detectionHelper.run_detection_driver(ctx, v_idx, img)
        ctx = await localizationHelper.run_localization_driver(ctx, v_idx, img)
        ctx = await probingHelper.run_probing_driver(ctx, v_idx, img)
        gc.collect()

    # 3. Compute final quorum verdicts across all views
    ctx = await verdictHelper.run_verdict_driver(ctx)
    gc.collect()

    print(f"\n Pipeline complete in {time.time() - t0:.1f}s")
    return ctx


def _run_pipeline_sync(ctx: PipelineContext, persist_output: bool = True) -> PipelineContext:
    """Execute the CPU-heavy inference pipeline inside a worker thread."""
    ctx.models = modelHelper._ensure_models_loaded(ctx.settings)
    result = asyncio.run(run_inference_pipeline(ctx))
    if persist_output and result.settings.output_dir:
        os.makedirs(result.settings.output_dir, exist_ok=True)
        out_path = os.path.join(result.settings.output_dir, "verdicts.json")
        with open(out_path, "w") as fh:
            json.dump(result.verdicts, fh, indent=2)
    return result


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
