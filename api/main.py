"""
FastAPI entrypoint for CrashHive backend.
"""
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# CPU and environment settings (must be set before torch/transformers imports if running standalone)
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import traceback
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel
from config.settings import Settings
from core.context import PipelineContext
from drivers.pipeline_driver import run_inference_pipeline
from utils.file_utils import load_images_from_dir
import uvicorn

app = FastAPI(
    title="CrashHive Backend",
    version="2.0.0",
    description="Modular car damage detection API"
)
class InferenceRequest(BaseModel):
    base_dir: str
    vehicle: str = "truck"
    max_images: int = 0
    output_dir: str = "outputs"

class InferenceResponse(BaseModel):
    status: str
    message: str
    output_dir: str

_GLOBAL_MODELS = {}

async def _run_pipeline_and_save(ctx: PipelineContext):
    """Background task to run pipeline and save results."""
    try:
        ctx.models = _GLOBAL_MODELS
        ctx = await run_inference_pipeline(ctx)
        # Save verdicts to JSON
        os.makedirs(ctx.settings.output_dir, exist_ok=True)
        with open(os.path.join(ctx.settings.output_dir, "verdicts.json"), "w") as fh:
            json.dump(ctx.verdicts, fh, indent=2)

        print(f"\n Verdicts saved to ./{ctx.settings.output_dir}/")
    except Exception as e:
        print(f"\n❌ Pipeline failed with error: {e}")
        traceback.print_exc()


@app.post("/analyze", response_model=InferenceResponse)
async def analyze_fleet(req: InferenceRequest, bg: BackgroundTasks):
    """
    Kick off the damage detection pipeline.
    Runs in background to avoid HTTP timeout.
    """
    if not os.path.isdir(req.base_dir):
        raise HTTPException(status_code=400, detail=f"Directory '{req.base_dir}' does not exist.")

    # Create settings from request
    settings = Settings(
        base_dir=req.base_dir,
        vehicle=req.vehicle,
        max_images=req.max_images,
        output_dir=req.output_dir
    )
    # Load images
    images, files = load_images_from_dir(settings.base_dir, settings.max_images)
    print(f"Using {len(images)} image(s) from {settings.base_dir}")

    # Initialize context
    ctx = PipelineContext(
        settings=settings,
        image_paths=[],
        images=images,
        files=files
    )

    # Fire and forget!
    bg.add_task(_run_pipeline_and_save, ctx)

    return InferenceResponse(
        status="accepted",
        message="Pipeline started. Check outputs folder.",
        output_dir=settings.output_dir
    )

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "version": "2.0.0"}

@app.get("/verdicts")
async def get_verdicts(output_dir: str = "outputs"):
    """Fetch verdicts from output directory."""
    path = os.path.join(output_dir, "verdicts.json")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Verdicts file not found yet. Analysis may still be in progress.")
    with open(path, "r") as fh:
        return json.load(fh)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)