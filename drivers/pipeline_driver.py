"""
Master pipeline driver.
Orchestrates the entire inference pipeline by chaining sub-drivers.
"""
import time
import gc
from core.context import PipelineContext
from drivers import (
model_driver,
detection_driver,
localization_driver,
probing_driver,
verdict_driver
)
async def run_inference_pipeline(ctx: PipelineContext) -> PipelineContext:
    """
    The Master Driver. Chains all sub-drivers in sequence.
    """
    print("Starting CrashHive Inference Pipeline...")
    t0 = time.time()
    # 1. Load models (Heavy, do it once)
    ctx = await model_driver.load_models_driver(ctx)
    gc.collect()

    # 2. Process each image through the detection & VLM pipeline
    for v_idx, img in enumerate(ctx.images, 1):
        print(f"\n=== Image {v_idx}/{len(ctx.images)}: {ctx.files[v_idx - 1]} ===")
        
        # Run detection, localization, and probing drivers per image
        ctx = await detection_driver.run_detection_driver(ctx, v_idx, img)
        ctx = await localization_driver.run_localization_driver(ctx, v_idx, img)
        ctx = await probing_driver.run_probing_driver(ctx, v_idx, img)
        gc.collect()

    # 3. Compute final quorum verdicts across all views
    ctx = await verdict_driver.run_verdict_driver(ctx)
    gc.collect()

    print(f"\n Pipeline complete in {time.time() - t0:.1f}s")
    return ctx
