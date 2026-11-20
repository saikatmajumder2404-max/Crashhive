"""
Model loading driver.
Responsible for initializing all AI models into the context.
"""
import torch
from core.context import PipelineContext
from services import vlm_service, damage_service


async def load_models_driver(ctx: PipelineContext) -> PipelineContext:
    """Load all models into context."""
    print(" Loading models (grab a coffee, this takes a sec)...")
    # Set CPU threads
    torch.set_num_threads(ctx.settings.cpu_threads)
    print(f"transformers: {__import__('transformers').__version__} | "
        f"torch: {torch.__version__} | threads: {torch.get_num_threads()} | CPU-ONLY")

    # Load VLM
    if "vlm" not in ctx.models:
        ctx.models["vlm"] = vlm_service.load_qwen_vlm(ctx.settings)

    # Load YOLO
    if "yolo" not in ctx.models:
        ctx.models["yolo"] = damage_service.load_yolo_damage(ctx.settings)

    # Load SAM
    if "sam" not in ctx.models:
        ctx.models["sam"] = damage_service.load_sam(ctx.settings)

    print("✨ All models loaded and ready to go!\n")
    return ctx