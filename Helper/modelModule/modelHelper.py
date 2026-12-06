"""
Model loading helper.
Responsible for initializing and caching all AI models into the context.
"""
import asyncio
import gc
import sys
import threading
from typing import Any, Dict

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, SamModel, SamProcessor
from ultralytics import YOLO
from ultralytics.nn.modules import block, head

from Config.settings import Settings
from Helper.pipelineModule.pipelineContext import PipelineContext

_GLOBAL_MODELS: Dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()


# Fix for older YOLO model compatibility
class Segment26(head.Segment):
    """Compatibility wrapper for older YOLO segmentation models."""
    pass


class Proto26(block.Proto):
    """Compatibility wrapper for older YOLO proto models."""
    pass


# Register the classes so torch.load can find them
head.Segment26 = Segment26
sys.modules['ultralytics.nn.modules.head'].Segment26 = Segment26
block.Proto26 = Proto26
sys.modules['ultralytics.nn.modules.block'].Proto26 = Proto26


def load_qwen_vlm(settings):
    print(f"Loading {settings.model_id} ...")

    processor = AutoProcessor.from_pretrained(settings.model_id)
    tokenizer = AutoTokenizer.from_pretrained(settings.model_id)

    target_dtype = torch.bfloat16 if settings.dtype == "bfloat16" else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(
        settings.model_id,
        dtype=target_dtype,
        low_cpu_mem_usage=True
    ).eval()
    gc.collect()

    LETTERS = "ABCDE"
    letter_ids = [tokenizer.encode(l, add_special_tokens=False)[-1] for l in LETTERS]

    return {"processor": processor, "tokenizer": tokenizer, "model": model, "letter_ids": letter_ids}


def load_yolo_damage(settings) -> YOLO:
    """Load YOLO damage segmentation model."""
    print("Loading YOLO damage model ...")
    return YOLO(hf_hub_download("mitbersh/car-damage-segmentation", "damage_segmentation.pt"))


def load_sam(settings) -> dict:
    """Load SAM (Segment Anything Model) for mask refinement."""
    print("Loading SAM ...")
    processor = SamProcessor.from_pretrained("facebook/sam-vit-base")
    model = SamModel.from_pretrained("facebook/sam-vit-base").eval()
    return {"processor": processor, "model": model}


async def load_models_driver(ctx: PipelineContext) -> PipelineContext:
    """Load all models into context."""
    print(" Loading models (grab a coffee, this takes a sec)...")
    # Set CPU threads
    torch.set_num_threads(ctx.settings.cpu_threads)
    print(f"transformers: {__import__('transformers').__version__} | "
        f"torch: {torch.__version__} | threads: {torch.get_num_threads()} | CPU-ONLY")

    # Load VLM
    if "vlm" not in ctx.models:
        ctx.models["vlm"] = load_qwen_vlm(ctx.settings)

    # Load YOLO
    if "yolo" not in ctx.models:
        ctx.models["yolo"] = load_yolo_damage(ctx.settings)

    # Load SAM
    if "sam" not in ctx.models:
        ctx.models["sam"] = load_sam(ctx.settings)

    print("✨ All models loaded and ready to go!\n")
    return ctx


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
