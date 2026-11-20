"""
Localization driver.
Uses VLM to find part bounding boxes.
"""
import time
from core.context import PipelineContext
from services import vlm_service


async def run_localization_driver(ctx: PipelineContext, view_idx: int, img) -> PipelineContext:
    """Run VLM part localization for one image."""
    t0 = time.time()
    parts_found = vlm_service.localize_parts(
    ctx.models["vlm"],
    img,
    ctx.settings.parts,
    ctx.settings.vlm_side,
    ctx.settings.pad,
    ctx.settings.min_side
)

    print(f"  VLM localised {len(parts_found)} part(s) in {time.time() - t0:.0f}s")

    # Store in context
    ctx.part_boxes[view_idx] = parts_found

    return ctx