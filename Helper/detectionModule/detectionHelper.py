"""
Detection driver.
Runs YOLO damage detection + SAM mask refinement.
"""
import numpy as np

from Helper.detectionModule import yoloSamHelper
from Helper.pipelineModule.pipelineContext import PipelineContext


async def run_detection_driver(ctx: PipelineContext, view_idx: int, img) -> PipelineContext:
    """Run YOLO + SAM detection for one image."""
    bgr_full = np.array(img)[:, :, ::-1].copy()
    # 1. YOLO damage detection
    dmgs_raw = yoloSamHelper.yolo_damage(
        ctx.models["yolo"],
        bgr_full,
        conf=ctx.settings.yolo_conf,
        imgsz=ctx.settings.yolo_imgsz
    )
    print(f"  YOLO found {len(dmgs_raw)} damage region(s)")

    # 2. SAM mask refinement
    try:
        sam_masks = yoloSamHelper.get_sam_masks(
            ctx.models["sam"],
            img,
            [d[3] for d in dmgs_raw]
        )
    except Exception as e:
        print(f"  SAM failed, using YOLO masks: {e}")
        sam_masks = [d[2] for d in dmgs_raw]

    # 3. Combine YOLO + SAM masks
    dmgs = []
    for i, (c, n, ym, b) in enumerate(dmgs_raw):
        sm = sam_masks[i]
        # Sanity check: if SAM mask is empty or absurdly bigger, keep YOLO mask
        use = sm if (sm.sum() > 0 and sm.sum() < 4 * max(ym.sum(), 1)) else ym
        dmgs.append((i + 1, c, n, use, b))

    # Store in context
    ctx.damage_masks[view_idx] = dmgs

    return ctx
