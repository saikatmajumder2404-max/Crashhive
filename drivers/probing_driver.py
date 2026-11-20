"""
Probing driver.
Uses VLM to probe each part crop for damage classification.
"""
import numpy as np
from core.context import PipelineContext
from services import vlm_service, damage_service
from utils.vision_utils import get_specular_mask, suppress_specular


async def run_probing_driver(ctx: PipelineContext, view_idx: int, img) -> PipelineContext:
    """Run VLM crop probing for all parts in one image."""
    bgr_full = np.array(img)[:, :, ::-1].copy()
    dmgs = ctx.damage_masks[view_idx]
    parts_found = ctx.part_boxes[view_idx]
    for k, (part, box) in enumerate(parts_found):
        x1, y1, x2, y2 = box
        crop = bgr_full[y1:y2, x1:x2].copy()
        mat = ctx.settings.material.get(part, "paint")
        
        # Probe crop
        p = vlm_service.probe_crop(
            ctx.models["vlm"],
            crop,
            part,
            ctx.settings.material,
            ctx.settings.labels_by_mat,
            ctx.settings.perms,
            ctx.settings.crop_side
        )
        
        spec = float(get_specular_mask(
            crop,
            ctx.settings.spec_v,
            ctx.settings.spec_s
        ).mean())
        
        frac, conf, cls, best_id = damage_service.support(
            box, dmgs, mat, ctx.settings.expect
        )
        
        # Determine final status
        refl = len(p) - 1
        order_idx = np.argsort(p)
        top = int(order_idx[-1])
        margin = float(p[top] - p[order_idx[-2]])
        
        if top == 0:
            final = "intact"
        elif top == refl:
            final = "reflection"
        elif margin < ctx.settings.margin or p[top] < ctx.settings.top1:
            final = "unsure"
        else:
            final = "damage"
        
        # Check for reflection with specular suppression
        if final in ("damage", "unsure") and (spec > ctx.settings.spec_frac or 
                                            mat in ("glass", "lamp", "chrome")):
            p2 = vlm_service.probe_crop(
                ctx.models["vlm"],
                suppress_specular(crop, ctx.settings.spec_v, ctx.settings.spec_s),
                part,
                ctx.settings.material,
                ctx.settings.labels_by_mat,
                ctx.settings.perms,
                ctx.settings.crop_side
            )
            if int(np.argmax(p2)) in (0, refl):
                final = "reflection"
        
        # YOLO support logic
        yolo_hit = frac >= 0.25 and conf >= 0.25
        if final == "damage" and not yolo_hit:
            final = "damage_dry" if spec <= ctx.settings.spec_frac else "review"
        
        if final in ("intact", "reflection", "unsure") and yolo_hit and conf >= 0.45:
            final = "damage"
        
        # Record result
        ctx.records.append({
            "view": view_idx,
            "file": ctx.files[view_idx - 1],
            "part": part,
            "box": box,
            "probs": p,
            "spec": spec,
            "yolo": (frac, conf, cls),
            "margin": margin,
            "final": final
        })
        
        print(f"    {part:22s} -> {final:10s} P(intact)={p[0]:.2f} "
            f"margin={margin:.2f} yolo={frac:.2f}/{conf:.2f}")

    return ctx