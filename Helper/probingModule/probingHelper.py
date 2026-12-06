"""
Probing helper.
Uses VLM to probe each part crop for damage classification.
"""
import numpy as np
import torch
from PIL import Image

from Helper.detectionModule.yoloSamHelper import support
from Helper.localizationModule.localizationHelper import _build_input
from Helper.pipelineModule.pipelineContext import PipelineContext
from Utils.visionUtils import get_specular_mask, shrink_image, suppress_specular


@torch.inference_mode()
def probe_crop(model_ctx: dict, bgr_crop, part: str, material: dict,
               labels_by_mat: dict, perms: int, crop_side: int) -> list:
    """Multiple-choice probe: average letter probabilities over option-order permutations."""
    processor = model_ctx["processor"]
    model = model_ctx["model"]
    letter_ids = model_ctx["letter_ids"]

    mat = material.get(part, "paint")
    labs = labels_by_mat.get(mat, labels_by_mat["paint"])
    n = len(labs)
    avg = [0.0] * n

    if bgr_crop is None or getattr(bgr_crop, "size", 0) == 0 or bgr_crop.shape[0] < 4 or bgr_crop.shape[1] < 4:
        avg[0] = 1.0
        return avg

    pil = shrink_image(Image.fromarray(bgr_crop[:, :, ::-1]), crop_side)
    LETTERS = "ABCDE"

    for k in range(perms):
        order = [(i + k) % n for i in range(n)]
        opts = "  ".join(f"{LETTERS[i]}) {labs[j]}" for i, j in enumerate(order))

        q = (f"This image is a close-up crop of the {part} of a vehicle. "
             f"Which option best describes the surface you can see? {opts}. Answer with one letter.")

        logits = model(**_build_input(processor, model, pil, q)).logits[0, -1]
        probs = torch.softmax(logits[letter_ids[:n]].float(), dim=0).cpu().numpy()

        for i, j in enumerate(order):
            avg[j] += probs[i] / perms

    return avg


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
        p = probe_crop(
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

        frac, conf, cls, best_id = support(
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
            p2 = probe_crop(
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
