"""
Localization helper.
Uses VLM to find part bounding boxes.
"""
import json
import re
import time

import torch
from PIL import Image

from Helper.pipelineModule.pipelineContext import PipelineContext
from Utils.visionUtils import compute_iou, match_part, shrink_image


def _build_input(processor, model, image: Image.Image, text: str) -> dict:
    """Build model input from image and text."""
    msgs = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": text}
        ]
    }]

    inp = processor.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    inp.pop("token_type_ids", None)

    if "pixel_values" in inp:
        inp["pixel_values"] = inp["pixel_values"].to(model.dtype)

    return inp


@torch.inference_mode()
def localize_parts(model_ctx: dict, image: Image.Image, parts: list,
                   vlm_side: int, pad: float = 0.06, min_side: int = 48) -> list:
    """Ask VLM for part bounding boxes."""
    processor = model_ctx["processor"]
    model = model_ctx["model"]

    q = (f"Locate these parts of the vehicle: {', '.join(parts)}. Output JSON only: "
         f"a list of objects with 'bbox_2d' ([x1, y1, x2, y2] integers normalized 0-1000) "
         f"and 'label' (one of the part names). Include only parts clearly visible; omit others. No prose.")

    inp = _build_input(processor, model, shrink_image(image, vlm_side), q)
    out = model.generate(**inp, max_new_tokens=400, do_sample=False)

    text = processor.batch_decode(
        out[:, inp["input_ids"].shape[1]:],
        skip_special_tokens=True
    )[0]

    items = []
    m = re.search(r"\[.*\]", text, re.S)
    if m:
        try:
            items = json.loads(m.group(0))
        except Exception:
            items = []

    if not items:
        items = [
            {"bbox_2d": [int(v) for v in g[:4]], "label": g[4]}
            for g in re.findall(
                r'"bbox_2d":\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\],\s*"label":\s*"([^"]+)"',
                text
            )
        ]

    W, H = image.size
    boxes = []
    for it in items:
        try:
            x1, y1, x2, y2 = [float(v) for v in it["bbox_2d"]]
            part = match_part(str(it["label"]), parts)
        except Exception:
            continue

        if part is None or not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
            continue

        px, py = (x2 - x1) / 1000 * pad, (y2 - y1) / 1000 * pad
        box = (
            max(0, (x1 / 1000 - px) * W),
            max(0, (y1 / 1000 - py) * H),
            min(W, (x2 / 1000 + px) * W),
            min(H, (y2 / 1000 + py) * H)
        )
        box = tuple(int(v) for v in box)

        if box[2] - box[0] >= min_side and box[3] - box[1] >= min_side:
            boxes.append((part, box))

    kept, per_part = [], {}
    for part, box in boxes:
        if any(p2 == part and compute_iou(box, b2) > 0.5 for p2, b2 in kept):
            continue
        if per_part.get(part, 0) >= 2:
            continue
        per_part[part] = per_part.get(part, 0) + 1
        kept.append((part, box))

    return kept


async def run_localization_driver(ctx: PipelineContext, view_idx: int, img) -> PipelineContext:
    """Run VLM part localization for one image."""
    t0 = time.time()
    parts_found = localize_parts(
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
