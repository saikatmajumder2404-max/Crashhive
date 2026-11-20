"""
VLM (Vision-Language Model) service wrappers.
Handles Qwen3-VL model loading and inference.
"""
import json
import re
import gc
import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, AutoModelForImageTextToText
from utils.vision_utils import shrink_image, match_part


def load_qwen_vlm(settings):
    print(f"Loading {settings.model_id} ...")
    
    processor = AutoProcessor.from_pretrained(settings.model_id)
    tokenizer = AutoTokenizer.from_pretrained(settings.model_id) 
    
    target_dtype = torch.bfloat16 if settings.dtype == "bfloat16" else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(
        settings.model_id, 
        torch_dtype=target_dtype,
        low_cpu_mem_usage=True
    ).eval()
    gc.collect()

    LETTERS = "ABCDE"
    letter_ids = [tokenizer.encode(l, add_special_tokens=False)[-1] for l in LETTERS]
    
    return {"processor": processor, "tokenizer": tokenizer, "model": model, "letter_ids": letter_ids}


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
    
    from utils.vision_utils import compute_iou
    kept, per_part = [], {}
    for part, box in boxes:
        if any(p2 == part and compute_iou(box, b2) > 0.5 for p2, b2 in kept):
            continue
        if per_part.get(part, 0) >= 2:
            continue
        per_part[part] = per_part.get(part, 0) + 1
        kept.append((part, box))
    
    return kept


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