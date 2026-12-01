"""
Damage detection service wrappers.
Handles YOLO and SAM model loading and inference.
"""
import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from transformers import SamModel, SamProcessor

# Fix for older YOLO model compatibility
import sys
from ultralytics.nn.modules import head, block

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
def yolo_damage(model: YOLO, bgr: np.ndarray, conf: float = 0.12, imgsz: int = 640) -> list:
    """
    Run YOLO damage detection.
    Returns: [(conf, class_name, bool_mask(H,W), [x1,y1,x2,y2])]
    """
    H, W = bgr.shape[:2]
    r = model.predict(bgr, conf=conf, imgsz=imgsz, verbose=False, device="cpu")[0]
    cand = []
    if r.boxes is not None:
        for i, b in enumerate(r.boxes):
            box = [float(v) for v in b.xyxy[0].tolist()]
            m = np.zeros((H, W), np.uint8)
            
            if r.masks is not None and i < len(r.masks.xy) and len(r.masks.xy[i]) >= 3:
                cv2.fillPoly(m, [r.masks.xy[i].astype(np.int32)], 1)
            else:
                x1, y1, x2, y2 = map(int, box)
                m[y1:y2, x1:x2] = 1
            
            cand.append((
                float(b.conf),
                str(model.names[int(b.cls)]).lower(),
                m.astype(bool),
                box
            ))

    # Sort by confidence and NMS by mask IoU
    cand.sort(key=lambda t: -t[0])
    keep = []
    for c, n, m, b in cand:
        if all((m & km).sum() / max((m | km).sum(), 1) < 0.5 for _, _, km, _ in keep):
            keep.append((c, n, m, b))

    return keep
@torch.inference_mode()
def get_sam_masks(sam_ctx: dict, pil_img, boxes: list) -> list:
    """
    Refine YOLO boxes with SAM.
    Returns: list of boolean masks, one per box
    """
    if not boxes:
        return []
    processor = sam_ctx["processor"]
    model = sam_ctx["model"]

    inputs = processor(
        pil_img,
        input_boxes=[[list(map(float, b)) for b in boxes]],
        return_tensors="pt"
    )

    outputs = model(**inputs, multimask_output=False)
    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu()
    )[0]

    masks = masks.numpy()  # (n_boxes, 1, H, W)
    return [masks[i, 0].astype(bool) for i in range(len(boxes))]
def support(box: tuple, dmgs: list, mat: str, expect: dict) -> tuple:
    """
    Best YOLO damage evidence inside a part box.
    Returns: (frac_of_box_covered, conf, class, damage_id)
    """
    x1, y1, x2, y2 = box
    area = max((x2 - x1) * (y2 - y1), 1)
    best = (0.0, 0.0, None, None)
    for dmg_id, c, n, m, b in dmgs:
        if n not in expect[mat]:
            continue
        frac = float(m[y1:y2, x1:x2].sum()) / area
        if frac > best[0]:
            best = (frac, c, n, dmg_id)

    return best