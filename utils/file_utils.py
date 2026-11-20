import os
from PIL import Image
from typing import List, Tuple


def load_images_from_dir(base_dir: str, max_images: int = 0) -> Tuple[List[Image.Image], List[str]]:
    """
    Load images from directory.
    Returns: (list of PIL Images, list of filenames)
    """
    files = sorted(f for f in os.listdir(base_dir)
    if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")))
    if max_images > 0:
        files = files[:max_images]

    images = []
    for f in files:
        im = Image.open(os.path.join(base_dir, f)).convert("RGB")
        im.thumbnail((1024, 1024))
        images.append(im)

    return images, files