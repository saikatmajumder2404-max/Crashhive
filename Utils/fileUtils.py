"""Image loading utilities for directory and multipart upload inputs."""
import io
import os
from typing import Iterable, List, Tuple
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
MAX_IMAGE_SIDE = (1024, 1024)


def _prepare_image(source) -> Image.Image:
    """Open an image source, convert to RGB, and bound its max dimensions."""
    im = Image.open(source).convert("RGB")
    im.thumbnail(MAX_IMAGE_SIDE)
    return im


def load_images_from_dir(base_dir: str, max_images: int = 0) -> Tuple[List[Image.Image], List[str]]:
    """
    Load images from directory.
    Returns: (list of PIL Images, list of filenames)
    """
    files = sorted(
        f for f in os.listdir(base_dir)
        if f.lower().endswith(ALLOWED_EXTENSIONS)
    )
    if max_images > 0:
        files = files[:max_images]

    images = [_prepare_image(os.path.join(base_dir, f)) for f in files]
    return images, files


def load_images_from_bytes(items: Iterable[Tuple[str, bytes]]) -> Tuple[List[Image.Image], List[str]]:
    """Decode uploaded `(filename, raw_bytes)` pairs into RGB PIL images."""
    images: List[Image.Image] = []
    filenames: List[str] = []
    for idx, (name, data) in enumerate(items, 1):
        if not data:
            raise ValueError(f"Uploaded file '{name or idx}' is empty.")
        try:
            im = _prepare_image(io.BytesIO(data))
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Uploaded file '{name or idx}' is not a valid image.") from exc
        images.append(im)
        filenames.append(os.path.basename(name) if name else f"image_{idx}.png")

    if not images:
        raise ValueError("At least one image file is required.")
    return images, filenames
