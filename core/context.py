# core/context.py
from dataclasses import dataclass, field
from PIL import Image
from typing import Any, Dict, List
from config.settings import Settings

@dataclass
class PipelineContext:
    """Carries state through the driver pipeline. Pure, clean, beautiful."""
    settings: Settings
    image_paths: List[str]
    images: List[Image.Image] = field(default_factory=list)
    models: Dict[str, Any] = field(default_factory=dict)
    
    # Intermediate states
    damage_masks: Dict[int, List[tuple]] = field(default_factory=dict) # view_idx -> [(id, conf, cls, mask, box)]
    part_boxes: Dict[int, List[tuple]] = field(default_factory=dict)   # view_idx -> [(part, box)]
    
    # Final outputs
    records: List[dict] = field(default_factory=list)
    verdicts: Dict[str, dict] = field(default_factory=dict)

    # File tracking
    files: List[str] = field(default_factory=list)