"""
Configuration management using Pydantic Settings.
"""
import os
import torch
import pydantic
from pydantic_settings import BaseSettings
from pydantic import Field, ConfigDict
from typing import List, Dict, Set

class Settings(BaseSettings):
    # Silence Pydantic V2 warning about 'model_' prefix
    model_config = ConfigDict(protected_namespaces=(), env_file=".env", case_sensitive=False)
    
    # Paths
    base_dir: str = Field(default="/home/subhadip/CrashHive/Damage_truck/")
    output_dir: str = "outputs"
    
    # Vehicle type
    vehicle: str = "truck"
    
    # Model settings
    model_id: str = "Qwen/Qwen3-VL-4B-Instruct"
    dtype: str = "bfloat16"
    
    # Image processing
    max_images: int = 0  # 0 = all images
    vlm_side: int = 512  # Max side of full image fed to VLM
    crop_side: int = 256 # Max side of each part crop fed to VLM
    
    # VLM probing
    perms: int = 1       # Option-order permutations per crop
    
    # YOLO/SAM settings
    yolo_conf: float = 0.12
    yolo_imgsz: int = 640
    
    # CPU settings
    cpu_threads: int = Field(default_factory=lambda: os.cpu_count() or 4)
    
    # Part definitions by vehicle type
    parts_by_vehicle: Dict[str, List[str]] = Field(default_factory=lambda: {
        "sedan": ["hood", "windshield", "rear windshield", "front door glass", "rear door glass",
                  "front bumper", "rear bumper", "front door", "rear door", "front fender",
                  "quarter panel", "trunk lid", "headlight", "taillight", "grille", "side mirror", "wheel"],
        "hatchback": ["hood", "windshield", "rear windshield", "front door glass", "rear door glass",
                      "rear quarter glass", "front bumper", "rear bumper", "front door", "rear door",
                      "front fender", "rear quarter panel", "rear hatch", "headlight", "taillight",
                      "grille", "side mirror", "wheel", "roof"],
        "truck": ["windshield", "front bumper", "cab door", "cab rear wall", "headlight", "grille",
                  "front fender", "side mirror", "cargo bed side panel", "cargo bed front headboard", "wheel"],
    })
    
    # Material mappings
    material: Dict[str, str] = Field(default_factory=lambda: {
        "windshield": "glass", "rear windshield": "glass", "front door glass": "glass",
        "rear door glass": "glass", "rear quarter glass": "glass", "side mirror": "glass",
        "headlight": "lamp", "taillight": "lamp", "grille": "chrome"
    })
    
    # Labels by material
    labels_by_mat: Dict[str, List[str]] = Field(default_factory=lambda: {
        "paint": ["intact", "scratched", "dented", "crumpled or deformed", "reflection, glare or dirt only"],
        "glass": ["intact", "cracked or shattered", "broken or missing", "reflection, glare or dirt only"],
        "lamp": ["intact", "cracked or shattered", "broken or missing", "reflection, glare or dirt only"],
        "chrome": ["intact", "scratched", "dented", "reflection, glare or dirt only"]
    })
    
    # Expected damage types by material
    expect: Dict[str, Set[str]] = Field(default_factory=lambda: {
        "paint": {"dent", "scratch", "crack"},
        "chrome": {"dent", "scratch", "crack"},
        "glass": {"crack", "glass shatter"},
        "lamp": {"lamp broken", "crack", "glass shatter"}
    })
    
    # Thresholds
    pad: float = 0.06
    min_side: int = 48
    spec_v: int = 210
    spec_s: int = 70
    spec_frac: float = 0.12
    margin: float = 0.15
    top1: float = 0.55
    
    @property
    def torch_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.dtype == "bfloat16" else torch.float32
    
    @property
    def parts(self) -> List[str]:
        return self.parts_by_vehicle[self.vehicle]