import asyncio
from config.settings import Settings
from core.context import PipelineContext
from drivers.pipeline_driver import run_inference_pipeline
from utils.file_utils import load_images_from_dir

settings = Settings(
    base_dir="/home/subhadip/Crashhive/Damage_truck/",
    vehicle="truck",
    max_images=1
)

images, files = load_images_from_dir(settings.base_dir, settings.max_images)

ctx = PipelineContext(
    settings=settings,
    image_paths=[],
    images=images,
    files=files
)