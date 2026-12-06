"""
Pydantic request/response schemas for CrashHive API.
"""
from pydantic import BaseModel


class InferenceRequest(BaseModel):
    base_dir: str
    vehicle: str = "truck"
    max_images: int = 0
    output_dir: str = "outputs"


class InferenceResponse(BaseModel):
    status: str
    message: str
    output_dir: str
    job_id: str
