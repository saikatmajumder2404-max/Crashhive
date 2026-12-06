"""Verdicts retrieval controller."""
import json
import os

from fastapi import APIRouter, HTTPException

router = APIRouter()


@router.get("/verdicts")
async def get_verdicts(output_dir: str = "outputs"):
    """Fetch verdicts from output directory."""
    path = os.path.join(output_dir, "verdicts.json")
    if not os.path.exists(path):
        raise HTTPException(
            status_code=404,
            detail="Verdicts file not found yet. Analysis may still be in progress.",
        )
    with open(path, "r") as fh:
        return json.load(fh)
