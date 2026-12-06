"""Job status controller."""
from fastapi import APIRouter, HTTPException

from Utils.jobStore import _JOBS, _JOBS_LOCK

router = APIRouter()


@router.get("/jobs/{job_id}")
async def get_job(job_id: str):
    """Return status and verdicts for a queued or completed inference job."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job
