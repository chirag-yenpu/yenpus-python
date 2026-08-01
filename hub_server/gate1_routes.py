"""Gate 1 validation result endpoints.

Endpoints:
    POST /gate1/results          — device uploads a pass/fail report
    GET  /gate1/results/{job_id} — get aggregate result across devices
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from hub_server.payload_routes import get_storage
from hub_server.storage import HubStorage

router = APIRouter(prefix="/gate1", tags=["gate1-results"])


# ------------------------------------------------------------------ #
# Schemas                                                              #
# ------------------------------------------------------------------ #

class Gate1Metrics(BaseModel):
    cosine_similarity: float
    max_abs_error: Optional[float] = None
    forward_time_ms: Optional[float] = None
    backward_time_ms: Optional[float] = None
    total_time_ms: Optional[float] = None


class Gate1Result(BaseModel):
    job_id: str
    device_id: str
    device_model: Optional[str] = None
    android_version: Optional[str] = None
    passed: bool
    metrics: Gate1Metrics
    gradient_hash_sha256: Optional[str] = None
    signature: Optional[str] = None
    notes: Optional[str] = None


# ------------------------------------------------------------------ #
# Endpoints                                                            #
# ------------------------------------------------------------------ #

@router.post("/results")
def submit_result(
    result: Gate1Result,
    storage: HubStorage = Depends(get_storage),
) -> dict:
    """Ingest a Gate 1 validation result from a device."""
    # Sanity check — payload must exist
    if storage.get_payload(result.job_id) is None:
        raise HTTPException(
            status_code=400,
            detail=f"No payload found for job_id '{result.job_id}'",
        )
    storage.store_result(
        job_id=result.job_id,
        device_id=result.device_id,
        result=result.model_dump(),
    )
    return {"status": "recorded", "job_id": result.job_id, "device_id": result.device_id}


@router.get("/results/{job_id}")
def get_results(
    job_id: str,
    storage: HubStorage = Depends(get_storage),
) -> Dict[str, Any]:
    """Aggregate results across all devices for a given job."""
    return storage.get_aggregate(job_id)


@router.get("/results")
def list_all_results(
    storage: HubStorage = Depends(get_storage),
) -> Dict[str, Any]:
    """List every job that has any submitted results."""
    seen: List[str] = []
    for job_dir in storage.results_dir.iterdir():
        if job_dir.is_dir():
            seen.append(job_dir.name)
    seen.sort()
    return {"jobs": seen, "count": len(seen)}
