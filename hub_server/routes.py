"""FastAPI route definitions for the local YenPUs Hub server."""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from hub_server.aggregator import GradientAggregator

router = APIRouter()


# ------------------------------------------------------------------ #
# Pydantic schemas                                                      #
# ------------------------------------------------------------------ #

class GradientSubmission(BaseModel):
    """Client gradient upload body.

    The ``gradients`` dict is opaque to the Hub — its schema is determined
    by the ``format`` field (``raw_b64`` for plain float32 base64,
    ``topk_int8`` for compressed payloads). The Hub stores and returns
    them unchanged.
    """
    round_num: int
    client_id: str
    format: str = "raw_b64"   # "raw_b64" | "topk_int8"
    gradients: Dict[str, Dict[str, Any]]


class SubmitResponse(BaseModel):
    status: str
    job_id: str
    round_num: int
    tensors_received: int


class AggregationResult(BaseModel):
    """Hub response containing (aggregated) gradients."""
    round_num: int
    job_id: str
    format: str = "raw_b64"
    gradients: Dict[str, Dict[str, Any]]
    num_clients: int = 1
    status: str = "ok"


class HealthResponse(BaseModel):
    status: str
    version: str


# ------------------------------------------------------------------ #
# Dependency — injected by main.py                                      #
# ------------------------------------------------------------------ #

def get_aggregator() -> GradientAggregator:  # pragma: no cover
    """Placeholder; overridden by ``app.dependency_overrides`` in main.py."""
    raise RuntimeError("Aggregator dependency not configured.")


# ------------------------------------------------------------------ #
# Endpoints                                                             #
# ------------------------------------------------------------------ #

@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="ok", version="0.1.0")


@router.post("/rounds/{job_id}/submit", response_model=SubmitResponse)
async def submit_gradients(
    job_id: str,
    body: GradientSubmission,
    aggregator: GradientAggregator = Depends(get_aggregator),
) -> SubmitResponse:
    """Accept a gradient submission from one training client.

    Stores the gradient payload. For Phase 2 (single client), this
    immediately makes the result available for retrieval.
    """
    aggregator.submit(
        job_id=job_id,
        round_num=body.round_num,
        client_id=body.client_id,
        gradients={
            "format": body.format,
            "tensors": body.gradients,
        },
    )

    return SubmitResponse(
        status="ok",
        job_id=job_id,
        round_num=body.round_num,
        tensors_received=len(body.gradients),
    )


@router.get("/rounds/{job_id}/result", response_model=AggregationResult)
async def get_result(
    job_id: str,
    round_num: int = Query(..., description="Round number to retrieve"),
    aggregator: GradientAggregator = Depends(get_aggregator),
) -> AggregationResult:
    """Return the aggregated gradients for a completed round.

    Phase 2: identity aggregation — returns the submitted gradients as-is.
    Phase 4: will return element-wise average across all client submissions.

    Raises:
        404: If no submission exists for ``(job_id, round_num)``.
    """
    stored = aggregator.get_result(job_id=job_id, round_num=round_num)

    if stored is None:
        raise HTTPException(
            status_code=404,
            detail=f"No gradient submission found for job={job_id} round={round_num}.",
        )

    # stored is now {"format": "...", "tensors": {...}}
    if isinstance(stored, dict) and "format" in stored and "tensors" in stored:
        fmt = stored["format"]
        tensors = stored["tensors"]
    else:
        # Backward-compat: raw tensor dict
        fmt = "raw_b64"
        tensors = stored

    return AggregationResult(
        round_num=round_num,
        job_id=job_id,
        format=fmt,
        gradients=tensors,
        num_clients=aggregator.client_count(job_id, round_num),
        status="ok",
    )
