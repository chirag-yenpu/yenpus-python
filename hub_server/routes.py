"""FastAPI route definitions for the local YenPUs Hub server."""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from hub_server.aggregator import GradientAggregator

router = APIRouter()


# ------------------------------------------------------------------ #
# Pydantic schemas                                                      #
# ------------------------------------------------------------------ #

class TensorPayload(BaseModel):
    """Serialised single gradient tensor."""
    data: str           # base64-encoded float32 bytes
    shape: List[int]
    dtype: str = "float32"


class GradientSubmission(BaseModel):
    """Client gradient upload body."""
    round_num: int
    client_id: str
    gradients: Dict[str, TensorPayload]
    # keys = full PEFT param names, e.g.:
    # "base_model.model.transformer.h.0.attn.c_attn.lora_A.default.weight"


class SubmitResponse(BaseModel):
    status: str
    job_id: str
    round_num: int
    tensors_received: int


class AggregationResult(BaseModel):
    """Hub response containing (aggregated) gradients."""
    round_num: int
    job_id: str
    gradients: Dict[str, TensorPayload]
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
    # Convert Pydantic models to plain dicts for storage
    raw_gradients: Dict[str, Any] = {
        name: tensor.model_dump()
        for name, tensor in body.gradients.items()
    }

    aggregator.submit(
        job_id=job_id,
        round_num=body.round_num,
        client_id=body.client_id,
        gradients=raw_gradients,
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
    payload = aggregator.get_result(job_id=job_id, round_num=round_num)

    if payload is None:
        raise HTTPException(
            status_code=404,
            detail=f"No gradient submission found for job={job_id} round={round_num}.",
        )

    # Reconstruct as Pydantic models for response validation
    gradients = {
        name: TensorPayload(**tensor_meta)
        for name, tensor_meta in payload.items()
    }

    return AggregationResult(
        round_num=round_num,
        job_id=job_id,
        gradients=gradients,
        num_clients=aggregator.client_count(job_id, round_num),
        status="ok",
    )
