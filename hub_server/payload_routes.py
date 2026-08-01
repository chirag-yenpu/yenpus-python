"""Gate 1 payload upload/download endpoints.

Endpoints:
    POST   /payloads/{job_id}                 — upload full 6-file bundle
    POST   /payloads/{job_id}/files/{name}    — upload a single file
    GET    /payloads/{job_id}/manifest.json   — download manifest
    GET    /payloads/{job_id}/{filename}      — download any single file
    GET    /payloads                          — list all stored payloads
    DELETE /payloads/{job_id}                 — remove a payload
"""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from hub_server.storage import PAYLOAD_FILES, HubStorage

router = APIRouter(prefix="/payloads", tags=["gate1-payloads"])

# ------------------------------------------------------------------ #
# Singleton storage — same pattern as aggregator                       #
# ------------------------------------------------------------------ #

_storage: HubStorage | None = None


def get_storage() -> HubStorage:
    global _storage
    if _storage is None:
        _storage = HubStorage()
    return _storage


def set_storage(storage: HubStorage) -> None:
    """Test hook — override the singleton."""
    global _storage
    _storage = storage


# ------------------------------------------------------------------ #
# Upload — bundled (all 7 files in one call)                           #
# ------------------------------------------------------------------ #

@router.post("/{job_id}")
async def upload_bundle(
    job_id: str,
    lora_fragment: UploadFile = File(...),
    a_weight: UploadFile = File(...),
    b_weight: UploadFile = File(...),
    activation_input: UploadFile = File(...),
    upstream_grad: UploadFile = File(...),
    reference_gradient: UploadFile = File(...),
    manifest: UploadFile = File(...),
    storage: HubStorage = Depends(get_storage),
) -> JSONResponse:
    """Upload all 7 Gate 1 files in one multipart request."""
    # Clear anything already stored for this job_id
    storage.clear_payload(job_id)

    files = {
        "lora_fragment.onnx": lora_fragment,
        "a_weight.bin": a_weight,
        "b_weight.bin": b_weight,
        "activation_input.bin": activation_input,
        "upstream_grad.bin": upstream_grad,
        "reference_gradient.bin": reference_gradient,
        "manifest.json": manifest,
    }
    stored_paths = {}
    for filename, upload in files.items():
        content = await upload.read()
        path = storage.store_payload_file(job_id, filename, content)
        stored_paths[filename] = str(path)

    payload = storage.get_payload(job_id)
    if payload is None or not payload.all_present():
        raise HTTPException(status_code=500, detail="Payload storage failed")

    return JSONResponse(
        {
            "status": "stored",
            "job_id": job_id,
            "set_id": payload.manifest.get("set_id"),
            "spec_version": payload.manifest.get("spec_version"),
            "artifacts": {
                name: f"/payloads/{job_id}/{name}" for name in PAYLOAD_FILES
            },
        }
    )


# ------------------------------------------------------------------ #
# Upload — single file at a time (fallback)                            #
# ------------------------------------------------------------------ #

@router.post("/{job_id}/files/{filename}")
async def upload_single(
    job_id: str,
    filename: str,
    file: UploadFile = File(...),
    storage: HubStorage = Depends(get_storage),
) -> dict:
    """Upload one file — useful for retries or partial uploads."""
    if filename not in PAYLOAD_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"filename must be one of {list(PAYLOAD_FILES)}",
        )
    content = await file.read()
    storage.store_payload_file(job_id, filename, content)
    return {"status": "stored", "job_id": job_id, "filename": filename}


# ------------------------------------------------------------------ #
# Download                                                             #
# ------------------------------------------------------------------ #

@router.get("/{job_id}/{filename}")
def download_file(
    job_id: str,
    filename: str,
    storage: HubStorage = Depends(get_storage),
) -> FileResponse:
    """Download any of the 7 payload files."""
    if filename not in PAYLOAD_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"filename must be one of {list(PAYLOAD_FILES)}",
        )
    path = storage.payload_file_path(job_id, filename)
    if path is None:
        raise HTTPException(
            status_code=404,
            detail=f"File '{filename}' not found for job '{job_id}'",
        )
    # media_type varies — JSON for manifest, binary for the rest
    media_type = (
        "application/json" if filename.endswith(".json") else "application/octet-stream"
    )
    return FileResponse(path, media_type=media_type, filename=filename)


# ------------------------------------------------------------------ #
# List / delete                                                        #
# ------------------------------------------------------------------ #

@router.get("")
def list_payloads(storage: HubStorage = Depends(get_storage)) -> List[dict]:
    """List all stored payloads with basic metadata."""
    return storage.list_payloads()


@router.delete("/{job_id}")
def delete_payload(
    job_id: str,
    storage: HubStorage = Depends(get_storage),
) -> dict:
    """Remove a payload directory."""
    storage.clear_payload(job_id)
    return {"status": "deleted", "job_id": job_id}
