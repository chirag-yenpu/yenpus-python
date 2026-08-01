"""Filesystem-backed storage for Gate 1 payloads and results.

Layout on disk::

    <base_dir>/
        payloads/
            <job_id>/
                lora_fragment.onnx
                a_weight.bin
                b_weight.bin
                activation_input.bin
                upstream_grad.bin
                reference_gradient.bin
                manifest.json
        results/
            <job_id>/
                <device_id>.json

Storage is intentionally simple: files on disk, no database. Fine for
POC scale (a few hundred payloads). Phase 4+ would move to S3 + Postgres.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


PAYLOAD_FILES = (
    "lora_fragment.onnx",
    "a_weight.bin",
    "b_weight.bin",
    "activation_input.bin",
    "upstream_grad.bin",
    "reference_gradient.bin",
    "manifest.json",
)


@dataclass
class StoredPayload:
    """Metadata about a stored payload."""
    job_id: str
    root: Path
    manifest: Dict[str, Any]
    created_at: float

    def file_path(self, filename: str) -> Path:
        return self.root / filename

    def all_present(self) -> bool:
        return all((self.root / f).exists() for f in PAYLOAD_FILES)


class HubStorage:
    """Simple filesystem store for Gate 1 payloads and results.

    Args:
        base_dir: Root directory where payloads/ and results/ live.
                  Defaults to ``./hub_data/`` next to the running Hub.
    """

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        if base_dir is None:
            base_dir = Path("./hub_data").resolve()
        self.base_dir = Path(base_dir)
        self.payloads_dir = self.base_dir / "payloads"
        self.results_dir = self.base_dir / "results"
        self.payloads_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Payload upload                                                       #
    # ------------------------------------------------------------------ #

    def store_payload_file(self, job_id: str, filename: str, content: bytes) -> Path:
        """Write one file into the payload directory for a job."""
        if filename not in PAYLOAD_FILES:
            raise ValueError(
                f"Filename '{filename}' not in allowed Gate 1 payload files: "
                f"{PAYLOAD_FILES}"
            )
        job_dir = self.payloads_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        out = job_dir / filename
        out.write_bytes(content)
        return out

    def clear_payload(self, job_id: str) -> None:
        """Delete a payload (e.g. before overwriting)."""
        job_dir = self.payloads_dir / job_id
        if job_dir.exists():
            shutil.rmtree(job_dir)

    # ------------------------------------------------------------------ #
    # Payload retrieval                                                    #
    # ------------------------------------------------------------------ #

    def get_payload(self, job_id: str) -> Optional[StoredPayload]:
        """Return a StoredPayload if all 7 files exist, else None."""
        job_dir = self.payloads_dir / job_id
        manifest_path = job_dir / "manifest.json"
        if not manifest_path.exists():
            return None
        manifest = json.loads(manifest_path.read_text())
        return StoredPayload(
            job_id=job_id,
            root=job_dir,
            manifest=manifest,
            created_at=manifest_path.stat().st_ctime,
        )

    def list_payloads(self) -> List[Dict[str, Any]]:
        """List all payloads with basic metadata."""
        items = []
        for job_dir in sorted(self.payloads_dir.iterdir()):
            if not job_dir.is_dir():
                continue
            payload = self.get_payload(job_dir.name)
            if payload is None:
                continue
            items.append({
                "job_id": payload.job_id,
                "created_at": payload.created_at,
                "set_id": payload.manifest.get("set_id"),
                "spec_version": payload.manifest.get("spec_version"),
                "complete": payload.all_present(),
            })
        return items

    def payload_file_path(self, job_id: str, filename: str) -> Optional[Path]:
        """Absolute path to a single payload file, or None if missing."""
        if filename not in PAYLOAD_FILES:
            return None
        p = self.payloads_dir / job_id / filename
        return p if p.exists() else None

    # ------------------------------------------------------------------ #
    # Gate 1 results                                                       #
    # ------------------------------------------------------------------ #

    def store_result(self, job_id: str, device_id: str, result: Dict[str, Any]) -> Path:
        """Record a device's validation result."""
        job_dir = self.results_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        safe_device = device_id.replace("/", "_").replace(" ", "_")
        result_with_ts = dict(result)
        result_with_ts.setdefault("received_at_unix", time.time())
        out = job_dir / f"{safe_device}.json"
        out.write_text(json.dumps(result_with_ts, indent=2))
        return out

    def get_results(self, job_id: str) -> List[Dict[str, Any]]:
        """Get all device results for a job, sorted by device_id."""
        job_dir = self.results_dir / job_id
        if not job_dir.exists():
            return []
        results = []
        for f in sorted(job_dir.glob("*.json")):
            try:
                results.append(json.loads(f.read_text()))
            except Exception:
                continue
        return results

    def get_aggregate(self, job_id: str) -> Dict[str, Any]:
        """Get a summary across all devices for a job."""
        results = self.get_results(job_id)
        if not results:
            return {
                "job_id": job_id,
                "submissions": 0,
                "all_passed": False,
                "by_device": [],
            }
        passed = [r for r in results if r.get("passed") is True]
        cosines = [
            r.get("metrics", {}).get("cosine_similarity", 0.0) for r in results
        ]
        return {
            "job_id": job_id,
            "submissions": len(results),
            "all_passed": len(passed) == len(results),
            "min_cosine": min(cosines) if cosines else None,
            "max_cosine": max(cosines) if cosines else None,
            "by_device": results,
        }
