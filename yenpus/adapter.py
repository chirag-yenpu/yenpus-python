"""Adapter — the result of a completed YenPUs training job."""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch


@dataclass
class Adapter:
    """A trained LoRA adapter produced by a Job.

    Returned by ``job.train()``. Holds metadata about the training run
    and optionally the in-memory weight tensors.

    Example::

        adapter = await job.train(rounds=10)
        adapter.save("./my_adapter")
        print(adapter.summary())
    """

    job_id: str
    model_id: str          # HuggingFace model ID (e.g. "mistralai/Mistral-7B-Instruct-v0.2")
    model_name: str        # Short name (e.g. "mistral-7b-instruct")
    rounds_completed: int
    epsilon_used: float
    rank: int
    alpha: float
    created_at: datetime
    weights: Optional[Dict[str, torch.Tensor]] = field(default=None, repr=False)
    weights_path: Optional[Path] = None

    # ------------------------------------------------------------------ #
    # Serialisation                                                         #
    # ------------------------------------------------------------------ #

    def save(self, output_dir: Union[str, Path]) -> Path:
        """Save adapter weights + metadata to *output_dir*.

        Creates two files:
        - ``adapter_<job_id>.pt``  — weights dict (torch.save)
        - ``adapter_<job_id>.json``  — metadata

        Args:
            output_dir: Directory to write files into (created if absent).

        Returns:
            Path to the saved ``.pt`` file.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        weights_file = output_dir / f"adapter_{self.job_id}.pt"
        meta_file = output_dir / f"adapter_{self.job_id}.json"

        # Save weights (empty dict if not yet populated)
        torch.save(self.weights or {}, weights_file)

        # Save metadata as JSON
        meta = {
            "job_id": self.job_id,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "rounds_completed": self.rounds_completed,
            "epsilon_used": self.epsilon_used,
            "rank": self.rank,
            "alpha": self.alpha,
            "created_at": self.created_at.isoformat(),
        }
        meta_file.write_text(json.dumps(meta, indent=2))

        self.weights_path = weights_file
        return weights_file

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Adapter":
        """Load an adapter from a saved ``.pt`` file.

        Expects a matching ``<stem>.json`` metadata file alongside the
        ``.pt`` file.

        Args:
            path: Path to the ``.pt`` weights file.

        Returns:
            Loaded Adapter instance.

        Raises:
            FileNotFoundError: If weights or metadata file is missing.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Weights file not found: {path}")

        meta_path = path.with_suffix(".json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {meta_path}")

        weights = torch.load(path, weights_only=True)
        meta: Dict[str, Any] = json.loads(meta_path.read_text())

        return cls(
            job_id=meta["job_id"],
            model_id=meta["model_id"],
            model_name=meta["model_name"],
            rounds_completed=meta["rounds_completed"],
            epsilon_used=meta["epsilon_used"],
            rank=meta["rank"],
            alpha=meta["alpha"],
            created_at=datetime.fromisoformat(meta["created_at"]),
            weights=weights,
            weights_path=path,
        )

    # ------------------------------------------------------------------ #
    # Utilities                                                             #
    # ------------------------------------------------------------------ #

    def summary(self) -> str:
        """Return a human-readable summary of the adapter."""
        lines = [
            "─" * 48,
            "  YenPUs Adapter Summary",
            "─" * 48,
            f"  job_id          : {self.job_id}",
            f"  model           : {self.model_name}  ({self.model_id})",
            f"  rounds          : {self.rounds_completed}",
            f"  ε used          : {self.epsilon_used:.4f}",
            f"  LoRA rank/alpha : {self.rank} / {self.alpha}",
            f"  created_at      : {self.created_at.strftime('%Y-%m-%d %H:%M:%S')}",
            f"  weights_path    : {self.weights_path or '(in-memory only)'}",
            "─" * 48,
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"Adapter(job_id={self.job_id!r}, model={self.model_name!r}, "
            f"rounds={self.rounds_completed}, ε={self.epsilon_used:.4f})"
        )
