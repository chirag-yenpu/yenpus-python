"""Gradient aggregator — stores and returns gradients for each training round."""

import logging
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# Key: (job_id, round_num) → serialised gradient payload
_StoreKey = Tuple[str, int]


class GradientAggregator:
    """Single-client identity aggregator for Phase 2.

    Stores each submitted gradient payload and returns it as-is.
    No averaging is performed — with a single client the submitted
    gradient IS the aggregated gradient.

    Upgrade path (Phase 4): replace ``submit()`` with a count-based
    barrier and element-wise averaging across multiple client submissions.

    Attributes:
        _store: Maps ``(job_id, round_num)`` to the serialised gradient payload.
        _client_counts: Tracks how many clients have submitted per round.
    """

    def __init__(self) -> None:
        self._store: Dict[_StoreKey, Dict[str, Any]] = {}
        self._client_counts: Dict[_StoreKey, int] = {}

    def submit(
        self,
        job_id: str,
        round_num: int,
        client_id: str,
        gradients: Dict[str, Any],
    ) -> None:
        """Store a client gradient submission.

        Phase 2: overwrites any existing entry (single-client assumption).
        Phase 4: accumulate submissions and average when all clients have submitted.

        Args:
            job_id: Job identifier.
            round_num: Round number.
            client_id: Submitting client identifier.
            gradients: Serialised gradient dict (base64 format from GradientExtractor.serialize()).
        """
        key: _StoreKey = (job_id, round_num)
        self._store[key] = gradients
        self._client_counts[key] = self._client_counts.get(key, 0) + 1

        logger.info(
            "Hub received gradients: job=%s round=%d client=%s tensors=%d",
            job_id, round_num, client_id, len(gradients),
        )

    def get_result(
        self,
        job_id: str,
        round_num: int,
    ) -> Optional[Dict[str, Any]]:
        """Retrieve the aggregated (identity) gradient for a round.

        Args:
            job_id: Job identifier.
            round_num: Round number.

        Returns:
            Serialised gradient payload, or ``None`` if no submission exists yet.
        """
        return self._store.get((job_id, round_num))

    def client_count(self, job_id: str, round_num: int) -> int:
        """Return number of clients that have submitted for this round."""
        return self._client_counts.get((job_id, round_num), 0)

    def clear_round(self, job_id: str, round_num: int) -> None:
        """Remove stored gradient for a completed round (memory cleanup)."""
        key: _StoreKey = (job_id, round_num)
        self._store.pop(key, None)
        self._client_counts.pop(key, None)
