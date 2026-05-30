"""Orchestrate one federated training round between LocalTrainer and the Hub."""

import asyncio
import functools
import logging
import uuid
from dataclasses import dataclass
from typing import Dict, Optional

import httpx
import torch

from yenpus.exceptions import HubConnectionError
from yenpus.trainer.gradient_extractor import GradientExtractor
from yenpus.trainer.local_trainer import LocalTrainer

logger = logging.getLogger(__name__)


@dataclass
class RoundResult:
    """Outcome of one federated training round."""
    round_num: int
    loss: float
    steps: int
    gradients_sent: int       # number of LoRA gradient tensors uploaded
    gradients_received: int   # number of gradient tensors returned by Hub


class RoundManager:
    """Orchestrates federated training rounds between :class:`LocalTrainer` and the Hub.

    Handles:
    - Wrapping sync trainer calls in ``asyncio.run_in_executor``
    - Gradient serialisation / deserialisation
    - HTTP upload to Hub and receipt of aggregated gradients
    - Applying returned gradients back to the model before ``optimizer.step()``

    Args:
        trainer: An initialised (``load_model()`` called) :class:`LocalTrainer`.
        extractor: :class:`GradientExtractor` instance.
        hub_url: Base URL of the local Hub server (e.g. ``"http://localhost:8000"``).
        job_id: Job identifier for Hub correlation.
        client_id: Unique client identifier (auto-generated UUID if ``None``).
    """

    def __init__(
        self,
        trainer: LocalTrainer,
        extractor: GradientExtractor,
        hub_url: str,
        job_id: str,
        client_id: Optional[str] = None,
    ) -> None:
        self.trainer = trainer
        self.extractor = extractor
        self.hub_url = hub_url.rstrip("/")
        self.job_id = job_id
        self.client_id = client_id or uuid.uuid4().hex[:12]

    # ------------------------------------------------------------------ #
    # Public API                                                            #
    # ------------------------------------------------------------------ #

    async def run_round(
        self,
        round_num: int,
        epochs_per_round: int = 1,
    ) -> RoundResult:
        """Execute one complete federated round.

        Sequence:
          1. ``trainer.train_one_epoch()`` — local gradient computation (in executor)
          2. ``extractor.extract()`` — capture LoRA gradients
          3. POST ``/rounds/{job_id}/submit`` — upload serialised gradients
          4. GET  ``/rounds/{job_id}/result?round_num=N`` — receive aggregated grads
          5. ``extractor.apply_gradients()`` — install Hub gradients onto model
          6. ``optimizer.step()`` — apply the Hub-aggregated update (in executor)
          7. ``optimizer.zero_grad()`` — reset for next round (in executor)

        Args:
            round_num: Current round number (1-indexed).
            epochs_per_round: Number of local training epochs per round.

        Returns:
            :class:`RoundResult` with loss, step count, and gradient counts.

        Raises:
            :class:`~yenpus.exceptions.HubConnectionError`: If Hub is unreachable.
        """
        loop = asyncio.get_running_loop()

        # Step 1 — local training (sync, run in thread pool)
        train_fn = functools.partial(self.trainer.train_one_epoch, epoch=round_num)
        training_result = await loop.run_in_executor(None, train_fn)

        # Step 2 — extract gradients
        grads: Dict[str, torch.Tensor] = self.extractor.extract(self.trainer.model)
        serialized = self.extractor.serialize(grads)

        # Step 3 — upload to Hub
        await self._upload_gradients(round_num=round_num, serialized=serialized)

        # Step 4 — fetch aggregated gradients
        aggregated_serialized = await self._fetch_aggregated(round_num=round_num)
        recovered = self.extractor.deserialize(aggregated_serialized)

        # Step 5 — apply Hub-returned gradients to model
        self.extractor.apply_gradients(self.trainer.model, recovered)

        # Step 6 — optimizer step (sync, in executor)
        await loop.run_in_executor(None, self.trainer.optimizer.step)

        # Step 7 — reset gradients for next round
        await loop.run_in_executor(
            None,
            functools.partial(self.trainer.optimizer.zero_grad, set_to_none=False),
        )

        logger.info(
            "Round %d complete — loss=%.4f, grads sent=%d, received=%d",
            round_num, training_result.loss, len(grads), len(recovered),
        )

        return RoundResult(
            round_num=round_num,
            loss=training_result.loss,
            steps=training_result.steps,
            gradients_sent=len(grads),
            gradients_received=len(recovered),
        )

    # ------------------------------------------------------------------ #
    # Private helpers                                                       #
    # ------------------------------------------------------------------ #

    async def _upload_gradients(self, round_num: int, serialized: dict) -> None:
        """POST serialised gradients to the Hub.

        Endpoint: ``POST /rounds/{job_id}/submit``
        """
        body = {
            "round_num": round_num,
            "client_id": self.client_id,
            "gradients": serialized,
        }
        try:
            async with httpx.AsyncClient(
                base_url=self.hub_url, timeout=60.0
            ) as client:
                response = await client.post(
                    f"/rounds/{self.job_id}/submit",
                    json=body,
                )
                response.raise_for_status()
        except httpx.ConnectError as exc:
            raise HubConnectionError(
                f"Cannot reach Hub at {self.hub_url}. Is the Hub running? ({exc})"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise HubConnectionError(
                f"Hub returned {exc.response.status_code} on submit: {exc.response.text}"
            ) from exc

        logger.debug("Uploaded %d gradient tensors to Hub (round %d).", len(serialized), round_num)

    async def _fetch_aggregated(self, round_num: int) -> dict:
        """GET aggregated gradients from the Hub.

        Endpoint: ``GET /rounds/{job_id}/result?round_num=N``

        Returns:
            Serialised gradient dict (base64 format from Hub response).
        """
        try:
            async with httpx.AsyncClient(
                base_url=self.hub_url, timeout=60.0
            ) as client:
                response = await client.get(
                    f"/rounds/{self.job_id}/result",
                    params={"round_num": round_num},
                )
                response.raise_for_status()
        except httpx.ConnectError as exc:
            raise HubConnectionError(
                f"Cannot reach Hub at {self.hub_url}. ({exc})"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise HubConnectionError(
                f"Hub returned {exc.response.status_code} on result fetch: {exc.response.text}"
            ) from exc

        data = response.json()
        logger.debug(
            "Received aggregated gradients from Hub (round %d, clients=%d).",
            round_num, data.get("num_clients", 1),
        )
        return data["gradients"]
