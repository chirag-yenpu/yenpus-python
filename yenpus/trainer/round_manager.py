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
    epsilon_spent: float = 0.0      # cumulative DP ε spent (if DP enabled)
    compression_ratio: float = 1.0  # gradient byte reduction (if compression enabled)


class RoundManager:
    """Orchestrates federated training rounds between :class:`LocalTrainer` and the Hub.

    Pipeline per round::

        train → extract → [DP noise] → [compress] → POST → GET → [decompress]
              → apply gradients → optimizer.step()

    Args:
        trainer: An initialised (``load_model()`` called) :class:`LocalTrainer`.
        extractor: :class:`GradientExtractor` instance.
        hub_url: Base URL of the local Hub server (e.g. ``"http://localhost:8000"``).
        job_id: Job identifier for Hub correlation.
        client_id: Unique client identifier (auto-generated UUID if ``None``).
        dp_engine: Optional :class:`DPEngine` — when set, adds Gaussian noise
                   to extracted gradients before upload.
        compressor: Optional :class:`Compressor` — when set, top-k+INT8 compresses
                    gradients. The Hub receives compressed payloads.
        hyper_encoder: Optional :class:`HyperEncoder` — when set, projects gradients
                       through a random linear encoder before DP (BFSI mode).
    """

    def __init__(
        self,
        trainer: LocalTrainer,
        extractor: GradientExtractor,
        hub_url: str,
        job_id: str,
        client_id: Optional[str] = None,
        dp_engine: Optional[object] = None,
        compressor: Optional[object] = None,
        hyper_encoder: Optional[object] = None,
    ) -> None:
        self.trainer = trainer
        self.extractor = extractor
        self.hub_url = hub_url.rstrip("/")
        self.job_id = job_id
        self.client_id = client_id or uuid.uuid4().hex[:12]
        self.dp_engine = dp_engine
        self.compressor = compressor
        self.hyper_encoder = hyper_encoder
        # Shape map for HyperFL decode (since encoder flattens)
        self._original_shapes: Dict[str, tuple] = {}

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

        # Step 1 — local training (sync, in executor)
        train_fn = functools.partial(self.trainer.train_one_epoch, epoch=round_num)
        training_result = await loop.run_in_executor(None, train_fn)

        # Step 2 — extract LoRA gradients
        grads: Dict[str, torch.Tensor] = self.extractor.extract(self.trainer.model)
        # Remember original shapes for HyperFL decode
        for name, g in grads.items():
            self._original_shapes[name] = tuple(g.shape)

        # Step 3 — optional HyperFL encoding (BFSI mode)
        if self.hyper_encoder is not None:
            grads = self.hyper_encoder.encode(grads)

        # Step 4 — optional DP noise
        epsilon_spent = 0.0
        if self.dp_engine is not None:
            grads = self.dp_engine.add_noise(grads)
            epsilon_spent = self.dp_engine.get_budget().epsilon_spent

        # Step 5 — serialise (with optional compression)
        compression_ratio = 1.0
        if self.compressor is not None:
            from yenpus.privacy.compressor import compressed_to_dict
            compressed = self.compressor.compress_dict(grads)
            serialized = {name: compressed_to_dict(c) for name, c in compressed.items()}
            compression_ratio = sum(c.compression_ratio for c in compressed.values()) / len(compressed)
            payload_envelope = {"format": "topk_int8", "tensors": serialized}
        else:
            serialized = self.extractor.serialize(grads)
            payload_envelope = {"format": "raw_b64", "tensors": serialized}

        # Step 6 — upload to Hub
        await self._upload_gradients(round_num=round_num, payload=payload_envelope)

        # Step 7 — fetch aggregated gradients
        recovered_envelope = await self._fetch_aggregated(round_num=round_num)
        recovered_format = recovered_envelope.get("format", "raw_b64")
        recovered_tensors = recovered_envelope["tensors"]

        if recovered_format == "topk_int8":
            from yenpus.privacy.compressor import dict_to_compressed
            recovered = {
                name: self.compressor.decompress(dict_to_compressed(d))
                for name, d in recovered_tensors.items()
            }
        else:
            recovered = self.extractor.deserialize(recovered_tensors)

        # Step 8 — optional HyperFL decode (reshape back to original)
        if self.hyper_encoder is not None:
            recovered = self.hyper_encoder.decode(recovered)
            # Re-shape flattened decoder output back to original
            recovered = {
                name: t.reshape(self._original_shapes[name])
                for name, t in recovered.items()
            }

        # Step 9 — apply Hub-returned gradients to model
        self.extractor.apply_gradients(self.trainer.model, recovered)

        # Step 10 — optimizer step
        await loop.run_in_executor(None, self.trainer.optimizer.step)
        await loop.run_in_executor(
            None,
            functools.partial(self.trainer.optimizer.zero_grad, set_to_none=False),
        )

        logger.info(
            "Round %d complete — loss=%.4f, grads sent=%d, ε=%.4f, comp=%.1f×",
            round_num, training_result.loss, len(grads), epsilon_spent, compression_ratio,
        )

        return RoundResult(
            round_num=round_num,
            loss=training_result.loss,
            steps=training_result.steps,
            gradients_sent=len(grads),
            gradients_received=len(recovered),
            epsilon_spent=epsilon_spent,
            compression_ratio=compression_ratio,
        )

    # ------------------------------------------------------------------ #
    # Private helpers                                                       #
    # ------------------------------------------------------------------ #

    async def _upload_gradients(self, round_num: int, payload: dict) -> None:
        """POST gradient payload to the Hub.

        Endpoint: ``POST /rounds/{job_id}/submit``

        Args:
            round_num: Current round number.
            payload: Either a flat dict (legacy raw_b64) or an envelope with
                     ``{"format": "topk_int8" | "raw_b64", "tensors": {...}}``.
        """
        # Backward-compat: if caller passed a tensor-dict directly, wrap it.
        if "format" in payload and "tensors" in payload:
            envelope = payload
        else:
            envelope = {"format": "raw_b64", "tensors": payload}

        body = {
            "round_num": round_num,
            "client_id": self.client_id,
            "format": envelope["format"],
            "gradients": envelope["tensors"],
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

        logger.debug(
            "Uploaded %d gradient tensors to Hub (round %d, format=%s).",
            len(envelope["tensors"]), round_num, envelope["format"],
        )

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
        return {
            "format": data.get("format", "raw_b64"),
            "tensors": data["gradients"],
        }
