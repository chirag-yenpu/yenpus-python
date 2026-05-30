"""Extract LoRA gradients from a PEFT model and serialize them for Hub transport."""

import base64
import logging
from typing import Any, Dict

import numpy as np
import torch

from yenpus.exceptions import JobError

logger = logging.getLogger(__name__)


class GradientExtractor:
    """Extracts LoRA gradient tensors from a PEFT model after backward pass.

    Gradient dict keys are full PEFT parameter names, e.g.:
        "base_model.model.transformer.h.0.attn.c_attn.lora_A.default.weight"

    Usage::

        extractor = GradientExtractor()

        # After loss.backward():
        grads = extractor.extract(model)

        # Serialize for HTTP transport:
        payload = extractor.serialize(grads)          # → JSON-safe dict
        recovered = extractor.deserialize(payload)    # → Dict[str, Tensor]

        # Apply Hub-returned grads back onto the model:
        extractor.apply_gradients(model, recovered)
        optimizer.step()
    """

    def extract(self, model: Any) -> Dict[str, torch.Tensor]:
        """Return ``{param_name: grad}`` for all LoRA parameters.

        Zero-gradient tensors (lora_A on step 1 before lora_B is non-zero)
        are included as ``torch.zeros_like(param.data)`` so the payload has
        a consistent, deterministic shape every round.

        Args:
            model: A PEFT model after ``loss.backward()`` has been called.

        Returns:
            Dict mapping full parameter names to detached CPU gradient tensors.

        Raises:
            JobError: If no LoRA parameters are found in the model.
        """
        grads: Dict[str, torch.Tensor] = {}

        for name, param in model.named_parameters():
            if "lora_" not in name:
                continue
            if param.grad is not None:
                grads[name] = param.grad.detach().cpu().clone()
            else:
                # Zero tensor preserves shape — lora_A is zero on round 1
                grads[name] = torch.zeros_like(param.data.cpu())

        if not grads:
            raise JobError(
                "No LoRA parameters found in model. "
                "Ensure the model was wrapped with get_peft_model()."
            )

        logger.debug("Extracted %d LoRA gradient tensors.", len(grads))
        return grads

    def apply_gradients(
        self,
        model: Any,
        gradients: Dict[str, torch.Tensor],
    ) -> None:
        """Overwrite ``.grad`` on each LoRA parameter with the provided tensor.

        Called after the Hub returns an aggregated (or identity) gradient so
        that ``optimizer.step()`` applies the Hub-side update.

        Args:
            model: PEFT model whose LoRA ``.grad`` fields will be overwritten.
            gradients: Dict in the same format returned by :meth:`extract`.

        Raises:
            JobError: If a gradient key is not found in the model.
        """
        param_map = {name: param for name, param in model.named_parameters()}

        for name, grad_tensor in gradients.items():
            if name not in param_map:
                raise JobError(
                    f"Gradient key '{name}' not found in model parameters."
                )
            param = param_map[name]
            param.grad = grad_tensor.to(param.device)

        logger.debug("Applied %d gradient tensors to model.", len(gradients))

    # ------------------------------------------------------------------ #
    # Serialization                                                         #
    # ------------------------------------------------------------------ #

    @staticmethod
    def serialize(gradients: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Convert gradient dict to a JSON-serialisable format.

        Each tensor is encoded as::

            {
                "data":  "<base64-encoded float32 bytes>",
                "shape": [8, 768],
                "dtype": "float32"
            }

        Args:
            gradients: Output of :meth:`extract`.

        Returns:
            Dict suitable for ``json.dumps`` or a FastAPI request body.
        """
        payload: Dict[str, Any] = {}
        for name, tensor in gradients.items():
            arr = tensor.detach().cpu().numpy().astype(np.float32)
            payload[name] = {
                "data": base64.b64encode(arr.tobytes()).decode("ascii"),
                "shape": list(arr.shape),
                "dtype": "float32",
            }
        return payload

    @staticmethod
    def deserialize(payload: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Reconstruct gradient dict from the serialised format.

        Args:
            payload: Output of :meth:`serialize` (or the Hub's JSON response).

        Returns:
            ``Dict[str, torch.Tensor]`` with the same keys and shapes.
        """
        grads: Dict[str, torch.Tensor] = {}
        for name, meta in payload.items():
            raw = base64.b64decode(meta["data"])
            arr = np.frombuffer(raw, dtype=np.float32).reshape(meta["shape"]).copy()
            grads[name] = torch.from_numpy(arr)
        return grads
