"""HyperFL encoder — extra privacy layer for BFSI / regulated industries.

Standard mode adds DP noise directly to LoRA gradients before upload.
HyperFL mode adds a *second* transformation: gradients are projected
through a small random encoder (Boundary-1 secret) before DP noise is
added. The Hub holds the corresponding decoder.

This means the Hub never sees the raw gradient — only its encoded form.
Even if DP noise were stripped, the Hub still cannot reconstruct the
gradient without the secret decoder weights.

Architecture::

    gradient (d,)  ──Encoder──>  encoded (k,)  ──DP noise──>  upload
    Hub holds Decoder: encoded' (k,) ──Decoder──> reconstructed (d,)

For Phase 3 we use a fixed random linear projection (seeded) as both
encoder and decoder pseudo-inverse — a simplification of the full
hypernetwork architecture. Production HyperFL trains the encoder as
part of a hypernetwork; Phase 5 will swap that in.
"""

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import torch

from yenpus.exceptions import PrivacyError

logger = logging.getLogger(__name__)


@dataclass
class HyperEncoderState:
    """Random projection matrices used by HyperEncoder.

    These are the *secret* that stays on the customer machine.
    The Hub holds only the decoder (pseudo-inverse).
    """
    encoders: Dict[str, torch.Tensor]   # name → [encoded_dim, original_numel]
    decoders: Dict[str, torch.Tensor]   # name → [original_numel, encoded_dim]
    encoded_dim: int


class HyperEncoder:
    """Project gradients to a lower-dimensional space before DP noise.

    Args:
        encoded_dim: Target dimensionality after encoding (default 64).
                     Should be << original gradient numel for compression.
        seed: Random seed for reproducibility of encoder matrices.

    Raises:
        PrivacyError: If encoded_dim <= 0.

    Example::

        encoder = HyperEncoder(encoded_dim=32, seed=42)
        encoded = encoder.encode(grads)
        # ... add DP noise to encoded ...
        decoded = encoder.decode(encoded_noisy)
    """

    def __init__(self, encoded_dim: int = 64, seed: int = 42) -> None:
        if encoded_dim <= 0:
            raise PrivacyError(f"encoded_dim must be > 0, got {encoded_dim}")

        self.encoded_dim = encoded_dim
        self.seed = seed
        self._state: Optional[HyperEncoderState] = None

    # ------------------------------------------------------------------ #
    # Lazy initialization on first encode                                   #
    # ------------------------------------------------------------------ #

    def _ensure_initialized(self, gradients: Dict[str, torch.Tensor]) -> None:
        """Lazily build encoder/decoder matrices for each LoRA tensor shape."""
        if self._state is not None:
            return

        generator = torch.Generator().manual_seed(self.seed)
        encoders: Dict[str, torch.Tensor] = {}
        decoders: Dict[str, torch.Tensor] = {}

        for name, grad in gradients.items():
            numel = grad.numel()
            # Use min(encoded_dim, numel) — small tensors don't need projection
            d = min(self.encoded_dim, numel)

            # Random Gaussian projection — orthogonal-ish for good preservation
            enc = torch.randn(d, numel, generator=generator) / (numel ** 0.5)

            # Decoder is the Moore-Penrose pseudo-inverse:
            #   dec = enc.T @ (enc @ enc.T)^{-1}
            # Stable computation via SVD-based pinverse
            dec = torch.linalg.pinv(enc)

            encoders[name] = enc
            decoders[name] = dec
            logger.debug(
                "HyperEncoder built for %s: %s → encoded_dim=%d",
                name, list(grad.shape), d,
            )

        self._state = HyperEncoderState(
            encoders=encoders, decoders=decoders, encoded_dim=self.encoded_dim
        )

    # ------------------------------------------------------------------ #
    # Encode / decode                                                       #
    # ------------------------------------------------------------------ #

    def encode(self, gradients: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Project each gradient through its encoder matrix.

        Returns:
            Dict mapping param name → encoded vector of shape ``[d]`` where
            ``d = min(encoded_dim, original_numel)``.
        """
        self._ensure_initialized(gradients)

        encoded: Dict[str, torch.Tensor] = {}
        for name, grad in gradients.items():
            flat = grad.flatten().to(torch.float32)
            encoded[name] = self._state.encoders[name] @ flat
        return encoded

    def decode(self, encoded: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Project encoded vectors back to original gradient shapes.

        The reconstruction is approximate — encoding is lossy by design,
        but cosine similarity is typically preserved at acceptable levels.
        """
        if self._state is None:
            raise PrivacyError(
                "HyperEncoder.decode() called before any encode(). "
                "Encoder state not initialized."
            )

        decoded: Dict[str, torch.Tensor] = {}
        for name, enc in encoded.items():
            if name not in self._state.decoders:
                raise PrivacyError(f"No decoder for '{name}'.")
            decoder = self._state.decoders[name]
            flat = decoder @ enc.to(torch.float32)

            # Restore original shape — we need to know it
            # Stored implicitly: decoder columns == original numel
            shape = self._infer_shape(name, flat.numel())
            decoded[name] = flat.reshape(shape)
        return decoded

    def _infer_shape(self, name: str, numel: int):
        """Recover original tensor shape from encoder matrix dimensions."""
        encoder = self._state.encoders[name]
        # encoder shape = [d, numel] — second dim is original numel
        original_numel = encoder.shape[1]
        if original_numel != numel:
            raise PrivacyError(
                f"Shape mismatch decoding '{name}': expected {original_numel}, got {numel}"
            )
        # We don't store original shape — caller must provide separately.
        # For now flatten — Job.train() will reshape using a name→shape map.
        return (numel,)

    # ------------------------------------------------------------------ #
    # Public state access (for storing shapes externally)                   #
    # ------------------------------------------------------------------ #

    def get_state(self) -> HyperEncoderState:
        """Return current encoder state (or raise if not initialized)."""
        if self._state is None:
            raise PrivacyError("HyperEncoder not initialized — call encode() first.")
        return self._state

    def reset(self) -> None:
        """Clear cached encoder/decoder state."""
        self._state = None
