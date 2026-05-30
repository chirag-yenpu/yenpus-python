"""Differential Privacy engine — Gaussian noise + RDP budget accounting.

Implements DP-SGD-style noise on extracted LoRA gradients.

The Gaussian mechanism gives (α, εα)-RDP where::

    εα = α · C² / (2 · σ²)        for sensitivity C and noise scale σ.

We track cumulative RDP across rounds and convert to (ε, δ)-DP on demand
via the standard conversion::

    ε = εα + log(1/δ) / (α - 1)

This is the same accounting used by Opacus's RDPAccountant for a single
Gaussian step. We implement it manually to keep the dependency surface
small and to give clear control over per-round budget.

References:
- Mironov, "Rényi Differential Privacy" (2017)
- Abadi et al., "Deep Learning with Differential Privacy" (2016)
"""

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from yenpus.exceptions import PrivacyError

logger = logging.getLogger(__name__)


@dataclass
class DPBudget:
    """Tracks DP budget consumption over training rounds."""
    target_epsilon: float           # total ε budget for the job
    target_delta: float = 1e-5      # standard δ ≈ 1/N
    epsilon_spent: float = 0.0
    rounds_completed: int = 0
    rdp_alphas: List[float] = field(
        default_factory=lambda: [1.5, 2.0, 3.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    )
    rdp_eps: List[float] = field(default_factory=list)

    def __post_init__(self):
        if not self.rdp_eps:
            self.rdp_eps = [0.0] * len(self.rdp_alphas)

    @property
    def epsilon_remaining(self) -> float:
        return max(0.0, self.target_epsilon - self.epsilon_spent)

    def is_exhausted(self) -> bool:
        return self.epsilon_spent >= self.target_epsilon


class DPEngine:
    """Apply (ε, δ)-Differential Privacy to extracted gradients.

    Workflow per round::

        engine = DPEngine(target_epsilon=1.0, total_rounds=10)
        # ... train step + extractor.extract() ...
        noised_grads = engine.add_noise(grads)
        eps_spent = engine.budget.epsilon_spent

    Args:
        target_epsilon: Total ε budget for the entire training job (default 1.0).
        target_delta: Privacy parameter δ (default 1e-5).
        total_rounds: Number of rounds the budget should be spread across.
        clip_norm: L2 clipping norm per gradient tensor (sensitivity bound,
                   default 1.0). Smaller = stronger privacy, lower utility.
        seed: Optional seed for reproducible noise.

    Raises:
        PrivacyError: If target_epsilon <= 0 or total_rounds <= 0.
    """

    def __init__(
        self,
        target_epsilon: float = 1.0,
        target_delta: float = 1e-5,
        total_rounds: int = 10,
        clip_norm: float = 1.0,
        seed: Optional[int] = None,
    ) -> None:
        if target_epsilon <= 0:
            raise PrivacyError(f"target_epsilon must be > 0, got {target_epsilon}")
        if total_rounds <= 0:
            raise PrivacyError(f"total_rounds must be > 0, got {total_rounds}")
        if clip_norm <= 0:
            raise PrivacyError(f"clip_norm must be > 0, got {clip_norm}")

        self.target_epsilon = target_epsilon
        self.target_delta = target_delta
        self.total_rounds = total_rounds
        self.clip_norm = clip_norm
        self.budget = DPBudget(
            target_epsilon=target_epsilon, target_delta=target_delta
        )

        # Calibrate noise multiplier σ so that the cumulative RDP after
        # total_rounds equals target_epsilon at the best α.
        self.noise_multiplier = self._calibrate_noise_multiplier()

        if seed is not None:
            self._generator = torch.Generator().manual_seed(seed)
        else:
            self._generator = None

        logger.info(
            "DPEngine ready: ε=%.4f δ=%.0e rounds=%d C=%.2f σ=%.4f",
            target_epsilon, target_delta, total_rounds, clip_norm, self.noise_multiplier,
        )

    # ------------------------------------------------------------------ #
    # Core API                                                              #
    # ------------------------------------------------------------------ #

    def add_noise(self, gradients: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Clip + add Gaussian noise to each gradient tensor.

        For each tensor ``g``::

            g_clipped = g · min(1, C / ||g||₂)
            g_noised  = g_clipped + N(0, σ²C² · I)

        After noising, RDP accounting is updated for one Gaussian step.

        Args:
            gradients: Dict of LoRA gradient tensors.

        Returns:
            Dict of noised gradient tensors (same keys and shapes).

        Raises:
            PrivacyError: If the privacy budget is exhausted.
        """
        if self.budget.is_exhausted():
            raise PrivacyError(
                f"DP budget exhausted: spent ε={self.budget.epsilon_spent:.4f} "
                f"of target {self.target_epsilon:.4f}."
            )

        noised: Dict[str, torch.Tensor] = {}
        for name, grad in gradients.items():
            clipped = self._clip(grad)
            noise = self._sample_noise(clipped.shape)
            noised[name] = clipped + noise

        self._account_one_step()
        return noised

    def get_budget(self) -> DPBudget:
        """Return the current budget snapshot."""
        return self.budget

    # ------------------------------------------------------------------ #
    # Privacy accounting                                                    #
    # ------------------------------------------------------------------ #

    def _calibrate_noise_multiplier(self) -> float:
        """Binary-search σ so that cumulative RDP after total_rounds = target_epsilon."""
        lo, hi = 0.1, 1000.0
        for _ in range(60):
            mid = (lo + hi) / 2
            eps_total = self._epsilon_after_rounds(mid, self.total_rounds)
            if eps_total > self.target_epsilon:
                lo = mid  # noise too small, need more
            else:
                hi = mid
        return hi

    def _epsilon_after_rounds(self, sigma: float, rounds: int) -> float:
        """Convert RDP at all alphas to (ε, δ)-DP, take min."""
        best = float("inf")
        for alpha in self.budget.rdp_alphas:
            # RDP for one Gaussian step at sensitivity C, noise σC: εα = α / (2σ²)
            rdp_one = alpha / (2.0 * sigma * sigma)
            rdp_total = rounds * rdp_one
            eps = rdp_total + math.log(1.0 / self.target_delta) / (alpha - 1.0)
            best = min(best, eps)
        return best

    def _account_one_step(self) -> None:
        """Update RDP accumulator after one noised gradient release."""
        for i, alpha in enumerate(self.budget.rdp_alphas):
            self.budget.rdp_eps[i] += alpha / (2.0 * self.noise_multiplier ** 2)

        # Convert to (ε, δ)-DP — best alpha
        best = float("inf")
        for i, alpha in enumerate(self.budget.rdp_alphas):
            eps = self.budget.rdp_eps[i] + math.log(1.0 / self.target_delta) / (alpha - 1.0)
            best = min(best, eps)
        self.budget.epsilon_spent = best
        self.budget.rounds_completed += 1

    # ------------------------------------------------------------------ #
    # Helpers                                                               #
    # ------------------------------------------------------------------ #

    def _clip(self, tensor: torch.Tensor) -> torch.Tensor:
        """L2-clip a tensor to ``clip_norm`` (sensitivity bound)."""
        norm = tensor.norm(p=2)
        scale = torch.clamp(self.clip_norm / (norm + 1e-12), max=1.0)
        return tensor * scale

    def _sample_noise(self, shape) -> torch.Tensor:
        """Sample i.i.d. Gaussian noise with σ = noise_multiplier · clip_norm."""
        std = self.noise_multiplier * self.clip_norm
        if self._generator is not None:
            return torch.randn(shape, generator=self._generator) * std
        return torch.randn(shape) * std
