"""Job — configures and runs a distributed LoRA training job."""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Union

from yenpus.adapter import Adapter
from yenpus.exceptions import ConfigError, JobError, PrivacyError
from yenpus.models.config import ModelConfig, get_model_config

logger = logging.getLogger(__name__)

VALID_MODES = {"standard", "hyperfl", "none"}


@dataclass
class Job:
    """A YenPUs training job.

    Creates a local LoRA training configuration. Call :meth:`train` to run.

    Example::

        import yenpus, asyncio

        async def main():
            await yenpus.init(api_key="yen_test_sk_abc123")
            job = yenpus.Job(
                model="mistral-7b-instruct",
                dataset="./data/",
                epsilon=1.0,
            )
            adapter = await job.train(rounds=10)
            adapter.save("./output/")

        asyncio.run(main())

    Args:
        model: Pre-configured model name (e.g. ``"mistral-7b-instruct"``) or
               a HuggingFace model ID / local path for BYOM.
        dataset: Path to training-data directory containing ``train.jsonl``.
        epsilon: Differential-privacy budget (ε > 0, default 1.0).
        rank: LoRA rank. ``None`` uses the model-registry default.
        alpha: LoRA alpha scaling factor. ``None`` uses the model-registry default.
        target_modules: Attention module names to apply LoRA to.
                        ``None`` uses the model-registry default.
        mode: Privacy mode — ``"standard"``, ``"hyperfl"``, or ``"none"``.
        seed: Random seed for reproducibility (default 42).
        validate_dataset: Whether to check dataset path on creation (disable
                          in unit tests that use temp dirs).
    """

    model: str
    dataset: Union[str, Path]
    epsilon: float = 1.0
    rank: Optional[int] = None
    alpha: Optional[float] = None
    target_modules: Optional[List[str]] = None
    mode: str = "standard"
    seed: int = 42
    validate_dataset: bool = True

    # Auto-populated in __post_init__
    job_id: str = field(default="", init=False)
    created_at: datetime = field(default_factory=datetime.utcnow, init=False)
    model_config: Optional[ModelConfig] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # Resolve model config (registry lookup or BYOM)
        try:
            self.model_config = get_model_config(self.model)
        except ValueError:
            # BYOM: not in registry — treat as HF model ID or local path
            logger.warning(
                "Model '%s' not in registry — treating as custom model (BYOM).", self.model
            )
            self.model_config = None

        # Validate epsilon
        if self.epsilon <= 0:
            raise PrivacyError(
                f"epsilon must be > 0 for differential privacy, got {self.epsilon}"
            )

        # Validate mode
        if self.mode not in VALID_MODES:
            raise JobError(
                f"Invalid mode '{self.mode}'. Choose from: {', '.join(sorted(VALID_MODES))}"
            )

        # Validate dataset path
        if self.validate_dataset:
            dataset_path = Path(self.dataset)
            if not dataset_path.is_dir():
                raise JobError(
                    f"Dataset directory not found: {self.dataset}"
                )

        # Apply model-registry defaults for rank/alpha/target_modules
        if self.model_config is not None:
            if self.rank is None:
                self.rank = self.model_config.default_lora_rank
            if self.alpha is None:
                self.alpha = float(self.model_config.default_lora_alpha)
            if self.target_modules is None:
                self.target_modules = list(self.model_config.default_target_modules)
        else:
            # Sensible BYOM defaults
            if self.rank is None:
                self.rank = 8
            if self.alpha is None:
                self.alpha = 16.0
            if self.target_modules is None:
                self.target_modules = ["q_proj", "v_proj"]

        # Auto-generate job ID
        self.job_id = f"job_{uuid.uuid4().hex[:12]}"

    # ------------------------------------------------------------------ #
    # Training                                                             #
    # ------------------------------------------------------------------ #

    async def train(
        self,
        rounds: int = 10,
        epochs_per_round: int = 1,
        callback: Optional[Callable] = None,
    ) -> Adapter:
        """Run training for *rounds* federated rounds.

        In Phase 1 this executes a **local simulation** of the training loop
        (no Hub or device dependency). Real gradient computation + DP noise
        will be wired in Phase 2 (LocalTrainer) and Phase 4 (Hub).

        Args:
            rounds: Number of federated rounds to run.
            epochs_per_round: Local epochs per round.
            callback: Optional callable invoked after each round::

                callback(round_num, loss, epsilon_remaining)

        Returns:
            :class:`~yenpus.adapter.Adapter` with training metadata.

        Raises:
            ConfigError: If :func:`yenpus.init` was not called first.
        """
        from yenpus import _auth_manager  # lazy import to avoid circular

        if _auth_manager is None:
            raise ConfigError("SDK not initialized. Call yenpus.init() first.")

        if rounds <= 0:
            raise JobError(f"rounds must be > 0, got {rounds}")

        logger.info(
            "Starting job %s | model=%s | rounds=%d | ε=%.2f | mode=%s",
            self.job_id, self.model, rounds, self.epsilon, self.mode,
        )

        epsilon_per_round = self.epsilon / rounds
        epsilon_spent = 0.0
        start_time = time.time()

        print(f"\n🚀  YenPUs Training  [{self.job_id}]")
        print(f"    model   : {self.model}")
        print(f"    dataset : {self.dataset}")
        print(f"    rounds  : {rounds}  |  ε budget : {self.epsilon}  |  mode : {self.mode}")
        print(f"    LoRA    : rank={self.rank}, alpha={self.alpha}")
        print()

        for round_num in range(1, rounds + 1):
            # ── Phase 1 stub ─────────────────────────────────────────────
            # Simulate one training round with a realistic progress display.
            # Phase 2 will replace this with LocalTrainer.train_epoch().
            await asyncio.sleep(0.05)   # simulate I/O

            # Simulated loss that decreases over rounds
            loss = 2.5 * (0.85 ** (round_num - 1)) + 0.1

            epsilon_spent += epsilon_per_round
            epsilon_remaining = max(0.0, self.epsilon - epsilon_spent)
            elapsed = time.time() - start_time

            print(
                f"  Round {round_num:>3}/{rounds}  "
                f"loss={loss:.4f}  "
                f"ε_spent={epsilon_spent:.4f}  "
                f"ε_left={epsilon_remaining:.4f}  "
                f"[{elapsed:.1f}s]"
            )

            if callback is not None:
                callback(round_num, loss, epsilon_remaining)

        print(f"\n✅  Training complete in {time.time() - start_time:.1f}s")

        # Build and return Adapter
        adapter = Adapter(
            job_id=self.job_id,
            model_id=self.model_config.hf_id if self.model_config else self.model,
            model_name=self.model,
            rounds_completed=rounds,
            epsilon_used=round(epsilon_spent, 6),
            rank=self.rank,
            alpha=self.alpha,
            created_at=datetime.utcnow(),
            weights={},   # Phase 2 will populate real LoRA weight tensors
        )

        logger.info("Job %s finished. Adapter ready.", self.job_id)
        return adapter

    # ------------------------------------------------------------------ #
    # Status / control (stubs — Phase 4)                                  #
    # ------------------------------------------------------------------ #

    def status(self) -> dict:
        """Return current job status dict."""
        return {
            "job_id": self.job_id,
            "model": self.model,
            "epsilon": self.epsilon,
            "mode": self.mode,
            "created_at": self.created_at.isoformat(),
        }

    def __repr__(self) -> str:
        return (
            f"Job(id={self.job_id!r}, model={self.model!r}, "
            f"dataset={str(self.dataset)!r}, ε={self.epsilon})"
        )
