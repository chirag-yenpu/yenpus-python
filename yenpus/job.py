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

        # Track whether the user explicitly set target_modules so that
        # LocalTrainer can auto-detect when they didn't.
        self._target_modules_user_set = self.target_modules is not None

        # Apply model-registry defaults for rank/alpha/target_modules
        if self.model_config is not None:
            if self.rank is None:
                self.rank = self.model_config.default_lora_rank
            if self.alpha is None:
                self.alpha = float(self.model_config.default_lora_alpha)
            if self.target_modules is None:
                self.target_modules = list(self.model_config.default_target_modules)
        else:
            # BYOM: only apply rank/alpha defaults — let LocalTrainer
            # auto-detect target_modules from the model architecture.
            if self.rank is None:
                self.rank = 8
            if self.alpha is None:
                self.alpha = 16.0
            # target_modules stays None for BYOM; LocalTrainer will auto-resolve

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

        For ``distilgpt2`` / ``gpt2`` models, runs a **real** local training
        loop (HuggingFace + PEFT LoRA) and communicates with the local Hub
        for gradient aggregation.

        For all other models, executes a Phase 1 simulation stub until
        their full training path is wired in Phase 5.

        Args:
            rounds: Number of federated rounds to run.
            epochs_per_round: Local training epochs per round.
            callback: Optional callable invoked after each round::

                callback(round_num, loss, epsilon_remaining)

        Returns:
            :class:`~yenpus.adapter.Adapter` with training metadata and
            real LoRA weight tensors (for Phase 2 models).

        Raises:
            ConfigError: If :func:`yenpus.init` was not called first.
        """
        from yenpus import _auth_manager  # lazy import to avoid circular

        if _auth_manager is None:
            raise ConfigError("SDK not initialized. Call yenpus.init() first.")

        if rounds <= 0:
            raise JobError(f"rounds must be > 0, got {rounds}")

        # Resolve HF model ID (registry or BYOM)
        hf_model_id = self.model_config.hf_id if self.model_config else self.model

        # Real training path: supported open-source models that LocalTrainer
        # can handle out-of-the-box (auto-detects LoRA target modules).
        REAL_TRAINER_MODELS = {
            # GPT-2 family
            "distilgpt2", "gpt2", "gpt2-medium", "gpt2-large",
            # EleutherAI Pythia
            "EleutherAI/pythia-70m", "EleutherAI/pythia-160m", "EleutherAI/pythia-410m",
            # Qwen 2.5
            "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct",
            "Qwen/Qwen2.5-1.5B-Instruct",
            # TinyLlama
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            # Microsoft Phi
            "microsoft/phi-2",
        }
        use_real_trainer = (
            hf_model_id in REAL_TRAINER_MODELS or self.model in REAL_TRAINER_MODELS
        )

        logger.info(
            "Starting job %s | model=%s | rounds=%d | ε=%.2f | mode=%s | real_trainer=%s",
            self.job_id, self.model, rounds, self.epsilon, self.mode, use_real_trainer,
        )

        print(f"\n🚀  YenPUs Training  [{self.job_id}]")
        print(f"    model   : {self.model}")
        print(f"    dataset : {self.dataset}")
        print(f"    rounds  : {rounds}  |  ε budget : {self.epsilon}  |  mode : {self.mode}")
        print(f"    LoRA    : rank={self.rank}, alpha={self.alpha}")
        if use_real_trainer:
            print(f"    backend : real (LocalTrainer + Hub)")
        else:
            print(f"    backend : stub (Phase 1 simulation)")
        print()

        if use_real_trainer:
            return await self._train_real(
                hf_model_id=hf_model_id,
                rounds=rounds,
                epochs_per_round=epochs_per_round,
                callback=callback,
            )
        else:
            return await self._train_stub(
                hf_model_id=hf_model_id,
                rounds=rounds,
                epochs_per_round=epochs_per_round,
                callback=callback,
            )

    async def _train_real(
        self,
        hf_model_id: str,
        rounds: int,
        epochs_per_round: int,
        callback: Optional[Callable],
    ) -> Adapter:
        """Real training path: LocalTrainer + RoundManager + Hub.

        Privacy stack assembled per ``self.mode``:
          - ``"none"``     → raw gradients (testing only)
          - ``"standard"`` → DP noise + top-k/INT8 compression (default)
          - ``"hyperfl"``  → HyperFL encoder + DP noise + compression (BFSI)
        """
        import asyncio as _asyncio
        from yenpus.config import get_config
        from yenpus.privacy import Compressor, DPEngine, HyperEncoder
        from yenpus.trainer import GradientExtractor, LocalTrainer, RoundManager

        loop = _asyncio.get_running_loop()
        config = get_config()

        # Pass target_modules only if user explicitly set them; otherwise
        # let LocalTrainer auto-detect from the model architecture.
        trainer_target_modules = (
            self.target_modules if self._target_modules_user_set else None
        )

        trainer = LocalTrainer(
            model_id=hf_model_id,
            data_dir=self.dataset,
            rank=self.rank,
            alpha=self.alpha,
            target_modules=trainer_target_modules,
            seed=self.seed,
        )

        print("    Loading model (first run downloads weights) ...")
        await loop.run_in_executor(None, trainer.load_model)
        print("    Model ready ✓\n")

        # ── Build privacy stack per mode ──────────────────────────────
        dp_engine = None
        compressor = None
        hyper_encoder = None

        if self.mode == "standard":
            dp_engine = DPEngine(
                target_epsilon=self.epsilon,
                total_rounds=rounds,
                clip_norm=1.0,
                seed=self.seed,
            )
            compressor = Compressor(top_k_percent=0.10)
            print(f"    Privacy : standard (DP ε={self.epsilon}, top-k 10%, INT8)")
        elif self.mode == "hyperfl":
            hyper_encoder = HyperEncoder(encoded_dim=64, seed=self.seed)
            dp_engine = DPEngine(
                target_epsilon=self.epsilon,
                total_rounds=rounds,
                clip_norm=1.0,
                seed=self.seed,
            )
            compressor = Compressor(top_k_percent=0.10)
            print(f"    Privacy : hyperfl (encoder dim=64, DP ε={self.epsilon}, top-k 10%)")
        else:
            print(f"    Privacy : none  ⚠ (raw gradients — testing only)")
        print()

        extractor = GradientExtractor()
        round_manager = RoundManager(
            trainer=trainer,
            extractor=extractor,
            hub_url=config.hub_url,
            job_id=self.job_id,
            dp_engine=dp_engine,
            compressor=compressor,
            hyper_encoder=hyper_encoder,
        )

        # ε accounting: use DPEngine's RDP accountant if available,
        # else fall back to uniform per-round allocation.
        epsilon_per_round = self.epsilon / rounds
        epsilon_spent = 0.0
        start_time = time.time()

        for round_num in range(1, rounds + 1):
            round_result = await round_manager.run_round(
                round_num=round_num,
                epochs_per_round=epochs_per_round,
            )

            if dp_engine is not None:
                epsilon_spent = round_result.epsilon_spent
            else:
                epsilon_spent += epsilon_per_round
            epsilon_remaining = max(0.0, self.epsilon - epsilon_spent)
            elapsed = time.time() - start_time

            comp_str = (
                f"comp={round_result.compression_ratio:.1f}× "
                if round_result.compression_ratio > 1.01
                else ""
            )
            print(
                f"  Round {round_num:>3}/{rounds}  "
                f"loss={round_result.loss:.4f}  "
                f"ε_spent={epsilon_spent:.4f}  "
                f"ε_left={epsilon_remaining:.4f}  "
                f"{comp_str}"
                f"grads={round_result.gradients_sent}  "
                f"[{elapsed:.1f}s]"
            )

            if callback is not None:
                callback(round_num, round_result.loss, epsilon_remaining)

        print(f"\n✅  Training complete in {time.time() - start_time:.1f}s")

        adapter = Adapter(
            job_id=self.job_id,
            model_id=hf_model_id,
            model_name=self.model,
            rounds_completed=rounds,
            epsilon_used=round(epsilon_spent, 6),
            rank=self.rank,
            alpha=self.alpha,
            created_at=datetime.utcnow(),
            weights=trainer.get_lora_weights(),  # real LoRA tensors
        )
        logger.info("Job %s finished (real). Adapter has %d weight tensors.", self.job_id, len(adapter.weights))
        return adapter

    async def _train_stub(
        self,
        hf_model_id: str,
        rounds: int,
        epochs_per_round: int,
        callback: Optional[Callable],
    ) -> Adapter:
        """Phase 1 stub path: simulated loss, no real training."""
        epsilon_per_round = self.epsilon / rounds
        epsilon_spent = 0.0
        start_time = time.time()

        for round_num in range(1, rounds + 1):
            await asyncio.sleep(0.05)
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

        adapter = Adapter(
            job_id=self.job_id,
            model_id=hf_model_id,
            model_name=self.model,
            rounds_completed=rounds,
            epsilon_used=round(epsilon_spent, 6),
            rank=self.rank,
            alpha=self.alpha,
            created_at=datetime.utcnow(),
            weights={},
        )
        logger.info("Job %s finished (stub).", self.job_id)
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
