"""Local HuggingFace + PEFT LoRA trainer for single-machine training."""

import json
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from yenpus.exceptions import JobError

logger = logging.getLogger(__name__)

# Per-model LoRA target modules. When a model_id isn't here, we auto-detect
# from the architecture name prefix via _ARCH_TARGET_MODULES below.
_DEFAULT_TARGET_MODULES: Dict[str, List[str]] = {
    # OpenAI GPT-2 family (uses Conv1D `c_attn` for fused QKV)
    "distilgpt2": ["c_attn"],
    "gpt2": ["c_attn"],
    "gpt2-medium": ["c_attn"],
    "gpt2-large": ["c_attn"],
    # EleutherAI Pythia (GPTNeoX architecture — fused QKV)
    "EleutherAI/pythia-70m": ["query_key_value"],
    "EleutherAI/pythia-160m": ["query_key_value"],
    "EleutherAI/pythia-410m": ["query_key_value"],
    # Qwen 2.5 (LLaMA-like with separate q/k/v projections)
    "Qwen/Qwen2.5-0.5B": ["q_proj", "v_proj"],
    "Qwen/Qwen2.5-0.5B-Instruct": ["q_proj", "v_proj"],
    "Qwen/Qwen2.5-1.5B-Instruct": ["q_proj", "v_proj"],
    # TinyLlama (LLaMA architecture)
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": ["q_proj", "v_proj"],
    # Microsoft Phi-2 (Phi architecture)
    "microsoft/phi-2": ["q_proj", "v_proj"],
    # Llama 3.2 family
    "meta-llama/Llama-3.2-1B": ["q_proj", "v_proj"],
    "meta-llama/Llama-3.2-3B": ["q_proj", "v_proj"],
}

# Architecture-based fallback when model_id isn't in the table above.
# Matched by case-insensitive substring of the model_id.
_ARCH_TARGET_MODULES: List[tuple] = [
    ("pythia", ["query_key_value"]),
    ("gpt-neox", ["query_key_value"]),
    ("gpt2", ["c_attn"]),
    ("qwen", ["q_proj", "v_proj"]),
    ("llama", ["q_proj", "v_proj"]),
    ("mistral", ["q_proj", "v_proj"]),
    ("phi", ["q_proj", "v_proj"]),
    ("falcon", ["query_key_value"]),
]


def _resolve_target_modules(model_id: str) -> List[str]:
    """Resolve LoRA target modules for a model — explicit map first, then heuristic."""
    if model_id in _DEFAULT_TARGET_MODULES:
        return _DEFAULT_TARGET_MODULES[model_id]
    lower = model_id.lower()
    for keyword, modules in _ARCH_TARGET_MODULES:
        if keyword in lower:
            return modules
    return ["q_proj", "v_proj"]


@dataclass
class TrainingResult:
    """Outcome of one local training epoch."""
    loss: float
    steps: int
    epoch: int


class LocalTrainer:
    """Synchronous HuggingFace + PEFT LoRA trainer.

    Designed to be called from ``Job.train()`` via
    ``asyncio.run_in_executor`` so heavy compute never blocks the event loop.

    Args:
        model_id: HuggingFace model ID (e.g. ``"distilgpt2"``).
        data_dir: Path to directory containing ``train.jsonl``.
        rank: LoRA rank (default 8).
        alpha: LoRA alpha scaling factor (default 16.0).
        target_modules: Modules to apply LoRA to. ``None`` uses per-model defaults.
        seed: Random seed (default 42).
        max_length: Max tokenizer sequence length (default 128).
        batch_size: Training batch size (default 2).
        learning_rate: AdamW learning rate (default 2e-4).
        device: torch device string (default ``"cpu"``).

    Example::

        trainer = LocalTrainer(model_id="distilgpt2", data_dir="./data/")
        trainer.load_model()
        result = trainer.train_one_epoch(epoch=1)
        weights = trainer.get_lora_weights()
    """

    def __init__(
        self,
        model_id: str,
        data_dir: Union[str, Path],
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: Optional[List[str]] = None,
        seed: int = 42,
        max_length: int = 128,
        batch_size: int = 2,
        learning_rate: float = 2e-4,
        device: str = "cpu",
    ) -> None:
        self.model_id = model_id
        self.data_dir = Path(data_dir)
        self.rank = rank
        self.alpha = alpha
        self.seed = seed
        self.max_length = max_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.device = torch.device(device)

        # Resolve target modules (explicit map → architecture heuristic)
        if target_modules is not None:
            self.target_modules = target_modules
        else:
            self.target_modules = _resolve_target_modules(model_id)

        self.model: Optional[torch.nn.Module] = None
        self.tokenizer: Optional[AutoTokenizer] = None
        self.optimizer: Optional[torch.optim.AdamW] = None
        self._is_loaded: bool = False

        torch.manual_seed(seed)

    # ------------------------------------------------------------------ #
    # Model loading                                                         #
    # ------------------------------------------------------------------ #

    def load_model(self) -> None:
        """Load base model and apply LoRA config.

        Idempotent — subsequent calls are no-ops if the model is already loaded.

        Raises:
            JobError: If model loading fails (e.g. model not found or network error).
        """
        if self._is_loaded:
            logger.debug("Model already loaded — skipping.")
            return

        logger.info("Loading model '%s' ...", self.model_id)

        try:
            # Suppress PEFT's Conv1D fan_in_fan_out warning (expected for GPT-2 family)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=".*fan_in_fan_out.*",
                    category=UserWarning,
                )

                self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token

                base_model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    torch_dtype=torch.float32,
                )
                base_model.to(self.device)

                lora_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=self.rank,
                    lora_alpha=int(self.alpha),
                    target_modules=self.target_modules,
                    lora_dropout=0.0,
                    bias="none",
                )
                self.model = get_peft_model(base_model, lora_config)

            trainable, total = self._count_params()
            logger.info(
                "Model loaded. Trainable params: %d / %d (%.2f%%)",
                trainable, total, 100 * trainable / total,
            )

            self.optimizer = torch.optim.AdamW(
                [p for p in self.model.parameters() if p.requires_grad],
                lr=self.learning_rate,
            )

        except Exception as exc:
            raise JobError(f"Failed to load model '{self.model_id}': {exc}") from exc

        self._is_loaded = True

    # ------------------------------------------------------------------ #
    # Training                                                             #
    # ------------------------------------------------------------------ #

    def train_one_epoch(self, epoch: int = 1) -> TrainingResult:
        """Run one full pass over ``train.jsonl``.

        Args:
            epoch: Current epoch number (for logging).

        Returns:
            :class:`TrainingResult` with mean loss and step count.

        Raises:
            JobError: If :meth:`load_model` has not been called first.
            JobError: If the dataset is empty or malformed.
        """
        if not self._is_loaded or self.model is None:
            raise JobError(
                "Model not loaded. Call load_model() before train_one_epoch()."
            )

        texts = self._load_dataset()

        self.model.train()
        total_loss = 0.0
        steps = 0

        # Manual batching — no DataLoader needed for Phase 2
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i : i + self.batch_size]

            encoding = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)
            labels = input_ids.clone()

            self.optimizer.zero_grad()
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()
            # Note: optimizer.step() is called by RoundManager AFTER
            # the Hub returns aggregated gradients. We stop here so
            # RoundManager can intercept gradients before the update.

            total_loss += loss.item()
            steps += 1
            logger.debug("Epoch %d step %d loss=%.4f", epoch, steps, loss.item())

        mean_loss = total_loss / steps if steps > 0 else 0.0
        logger.info("Epoch %d complete — mean loss=%.4f over %d steps", epoch, mean_loss, steps)
        return TrainingResult(loss=mean_loss, steps=steps, epoch=epoch)

    # ------------------------------------------------------------------ #
    # Weights access                                                        #
    # ------------------------------------------------------------------ #

    def get_lora_weights(self) -> Dict[str, torch.Tensor]:
        """Return current LoRA parameter values (not gradients) as a state dict.

        Used to populate ``Adapter.weights`` at the end of training.

        Returns:
            ``Dict[str, torch.Tensor]`` — detached CPU copies of all LoRA params.

        Raises:
            JobError: If model is not loaded.
        """
        if self.model is None:
            raise JobError("Model not loaded. Call load_model() first.")

        return {
            k: v.detach().cpu().clone()
            for k, v in self.model.state_dict().items()
            if "lora_" in k
        }

    # ------------------------------------------------------------------ #
    # Helpers                                                               #
    # ------------------------------------------------------------------ #

    def _load_dataset(self) -> List[str]:
        """Read ``train.jsonl`` and format each row as instruction-response text.

        Format: ``"### Instruction:\\n{instruction}\\n### Response:\\n{response}"``

        Returns:
            List of formatted strings.

        Raises:
            JobError: If ``train.jsonl`` is missing or contains invalid JSON.
            JobError: If dataset is empty.
        """
        jsonl_path = self.data_dir / "train.jsonl"
        if not jsonl_path.exists():
            raise JobError(
                f"train.jsonl not found in dataset directory: {self.data_dir}"
            )

        texts: List[str] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise JobError(
                        f"Invalid JSON on line {line_num} of train.jsonl: {exc}"
                    ) from exc

                instruction = row.get("instruction", "")
                response = row.get("response", row.get("output", ""))
                text = f"### Instruction:\n{instruction}\n### Response:\n{response}"
                texts.append(text)

        if not texts:
            raise JobError(
                f"Dataset is empty — train.jsonl at {self.data_dir} has no valid rows."
            )

        return texts

    def _count_params(self):
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return trainable, total
