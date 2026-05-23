"""Model configurations and metadata."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfig:
    """Configuration for a pre-trained model."""

    name: str
    hf_id: str
    default_lora_rank: int
    default_lora_alpha: int
    default_target_modules: List[str]
    max_batch_size: int = 1
    recommended_rounds: int = 10
    description: str = ""

    def __post_init__(self):
        if self.default_lora_rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {self.default_lora_rank}")
        if self.default_lora_alpha <= 0:
            raise ValueError(f"LoRA alpha must be > 0, got {self.default_lora_alpha}")
        if not self.default_target_modules:
            raise ValueError("Must specify at least one target module")


# Pre-configured models
MISTRAL_7B_INSTRUCT = ModelConfig(
    name="mistral-7b-instruct",
    hf_id="mistralai/Mistral-7B-Instruct-v0.2",
    default_lora_rank=8,
    default_lora_alpha=16,
    default_target_modules=["q_proj", "v_proj"],
    max_batch_size=4,
    recommended_rounds=10,
    description="Mistral-7B instruction-tuned model",
)

LLAMA_3_2_1B = ModelConfig(
    name="llama-3.2-1b",
    hf_id="meta-llama/Llama-3.2-1B",
    default_lora_rank=4,
    default_lora_alpha=16,
    default_target_modules=["q_proj", "v_proj"],
    max_batch_size=8,
    recommended_rounds=10,
    description="Llama 3.2 1B model — fast training",
)

LLAMA_3_2_3B = ModelConfig(
    name="llama-3.2-3b",
    hf_id="meta-llama/Llama-3.2-3B",
    default_lora_rank=8,
    default_lora_alpha=16,
    default_target_modules=["q_proj", "v_proj"],
    max_batch_size=4,
    recommended_rounds=10,
    description="Llama 3.2 3B model — Tier A devices only",
)

PHI_3_MINI = ModelConfig(
    name="phi-3-mini",
    hf_id="microsoft/Phi-3-mini-4k-instruct",
    default_lora_rank=4,
    default_lora_alpha=16,
    default_target_modules=["q_proj", "v_proj"],
    max_batch_size=8,
    recommended_rounds=10,
    description="Microsoft Phi-3 Mini model",
)

# Model registry mapping name -> config
MODEL_REGISTRY = {
    "mistral-7b-instruct": MISTRAL_7B_INSTRUCT,
    "llama-3.2-1b": LLAMA_3_2_1B,
    "llama-3.2-3b": LLAMA_3_2_3B,
    "phi-3-mini": PHI_3_MINI,
}


def get_model_config(model_name: str) -> ModelConfig:
    """Get configuration for a model by name.

    Args:
        model_name: Model name (e.g., 'mistral-7b-instruct')

    Returns:
        ModelConfig for the model

    Raises:
        ValueError: If model not found in registry
    """
    if model_name not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Model '{model_name}' not found. Available models: {available}"
        )
    return MODEL_REGISTRY[model_name]
