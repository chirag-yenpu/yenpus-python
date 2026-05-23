"""Model registry and configurations."""

from yenpus.models.config import (
    LLAMA_3_2_1B,
    LLAMA_3_2_3B,
    MISTRAL_7B_INSTRUCT,
    PHI_3_MINI,
    ModelConfig,
    get_model_config,
)

__all__ = [
    "ModelConfig",
    "MISTRAL_7B_INSTRUCT",
    "LLAMA_3_2_1B",
    "LLAMA_3_2_3B",
    "PHI_3_MINI",
    "get_model_config",
]
