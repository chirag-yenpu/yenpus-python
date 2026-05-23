"""Generate reusable test payloads for Gate 1 APK validation."""

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .fragment_builder import LoRAFragmentBuilder


class PayloadGenerator:
    """Generate ONNX fragments and test data for mobile APK validation."""

    def __init__(self, seed: int = 42):
        """Initialize generator with fixed seed for reproducibility.

        Args:
            seed: Random seed for reproducible artifact generation
        """
        self.seed = seed
        self._set_seed(seed)

    def _set_seed(self, seed: int) -> None:
        """Set random seeds globally."""
        np.random.seed(seed)
        torch.manual_seed(seed)

    def generate_synthetic_lora_fragment(
        self,
        in_features: int = 768,
        out_features: int = 768,
        rank: int = 4,
        alpha: float = 16.0,
        output_dir: Optional[Path] = None,
    ) -> Dict[str, Path]:
        """Generate a synthetic LoRA fragment without requiring pretrained models.

        Creates a minimal LoRA layer, exports to ONNX, and generates test tensors.

        Args:
            in_features: Input dimension (default 768 for Mistral embedding)
            out_features: Output dimension (must equal in_features for LoRA)
            rank: LoRA rank (default 4)
            alpha: LoRA scaling factor (default 16.0)
            output_dir: Directory to save artifacts (uses temp dir if None)

        Returns:
            Dict with keys: fragment_onnx, activation_input_pt, reference_gradient_pt
        """
        # Reset seed for this call to ensure reproducibility
        self._set_seed(self.seed)

        if output_dir is None:
            output_dir = Path("/tmp/yenpus_payloads")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        builder = LoRAFragmentBuilder(rank=rank, alpha=alpha)

        # Generate synthetic LoRA weights: w_down [in, rank], w_up [rank, out]
        w_down = np.random.randn(in_features, rank).astype(np.float32) * 0.01
        w_up = np.random.randn(rank, out_features).astype(np.float32) * 0.01

        # Export ONNX fragment
        fragment_path = output_dir / "fragment.onnx"
        builder.export_to_onnx(in_features, out_features, w_down, w_up, str(fragment_path))

        # Generate activation input: [batch_size=2, seq_len=128, dim=768]
        activation_input = torch.randn(2, 128, in_features, dtype=torch.float32)
        activation_path = output_dir / "activation_input.pt"
        torch.save(activation_input, activation_path)

        # Generate reference gradient by forward + backward pass
        w_down_t = torch.from_numpy(w_down).requires_grad_(True)
        w_up_t = torch.from_numpy(w_up).requires_grad_(True)
        scale = alpha / rank

        # Forward pass: activation @ w_down @ w_up * scale
        x_flat = activation_input.view(-1, in_features)  # [256, 768]
        intermediate = x_flat @ w_down_t  # [256, 4]
        output = intermediate @ w_up_t  # [256, 768]
        output = output * scale

        # Compute loss and backward
        loss = output.sum()
        loss.backward()

        # Extract gradient w.r.t. w_up (for reference)
        reference_gradient = w_up_t.grad.clone()
        gradient_path = output_dir / "reference_gradient.pt"
        torch.save(reference_gradient, gradient_path)

        return {
            "fragment_onnx": fragment_path,
            "activation_input_pt": activation_path,
            "reference_gradient_pt": gradient_path,
        }

    def generate_mistral_lora_fragment(
        self,
        model_id: str = "mistralai/Mistral-7B-Instruct-v0.1",
        layer_index: int = 0,
        output_dir: Optional[Path] = None,
    ) -> Dict[str, Path]:
        """Generate LoRA fragment from actual Mistral-7B model.

        Args:
            model_id: HuggingFace model ID
            layer_index: Which transformer layer to extract (0-31 for Mistral)
            output_dir: Directory to save artifacts

        Returns:
            Dict with paths to generated artifacts
        """
        if output_dir is None:
            output_dir = Path("/tmp/yenpus_payloads")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load base model
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            device_map="cpu",
        )

        # Apply LoRA
        lora_config = LoraConfig(
            r=4,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.0,
            bias="none",
        )
        model = get_peft_model(model, lora_config)

        # Extract LoRA weights from target layer
        target_layer = model.model.layers[layer_index].self_attn.q_proj
        builder = LoRAFragmentBuilder(rank=4, alpha=16.0)
        w_down, w_up = builder.extract_lora_weights(target_layer.lora_A)

        # Export ONNX
        in_features = model.config.hidden_size
        out_features = model.config.hidden_size
        fragment_path = output_dir / "fragment_mistral.onnx"
        builder.export_to_onnx(in_features, out_features, w_down, w_up, str(fragment_path))

        # Generate test inputs matching Mistral dimensions
        activation_input = torch.randn(2, 128, in_features, dtype=torch.float32)
        activation_path = output_dir / "activation_input_mistral.pt"
        torch.save(activation_input, activation_path)

        # Compute reference gradient
        w_down_t = torch.from_numpy(w_down).requires_grad_(True)
        w_up_t = torch.from_numpy(w_up).requires_grad_(True)
        scale = 16.0 / 4  # alpha / rank

        x_flat = activation_input.view(-1, in_features)
        intermediate = x_flat @ w_down_t
        output = intermediate @ w_up_t * scale
        loss = output.sum()
        loss.backward()

        reference_gradient = w_up_t.grad.clone()
        gradient_path = output_dir / "reference_gradient_mistral.pt"
        torch.save(reference_gradient, gradient_path)

        # Save metadata
        metadata = {
            "model_id": model_id,
            "layer_index": layer_index,
            "in_features": in_features,
            "out_features": out_features,
            "rank": 4,
            "alpha": 16.0,
        }
        metadata_path = output_dir / "metadata_mistral.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        return {
            "fragment_onnx": fragment_path,
            "activation_input_pt": activation_path,
            "reference_gradient_pt": gradient_path,
            "metadata": metadata_path,
        }

    def verify_artifacts(self, artifacts: Dict[str, Path]) -> bool:
        """Verify generated artifacts are valid and loadable.

        Args:
            artifacts: Dict from generate_*_fragment methods

        Returns:
            True if all artifacts are valid
        """
        try:
            import onnx
            import onnxruntime

            # Verify ONNX
            onnx_path = artifacts["fragment_onnx"]
            model = onnx.load(onnx_path)
            onnx.checker.check_model(model)
            _ = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

            # Verify tensors
            activation = torch.load(artifacts["activation_input_pt"])
            gradient = torch.load(artifacts["reference_gradient_pt"])

            assert activation.ndim >= 2, "activation_input should be 2D or higher"
            assert gradient.ndim == 2, "reference_gradient should be 2D"

            return True
        except Exception as e:
            print(f"Artifact verification failed: {e}")
            return False
