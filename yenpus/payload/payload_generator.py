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

    def generate_gate1_v2_artifacts(
        self,
        in_features: int = 768,
        out_features: int = 768,
        rank: int = 8,
        alpha: float = 16.0,
        batch_size: int = 1,
        seq_len: int = 128,
        output_dir: Optional[Path] = None,
        quantize_int8: bool = True,
    ) -> Dict[str, Path]:
        """Generate the 6-file Gate 1 v2 schema for APK validation.

        Emits the schema requested by the Hub team:
          - lora_fragment.onnx     (graph only, weights external)
          - a_weight.bin           (LoRA A matrix, raw little-endian float32)
          - b_weight.bin           (LoRA B matrix, raw little-endian float32)
          - activation_input.bin   (forward-pass input, raw LE float32)
          - upstream_grad.bin      (dL/doutput, raw LE float32)
          - reference_gradient.bin (ground-truth dL/dB from PyTorch autograd)
          - manifest.json          (shapes, dtypes, set_id for integrity check)

        Args:
            in_features:  Hidden dimension (default 768; use 4096 for Mistral-7B).
            out_features: Output dimension (typically = in_features).
            rank:         LoRA rank (default 8, matches Mistral SDK default).
            alpha:        LoRA alpha scaling.
            batch_size:   Batch size for the activation input.
            seq_len:      Sequence length for the activation input.
            output_dir:   Where to write files (default ./app/src/main/assets/).
            quantize_int8: Whether to INT8-quantize the ONNX (default True).

        Returns:
            Dict mapping name → Path for all 7 files (6 artifacts + manifest).

        Notes:
            - All 6 artifact files share a set_id in the manifest so the APK
              can verify they came from the same generator run.
            - reference_gradient is dL/dB computed via PyTorch autograd, using
              the same upstream_grad values written to disk.
        """
        import hashlib
        import uuid

        self._set_seed(self.seed)

        if output_dir is None:
            output_dir = Path("./app/src/main/assets/")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        builder = LoRAFragmentBuilder(rank=rank, alpha=alpha)
        scale = alpha / rank

        # ── LoRA weights ─────────────────────────────────────────────────
        a_weight = (
            np.random.randn(in_features, rank).astype(np.float32) * 0.02
        )
        b_weight = (
            np.random.randn(rank, out_features).astype(np.float32) * 0.02
        )

        # ── ONNX graph (weights baked in — APK can also pass externally) ─
        fp32_path = output_dir / "lora_fragment_fp32.onnx"
        fragment_path = output_dir / "lora_fragment.onnx"
        builder.export_to_onnx(
            in_features, out_features, a_weight, b_weight, str(fp32_path)
        )
        if quantize_int8:
            try:
                from onnxruntime.quantization import QuantType, quantize_dynamic
                quantize_dynamic(
                    model_input=str(fp32_path),
                    model_output=str(fragment_path),
                    weight_type=QuantType.QInt8,
                )
                fp32_path.unlink()
            except Exception as exc:
                import warnings
                warnings.warn(f"INT8 quant failed ({exc}), falling back to fp32.",
                              RuntimeWarning)
                fp32_path.rename(fragment_path)
        else:
            fp32_path.rename(fragment_path)

        # ── Weight files (separate, per Hub team schema) ─────────────────
        a_path = output_dir / "a_weight.bin"
        b_path = output_dir / "b_weight.bin"
        a_weight.astype("<f4").tofile(a_path)
        b_weight.astype("<f4").tofile(b_path)

        # ── Activation input ─────────────────────────────────────────────
        activation = np.random.randn(
            batch_size, seq_len, in_features
        ).astype(np.float32)
        act_path = output_dir / "activation_input.bin"
        activation.astype("<f4").tofile(act_path)

        # ── Upstream gradient (dL/doutput) ───────────────────────────────
        # For Gate 1 v2, we generate a real upstream gradient (not ones_like).
        # This simulates the gradient arriving from the layer AFTER the LoRA
        # fragment in a full training run.
        upstream_grad = np.random.randn(
            batch_size * seq_len, out_features
        ).astype(np.float32) * 0.05
        upstream_path = output_dir / "upstream_grad.bin"
        upstream_grad.astype("<f4").tofile(upstream_path)

        # ── Reference gradient via PyTorch autograd ──────────────────────
        # Compute dL/dB given: activation, a_weight, b_weight, upstream_grad
        # Forward:  intermediate = x @ A
        #           output       = intermediate @ B * scale
        # Backward: dL/dB = intermediate.T @ upstream_grad * scale
        x = torch.from_numpy(activation.reshape(-1, in_features))
        A = torch.from_numpy(a_weight).clone().requires_grad_(True)
        B = torch.from_numpy(b_weight).clone().requires_grad_(True)
        upstream = torch.from_numpy(upstream_grad)

        intermediate = x @ A
        output = (intermediate @ B) * scale
        # Backprop the upstream gradient
        output.backward(upstream)
        reference_dB = B.grad.detach().numpy().astype("<f4")
        ref_path = output_dir / "reference_gradient.bin"
        reference_dB.tofile(ref_path)

        # ── set_id for integrity check across matched set ────────────────
        set_id = uuid.uuid4().hex[:16]

        def _hash(p):
            return hashlib.sha256(p.read_bytes()).hexdigest()[:16]

        # ── Manifest ─────────────────────────────────────────────────────
        manifest = {
            "spec_version": "gate1-v2",
            "set_id": set_id,
            "generator": {
                "type": "synthetic",
                "seed": self.seed,
                "created_at_iso": None,
            },
            "lora_fragment": {
                "file": "lora_fragment.onnx",
                "in_features": in_features,
                "out_features": out_features,
                "rank": rank,
                "alpha": alpha,
                "scale": scale,
                "quantized": quantize_int8,
                "sha256_prefix": _hash(fragment_path),
            },
            "a_weight": {
                "file": "a_weight.bin",
                "dtype": "float32",
                "byte_order": "little_endian",
                "shape": [in_features, rank],
                "size_bytes": a_weight.nbytes,
                "sha256_prefix": _hash(a_path),
            },
            "b_weight": {
                "file": "b_weight.bin",
                "dtype": "float32",
                "byte_order": "little_endian",
                "shape": [rank, out_features],
                "size_bytes": b_weight.nbytes,
                "sha256_prefix": _hash(b_path),
            },
            "activation_input": {
                "file": "activation_input.bin",
                "dtype": "float32",
                "byte_order": "little_endian",
                "shape": [batch_size, seq_len, in_features],
                "size_bytes": activation.nbytes,
                "sha256_prefix": _hash(act_path),
            },
            "upstream_grad": {
                "file": "upstream_grad.bin",
                "dtype": "float32",
                "byte_order": "little_endian",
                "shape": [batch_size * seq_len, out_features],
                "size_bytes": upstream_grad.nbytes,
                "sha256_prefix": _hash(upstream_path),
            },
            "reference_gradient": {
                "file": "reference_gradient.bin",
                "dtype": "float32",
                "byte_order": "little_endian",
                "shape": list(reference_dB.shape),
                "size_bytes": reference_dB.nbytes,
                "target_tensor": "b_weight",
                "sha256_prefix": _hash(ref_path),
            },
            "tolerance": {
                "cosine_similarity_min": 0.999,
                "max_abs_error": 1e-3,
            },
        }
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2))

        return {
            "lora_fragment": fragment_path,
            "a_weight": a_path,
            "b_weight": b_path,
            "activation_input": act_path,
            "upstream_grad": upstream_path,
            "reference_gradient": ref_path,
            "manifest": manifest_path,
        }

    def generate_gate1_artifacts(
        self,
        in_features: int = 768,
        out_features: int = 768,
        rank: int = 8,
        alpha: float = 16.0,
        batch_size: int = 1,
        seq_len: int = 128,
        output_dir: Optional[Path] = None,
        quantize_int8: bool = True,
    ) -> Dict[str, Path]:
        """Generate Gate 1 APK validation artifacts per Impl Doc v2.0 §2.1.

        Produces three files in the Android APK assets format::

            lora_fragment.onnx       — single linear layer with LoRA adapter
                                       (INT8 dynamic-quantized when quantize_int8=True)
            activation_input.bin     — raw little-endian float32 activations
            reference_gradient.bin   — raw little-endian float32 reference gradient

        Args:
            in_features: Hidden dimension (default 768).
            out_features: Output dimension (default 768).
            rank: LoRA rank (default 8 — matches Mistral-7B config).
            alpha: LoRA alpha scaling factor (default 16.0).
            batch_size: Batch size for activation input (default 1).
            seq_len: Sequence length for activation input (default 128).
            output_dir: Target directory (default ``./app/src/main/assets/``).
            quantize_int8: Whether to apply ONNX dynamic INT8 quantization
                           (default True per spec).

        Returns:
            Dict with keys: ``lora_fragment``, ``activation_input``, ``reference_gradient``.

        Notes:
            - All ``.bin`` files are raw little-endian float32 — readable from
              Android with ``ByteBuffer.order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()``.
            - INT8 quantization uses ``onnxruntime.quantization.quantize_dynamic``
              which targets MatMul ops, reducing file size ~4x.
            - Reference gradient is ``d(sum(output))/d(W_up)`` computed via PyTorch
              autograd — the APK's backward pass must match this within tolerance.
        """
        # Reset RNG for reproducibility
        self._set_seed(self.seed)

        if output_dir is None:
            output_dir = Path("./app/src/main/assets/")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        builder = LoRAFragmentBuilder(rank=rank, alpha=alpha)

        # LoRA weights — match Mistral init (B = zeros initially is what PEFT does;
        # but for a *test artifact* we want non-trivial values so the gradient is
        # not all-zero — use small random init like Kaiming-style normal scaled down).
        w_down = np.random.randn(in_features, rank).astype(np.float32) * 0.02
        w_up = np.random.randn(rank, out_features).astype(np.float32) * 0.02

        # 1. Build float32 ONNX
        fp32_path = output_dir / "lora_fragment_fp32.onnx"
        builder.export_to_onnx(in_features, out_features, w_down, w_up, str(fp32_path))

        # 2. INT8-quantize (per spec: "INT8 quantised")
        fragment_path = output_dir / "lora_fragment.onnx"
        if quantize_int8:
            try:
                from onnxruntime.quantization import QuantType, quantize_dynamic

                quantize_dynamic(
                    model_input=str(fp32_path),
                    model_output=str(fragment_path),
                    weight_type=QuantType.QInt8,
                )
                # Remove intermediate fp32 file to keep assets clean
                fp32_path.unlink()
            except Exception as exc:
                # Fall back to fp32 if quantization fails, but warn
                import warnings
                warnings.warn(
                    f"INT8 quantization failed ({exc}); falling back to fp32. "
                    f"APK Gate 1 expects INT8 — investigate before shipping.",
                    RuntimeWarning,
                )
                fp32_path.rename(fragment_path)
        else:
            fp32_path.rename(fragment_path)

        # 3. Generate activation input — [batch, seq, hidden]
        activation = np.random.randn(batch_size, seq_len, in_features).astype(np.float32)
        activation_path = output_dir / "activation_input.bin"
        # Raw little-endian float32 — np.tofile is native byte order on most platforms.
        # On macOS/Linux/Android (ARM/x86) this is little-endian.
        activation.astype("<f4").tofile(activation_path)

        # 4. Compute reference gradient via PyTorch autograd
        x = torch.from_numpy(activation.reshape(-1, in_features))   # [B*S, hidden]
        w_down_t = torch.from_numpy(w_down).clone().requires_grad_(True)
        w_up_t = torch.from_numpy(w_up).clone().requires_grad_(True)
        scale = alpha / rank

        # Forward: y = x @ W_down @ W_up * scale
        intermediate = x @ w_down_t
        output = (intermediate @ w_up_t) * scale

        # Loss: sum(output) — simplest scalar that gives a deterministic gradient
        loss = output.sum()
        loss.backward()

        # Reference gradient w.r.t. w_up (most useful — measures contribution of
        # the LoRA up-projection, which is the "trainable" matrix in adapter terms)
        reference_gradient = w_up_t.grad.detach().numpy().astype("<f4")
        gradient_path = output_dir / "reference_gradient.bin"
        reference_gradient.tofile(gradient_path)

        # 5. Write a small JSON manifest so the APK can validate shapes/dtypes
        manifest = {
            "spec_version": "2.0",
            "lora_fragment": {
                "file": "lora_fragment.onnx",
                "in_features": in_features,
                "out_features": out_features,
                "rank": rank,
                "alpha": alpha,
                "scale": scale,
                "quantized": quantize_int8,
            },
            "activation_input": {
                "file": "activation_input.bin",
                "dtype": "float32",
                "byte_order": "little_endian",
                "shape": [batch_size, seq_len, in_features],
                "size_bytes": activation.nbytes,
            },
            "reference_gradient": {
                "file": "reference_gradient.bin",
                "dtype": "float32",
                "byte_order": "little_endian",
                "shape": list(reference_gradient.shape),
                "size_bytes": reference_gradient.nbytes,
                "target_tensor": "w_up",
            },
            "seed": self.seed,
        }
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2))

        return {
            "lora_fragment": fragment_path,
            "activation_input": activation_path,
            "reference_gradient": gradient_path,
            "manifest": manifest_path,
        }

    def verify_artifacts(self, artifacts: Dict[str, Path]) -> bool:
        """Verify generated artifacts are valid and loadable.

        Supports both the legacy ``.pt`` format and the Gate 1 ``.bin`` format.

        Args:
            artifacts: Dict from any of the generate_* methods.

        Returns:
            True if all artifacts are valid.
        """
        try:
            import onnx
            import onnxruntime

            # Resolve the ONNX path under either naming scheme
            onnx_path = artifacts.get("fragment_onnx") or artifacts.get("lora_fragment")
            if onnx_path is None:
                print("Artifact dict has no ONNX fragment key.")
                return False

            model = onnx.load(str(onnx_path))
            onnx.checker.check_model(model)
            _ = onnxruntime.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )

            # Gate 1 path — raw little-endian .bin
            if "activation_input" in artifacts:
                activation_bytes = Path(artifacts["activation_input"]).read_bytes()
                gradient_bytes = Path(artifacts["reference_gradient"]).read_bytes()
                assert len(activation_bytes) % 4 == 0, "activation must be float32-aligned"
                assert len(gradient_bytes) % 4 == 0, "gradient must be float32-aligned"
                # Sanity check: shapes match manifest
                if "manifest" in artifacts:
                    manifest = json.loads(Path(artifacts["manifest"]).read_text())
                    expected_act_bytes = manifest["activation_input"]["size_bytes"]
                    expected_grad_bytes = manifest["reference_gradient"]["size_bytes"]
                    assert len(activation_bytes) == expected_act_bytes, (
                        f"activation_input size mismatch: "
                        f"got {len(activation_bytes)}, expected {expected_act_bytes}"
                    )
                    assert len(gradient_bytes) == expected_grad_bytes, (
                        f"reference_gradient size mismatch: "
                        f"got {len(gradient_bytes)}, expected {expected_grad_bytes}"
                    )
                return True

            # Legacy .pt path
            activation = torch.load(artifacts["activation_input_pt"])
            gradient = torch.load(artifacts["reference_gradient_pt"])
            assert activation.ndim >= 2, "activation_input should be 2D or higher"
            assert gradient.ndim == 2, "reference_gradient should be 2D"
            return True
        except Exception as e:
            print(f"Artifact verification failed: {e}")
            return False
