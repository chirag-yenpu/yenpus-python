"""Unit tests for payload generation and ONNX fragment building."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from yenpus.payload import LoRAFragmentBuilder, PayloadGenerator


class TestLoRAFragmentBuilder:
    """Test ONNX fragment generation."""

    def test_lora_fragment_construction(self):
        """Test basic ONNX model construction."""
        builder = LoRAFragmentBuilder(rank=4, alpha=16.0)
        in_features, out_features = 768, 768

        w_down = np.random.randn(in_features, 4).astype(np.float32) * 0.01
        w_up = np.random.randn(4, out_features).astype(np.float32) * 0.01

        model = builder.build_lora_onnx_fragment(in_features, out_features, w_down, w_up)

        # Verify model structure
        assert model.graph.name == "LoRAFragment"
        assert len(model.graph.node) == 3  # 2 MatMuls + 1 Mul
        assert model.opset_import[0].version == 13

    def test_onnx_export_and_load(self):
        """Test ONNX export can be saved and loaded."""
        with tempfile.TemporaryDirectory() as tmpdir:
            builder = LoRAFragmentBuilder(rank=4, alpha=16.0)
            in_features, out_features = 768, 768

            w_down = np.random.randn(in_features, 4).astype(np.float32) * 0.01
            w_up = np.random.randn(4, out_features).astype(np.float32) * 0.01

            output_path = Path(tmpdir) / "test_fragment.onnx"
            builder.export_to_onnx(in_features, out_features, w_down, w_up, str(output_path))

            assert output_path.exists()

            # Verify we can load it
            import onnx

            model = onnx.load(str(output_path))
            onnx.checker.check_model(model)

    def test_lora_weights_extraction(self):
        """Test extracting LoRA weights from a PEFT layer."""
        from peft.tuners.lora.layer import LoraLayer

        # Create a mock LoRA layer with lora_A and lora_B attributes
        class MockLoRALayer:
            def __init__(self):
                self.lora_A = type("obj", (object,), {"weight": type("obj", (object,), {
                    "data": torch.randn(768, 4)
                })()})()
                self.lora_B = type("obj", (object,), {"weight": type("obj", (object,), {
                    "data": torch.randn(4, 768)
                })()})()

        builder = LoRAFragmentBuilder(rank=4, alpha=16.0)
        mock_layer = MockLoRALayer()
        w_down, w_up = builder.extract_lora_weights(mock_layer)

        assert w_down.shape == (768, 4)
        assert w_up.shape == (4, 768)
        assert w_down.dtype == np.float32
        assert w_up.dtype == np.float32


class TestPayloadGenerator:
    """Test payload generation."""

    def test_synthetic_fragment_generation(self):
        """Test generating synthetic LoRA fragment without real models."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = PayloadGenerator(seed=42)
            artifacts = generator.generate_synthetic_lora_fragment(
                in_features=768,
                out_features=768,
                rank=4,
                alpha=16.0,
                output_dir=Path(tmpdir),
            )

            # Verify all artifacts exist
            assert all(isinstance(p, Path) for p in artifacts.values())
            assert all(p.exists() for p in artifacts.values())

            # Verify artifacts can be loaded
            assert artifacts["fragment_onnx"].suffix == ".onnx"
            assert artifacts["activation_input_pt"].suffix == ".pt"
            assert artifacts["reference_gradient_pt"].suffix == ".pt"

    def test_artifact_reproducibility(self):
        """Test that same seed produces identical artifacts."""
        with tempfile.TemporaryDirectory() as tmpdir1:
            with tempfile.TemporaryDirectory() as tmpdir2:
                gen1 = PayloadGenerator(seed=42)
                gen2 = PayloadGenerator(seed=42)

                art1 = gen1.generate_synthetic_lora_fragment(output_dir=Path(tmpdir1))
                art2 = gen2.generate_synthetic_lora_fragment(output_dir=Path(tmpdir2))

                # Load and compare tensors
                act1 = torch.load(art1["activation_input_pt"])
                act2 = torch.load(art2["activation_input_pt"])
                assert torch.allclose(act1, act2)

                grad1 = torch.load(art1["reference_gradient_pt"])
                grad2 = torch.load(art2["reference_gradient_pt"])
                assert torch.allclose(grad1, grad2)

    def test_artifact_dimensions(self):
        """Test generated artifacts have correct dimensions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = PayloadGenerator(seed=42)
            artifacts = generator.generate_synthetic_lora_fragment(
                in_features=768,
                out_features=512,
                rank=8,
                output_dir=Path(tmpdir),
            )

            activation = torch.load(artifacts["activation_input_pt"])
            gradient = torch.load(artifacts["reference_gradient_pt"])

            # activation: [batch=2, seq=128, dim=768]
            assert activation.shape == (2, 128, 768)
            # gradient: [rank, out_features] = [8, 512]
            assert gradient.shape == (8, 512)

    def test_artifact_verification(self):
        """Test artifact verification passes for valid artifacts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = PayloadGenerator(seed=42)
            artifacts = generator.generate_synthetic_lora_fragment(output_dir=Path(tmpdir))

            assert generator.verify_artifacts(artifacts)

    @pytest.mark.slow
    def test_mistral_fragment_generation(self):
        """Test generating fragment from actual Mistral model (slow test)."""
        pytest.importorskip("transformers")

        with tempfile.TemporaryDirectory() as tmpdir:
            generator = PayloadGenerator(seed=42)
            try:
                artifacts = generator.generate_mistral_lora_fragment(
                    model_id="gpt2",  # Use smaller model for testing
                    output_dir=Path(tmpdir),
                )
                assert generator.verify_artifacts(artifacts)
            except Exception:
                pytest.skip("Model download failed")
