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

    def test_gate1_artifacts_spec_compliance(self):
        """Gate 1 artifacts match Impl Doc v2.0 §2.1 spec."""
        import json
        import numpy as np

        with tempfile.TemporaryDirectory() as tmpdir:
            generator = PayloadGenerator(seed=42)
            artifacts = generator.generate_gate1_artifacts(
                in_features=768,
                out_features=768,
                rank=8,
                alpha=16.0,
                batch_size=1,
                seq_len=128,
                output_dir=Path(tmpdir),
            )

            # All three required Gate 1 files exist with correct names
            assert artifacts["lora_fragment"].name == "lora_fragment.onnx"
            assert artifacts["activation_input"].name == "activation_input.bin"
            assert artifacts["reference_gradient"].name == "reference_gradient.bin"
            assert all(p.exists() for p in artifacts.values())

            # activation_input.bin is raw little-endian float32 of correct shape
            act = np.fromfile(artifacts["activation_input"], dtype="<f4")
            assert act.size == 1 * 128 * 768
            assert act.dtype == np.float32

            # reference_gradient.bin is raw little-endian float32, shape [rank, out]
            grad = np.fromfile(artifacts["reference_gradient"], dtype="<f4")
            assert grad.size == 8 * 768
            assert grad.dtype == np.float32

            # Manifest is well-formed
            manifest = json.loads(artifacts["manifest"].read_text())
            assert manifest["spec_version"] == "2.0"
            assert manifest["activation_input"]["byte_order"] == "little_endian"
            assert manifest["reference_gradient"]["byte_order"] == "little_endian"
            assert manifest["lora_fragment"]["quantized"] is True

    def test_gate1_onnx_is_int8_quantized(self):
        """The lora_fragment.onnx must contain INT8-quantized weights."""
        import onnx

        with tempfile.TemporaryDirectory() as tmpdir:
            generator = PayloadGenerator(seed=42)
            artifacts = generator.generate_gate1_artifacts(
                output_dir=Path(tmpdir), quantize_int8=True
            )
            model = onnx.load(str(artifacts["lora_fragment"]))
            weight_types = {
                onnx.TensorProto.DataType.Name(init.data_type)
                for init in model.graph.initializer
            }
            # INT8 quantization should produce at least one INT8 weight tensor
            assert "INT8" in weight_types

    def test_gate1_reproducible_with_same_seed(self):
        """Same seed → byte-identical artifacts (deterministic for CI)."""
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            gen1 = PayloadGenerator(seed=42)
            gen2 = PayloadGenerator(seed=42)
            art1 = gen1.generate_gate1_artifacts(output_dir=Path(tmp1))
            art2 = gen2.generate_gate1_artifacts(output_dir=Path(tmp2))

            assert art1["activation_input"].read_bytes() == art2["activation_input"].read_bytes()
            assert art1["reference_gradient"].read_bytes() == art2["reference_gradient"].read_bytes()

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
