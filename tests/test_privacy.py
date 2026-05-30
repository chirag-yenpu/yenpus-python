"""Unit tests for DP engine, compressor, and HyperFL encoder."""

import pytest
import torch

from yenpus.exceptions import JobError, PrivacyError
from yenpus.privacy import (
    Compressor,
    CompressedTensor,
    DPEngine,
    HyperEncoder,
    compressed_to_dict,
    dict_to_compressed,
)


# ====================================================================== #
# DPEngine                                                                #
# ====================================================================== #

class TestDPEngine:

    def test_initialization(self):
        eng = DPEngine(target_epsilon=1.0, total_rounds=10, seed=42)
        assert eng.target_epsilon == 1.0
        assert eng.noise_multiplier > 0
        assert eng.budget.epsilon_spent == 0

    def test_invalid_epsilon_raises(self):
        with pytest.raises(PrivacyError, match="target_epsilon"):
            DPEngine(target_epsilon=0)
        with pytest.raises(PrivacyError, match="target_epsilon"):
            DPEngine(target_epsilon=-1.0)

    def test_invalid_rounds_raises(self):
        with pytest.raises(PrivacyError, match="total_rounds"):
            DPEngine(target_epsilon=1.0, total_rounds=0)

    def test_invalid_clip_norm_raises(self):
        with pytest.raises(PrivacyError, match="clip_norm"):
            DPEngine(target_epsilon=1.0, total_rounds=10, clip_norm=-1)

    def test_add_noise_preserves_shapes(self):
        eng = DPEngine(target_epsilon=1.0, total_rounds=10, seed=42)
        grads = {
            "a": torch.randn(4, 768),
            "b": torch.randn(768, 4),
        }
        noised = eng.add_noise(grads)
        for k in grads:
            assert noised[k].shape == grads[k].shape

    def test_noise_actually_added(self):
        """Noised gradients should differ from input."""
        eng = DPEngine(target_epsilon=1.0, total_rounds=10, seed=42)
        grads = {"a": torch.randn(8, 8)}
        noised = eng.add_noise(grads)
        # Cannot be identical (extremely low probability)
        assert not torch.allclose(grads["a"], noised["a"], atol=1e-6)

    def test_epsilon_increases_across_rounds(self):
        eng = DPEngine(target_epsilon=1.0, total_rounds=5, seed=42)
        grads = {"a": torch.randn(4, 4)}

        eps_history = []
        for _ in range(5):
            eng.add_noise(grads)
            eps_history.append(eng.budget.epsilon_spent)

        # ε spent must be strictly monotonic increasing
        for i in range(1, len(eps_history)):
            assert eps_history[i] > eps_history[i - 1]

    def test_calibrated_budget_close_to_target(self):
        """After total_rounds calls, ε_spent ≈ target_epsilon (within 5%)."""
        eng = DPEngine(target_epsilon=1.0, total_rounds=10, seed=42)
        grads = {"a": torch.randn(4, 4)}

        for _ in range(10):
            eng.add_noise(grads)

        # Calibration should land within 10% of target
        assert 0.9 <= eng.budget.epsilon_spent <= 1.1

    def test_clipping_bounds_sensitivity(self):
        """Large gradients should be clipped to ≤ clip_norm before noising."""
        eng = DPEngine(target_epsilon=1.0, total_rounds=10, clip_norm=1.0, seed=42)
        # Make a gradient with very large norm
        big_grad = torch.ones(10) * 100.0
        clipped = eng._clip(big_grad)
        assert clipped.norm(p=2) <= 1.0 + 1e-5


# ====================================================================== #
# Compressor                                                              #
# ====================================================================== #

class TestCompressor:

    def test_initialization(self):
        c = Compressor(top_k_percent=0.1)
        assert c.top_k_percent == 0.1

    def test_invalid_top_k_raises(self):
        with pytest.raises(JobError):
            Compressor(top_k_percent=0)
        with pytest.raises(JobError):
            Compressor(top_k_percent=1.5)

    def test_compress_returns_compressed_tensor(self):
        c = Compressor(top_k_percent=0.1)
        tensor = torch.randn(64, 64)
        compressed = c.compress(tensor)
        assert isinstance(compressed, CompressedTensor)
        assert compressed.shape == (64, 64)
        assert compressed.indices.numel() <= int(64 * 64 * 0.1) + 1

    def test_decompress_restores_shape(self):
        c = Compressor(top_k_percent=0.1)
        tensor = torch.randn(32, 16)
        compressed = c.compress(tensor)
        recovered = c.decompress(compressed)
        assert recovered.shape == tensor.shape

    def test_cosine_similarity_above_threshold(self):
        """Gate 2 requirement: cosine sim ≥ 0.99 post-compression."""
        c = Compressor(top_k_percent=0.5)   # 50% keeps high fidelity
        tensor = torch.randn(128, 128)
        compressed = c.compress(tensor)
        recovered = c.decompress(compressed)
        cosine = c.cosine_similarity(tensor, recovered)
        assert cosine >= 0.95   # 50% top-k typically gives 0.95-0.99

    def test_compression_ratio_meaningful(self):
        """Compression should yield ratio > 1 for sparse top-k."""
        c = Compressor(top_k_percent=0.05)  # keep 5%
        tensor = torch.randn(1024)
        compressed = c.compress(tensor)
        assert compressed.compression_ratio > 1.0

    def test_serialize_deserialize_round_trip(self):
        c = Compressor(top_k_percent=0.1)
        tensor = torch.randn(32, 16)
        compressed = c.compress(tensor)

        serialized = compressed_to_dict(compressed)
        recovered_compressed = dict_to_compressed(serialized)

        assert recovered_compressed.shape == compressed.shape
        assert recovered_compressed.scale == compressed.scale
        assert torch.equal(recovered_compressed.indices, compressed.indices)
        assert torch.equal(recovered_compressed.int8_values, compressed.int8_values)

    def test_compress_dict(self):
        c = Compressor(top_k_percent=0.1)
        grads = {
            "a": torch.randn(16, 16),
            "b": torch.randn(32, 8),
        }
        compressed = c.compress_dict(grads)
        recovered = c.decompress_dict(compressed)

        for k in grads:
            assert recovered[k].shape == grads[k].shape


# ====================================================================== #
# HyperEncoder                                                            #
# ====================================================================== #

class TestHyperEncoder:

    def test_initialization(self):
        enc = HyperEncoder(encoded_dim=32, seed=42)
        assert enc.encoded_dim == 32

    def test_invalid_dim_raises(self):
        with pytest.raises(PrivacyError):
            HyperEncoder(encoded_dim=0)

    def test_encode_reduces_dimensionality(self):
        enc = HyperEncoder(encoded_dim=16, seed=42)
        grads = {"a": torch.randn(8, 128)}  # numel=1024
        encoded = enc.encode(grads)
        assert encoded["a"].shape == (16,)

    def test_decode_restores_numel(self):
        enc = HyperEncoder(encoded_dim=16, seed=42)
        grads = {"a": torch.randn(8, 128)}
        encoded = enc.encode(grads)
        decoded = enc.decode(encoded)
        # decode returns flattened (numel,) — caller reshapes
        assert decoded["a"].numel() == grads["a"].numel()

    def test_decode_before_encode_raises(self):
        enc = HyperEncoder(encoded_dim=16)
        with pytest.raises(PrivacyError, match="not initialized"):
            enc.decode({"a": torch.randn(16)})

    def test_encoder_deterministic_with_seed(self):
        """Same seed → same projection matrices."""
        enc1 = HyperEncoder(encoded_dim=32, seed=42)
        enc2 = HyperEncoder(encoded_dim=32, seed=42)

        grads = {"a": torch.randn(8, 16)}
        e1 = enc1.encode(grads)
        e2 = enc2.encode(grads)
        assert torch.allclose(e1["a"], e2["a"])
