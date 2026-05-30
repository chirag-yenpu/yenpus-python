"""Unit tests for LocalTrainer and GradientExtractor."""

import pytest
import torch
from pathlib import Path

from yenpus.trainer import GradientExtractor, LocalTrainer, TrainingResult
from yenpus.exceptions import JobError


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """Minimal JSONL dataset directory (module-scoped — shared across tests)."""
    d = tmp_path_factory.mktemp("data")
    (d / "train.jsonl").write_text(
        '{"instruction": "What is 2+2?", "response": "4"}\n'
        '{"instruction": "What color is the sky?", "response": "Blue"}\n'
        '{"instruction": "Hello", "response": "Hi there"}\n'
    )
    return str(d)


@pytest.fixture(scope="module")
def loaded_trainer(data_dir):
    """A LocalTrainer with distilgpt2 already loaded (expensive — shared)."""
    trainer = LocalTrainer(
        model_id="distilgpt2",
        data_dir=data_dir,
        rank=4,
        alpha=8.0,
        target_modules=["c_attn"],
        seed=42,
        batch_size=2,
    )
    trainer.load_model()
    return trainer


# ------------------------------------------------------------------ #
# LocalTrainer tests                                                    #
# ------------------------------------------------------------------ #

class TestLocalTrainer:

    def test_load_model_sets_model_and_tokenizer(self, loaded_trainer):
        assert loaded_trainer.model is not None
        assert loaded_trainer.tokenizer is not None
        assert loaded_trainer.optimizer is not None

    def test_load_model_is_idempotent(self, data_dir):
        trainer = LocalTrainer(model_id="distilgpt2", data_dir=data_dir, rank=4)
        trainer.load_model()
        first_id = id(trainer.model)
        trainer.load_model()  # second call should be a no-op
        assert id(trainer.model) == first_id

    def test_train_one_epoch_returns_training_result(self, loaded_trainer):
        result = loaded_trainer.train_one_epoch(epoch=1)
        assert isinstance(result, TrainingResult)
        assert result.loss > 0
        assert result.steps > 0
        assert result.epoch == 1

    def test_train_one_epoch_without_load_raises(self, data_dir):
        trainer = LocalTrainer(model_id="distilgpt2", data_dir=data_dir)
        with pytest.raises(JobError, match="Model not loaded"):
            trainer.train_one_epoch()

    def test_empty_dataset_raises(self, tmp_path):
        d = tmp_path / "empty_data"
        d.mkdir()
        (d / "train.jsonl").write_text("")
        trainer = LocalTrainer(model_id="distilgpt2", data_dir=str(d))
        trainer.load_model()
        with pytest.raises(JobError, match="empty"):
            trainer.train_one_epoch()

    def test_missing_train_jsonl_raises(self, tmp_path):
        d = tmp_path / "no_file"
        d.mkdir()
        trainer = LocalTrainer(model_id="distilgpt2", data_dir=str(d))
        trainer.load_model()
        with pytest.raises(JobError, match="train.jsonl not found"):
            trainer.train_one_epoch()

    def test_get_lora_weights_returns_tensors(self, loaded_trainer):
        loaded_trainer.train_one_epoch(epoch=1)
        weights = loaded_trainer.get_lora_weights()
        assert len(weights) > 0
        for key, val in weights.items():
            assert "lora_" in key
            assert isinstance(val, torch.Tensor)

    def test_get_lora_weights_before_load_raises(self, data_dir):
        trainer = LocalTrainer(model_id="distilgpt2", data_dir=data_dir)
        with pytest.raises(JobError, match="Model not loaded"):
            trainer.get_lora_weights()


# ------------------------------------------------------------------ #
# GradientExtractor tests                                               #
# ------------------------------------------------------------------ #

class TestGradientExtractor:

    def test_extract_returns_gradient_dict(self, loaded_trainer):
        loaded_trainer.train_one_epoch(epoch=1)
        extractor = GradientExtractor()
        grads = extractor.extract(loaded_trainer.model)

        assert len(grads) > 0
        for key, tensor in grads.items():
            assert "lora_" in key
            assert isinstance(tensor, torch.Tensor)

    def test_extract_includes_all_lora_params(self, loaded_trainer):
        """All LoRA params present — even zero-grad lora_A tensors."""
        loaded_trainer.train_one_epoch(epoch=1)
        extractor = GradientExtractor()
        grads = extractor.extract(loaded_trainer.model)

        lora_a_keys = [k for k in grads if "lora_A" in k]
        lora_b_keys = [k for k in grads if "lora_B" in k]
        assert len(lora_a_keys) > 0
        assert len(lora_b_keys) > 0

    def test_serialize_deserialize_round_trip(self):
        grads = {
            "layer.lora_A.weight": torch.randn(4, 768),
            "layer.lora_B.weight": torch.randn(768, 4),
        }
        extractor = GradientExtractor()
        serialized = extractor.serialize(grads)
        recovered = extractor.deserialize(serialized)

        for key in grads:
            assert key in recovered
            assert grads[key].shape == recovered[key].shape
            assert torch.allclose(grads[key], recovered[key])

    def test_serialize_output_is_json_safe(self):
        import json
        grads = {"layer.lora_A.weight": torch.randn(4, 16)}
        serialized = GradientExtractor.serialize(grads)
        dumped = json.dumps(serialized)  # must not raise
        assert len(dumped) > 0

    def test_apply_gradients_overwrites_grad(self, loaded_trainer):
        loaded_trainer.train_one_epoch(epoch=1)
        extractor = GradientExtractor()
        grads = extractor.extract(loaded_trainer.model)

        # Scale gradients to simulate Hub returning modified values
        modified = {k: v * 2.0 for k, v in grads.items()}
        extractor.apply_gradients(loaded_trainer.model, modified)

        param_map = dict(loaded_trainer.model.named_parameters())
        for name, expected in modified.items():
            param = param_map[name]
            if param.grad is not None:
                assert torch.allclose(param.grad, expected.to(param.device))

    def test_extract_raises_on_non_peft_model(self):
        import torch.nn as nn
        plain_model = nn.Linear(10, 10)
        extractor = GradientExtractor()
        with pytest.raises(JobError, match="No LoRA parameters"):
            extractor.extract(plain_model)
