"""Unit tests for Adapter class."""

from datetime import datetime
from pathlib import Path

import pytest
import torch

from yenpus.adapter import Adapter


def make_adapter(**kwargs) -> Adapter:
    defaults = dict(
        job_id="job_abc123",
        model_id="mistralai/Mistral-7B-Instruct-v0.2",
        model_name="mistral-7b-instruct",
        rounds_completed=10,
        epsilon_used=1.0,
        rank=8,
        alpha=16.0,
        created_at=datetime(2025, 1, 1, 12, 0, 0),
        weights={"lora_A": torch.randn(4, 768), "lora_B": torch.randn(768, 4)},
    )
    defaults.update(kwargs)
    return Adapter(**defaults)


class TestAdapterSaveLoad:

    def test_save_creates_files(self, tmp_path):
        adapter = make_adapter()
        saved = adapter.save(tmp_path)

        assert saved.exists()
        assert saved.suffix == ".pt"
        meta = saved.with_suffix(".json")
        assert meta.exists()

    def test_load_round_trip(self, tmp_path):
        adapter = make_adapter()
        saved = adapter.save(tmp_path)

        loaded = Adapter.load(saved)
        assert loaded.job_id == adapter.job_id
        assert loaded.model_name == adapter.model_name
        assert loaded.rounds_completed == adapter.rounds_completed
        assert abs(loaded.epsilon_used - adapter.epsilon_used) < 1e-9
        assert loaded.rank == adapter.rank
        assert loaded.alpha == adapter.alpha
        assert loaded.created_at == adapter.created_at

    def test_load_weights_preserved(self, tmp_path):
        adapter = make_adapter()
        saved = adapter.save(tmp_path)

        loaded = Adapter.load(saved)
        assert "lora_A" in loaded.weights
        assert torch.allclose(loaded.weights["lora_A"], adapter.weights["lora_A"])

    def test_save_creates_output_dir(self, tmp_path):
        adapter = make_adapter()
        nested = tmp_path / "deep" / "nested" / "dir"
        adapter.save(nested)
        assert nested.exists()

    def test_load_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            Adapter.load(tmp_path / "nonexistent.pt")

    def test_load_missing_metadata_raises(self, tmp_path):
        adapter = make_adapter()
        saved = adapter.save(tmp_path)
        saved.with_suffix(".json").unlink()   # delete metadata
        with pytest.raises(FileNotFoundError, match="Metadata file not found"):
            Adapter.load(saved)

    def test_weights_path_set_after_save(self, tmp_path):
        adapter = make_adapter()
        assert adapter.weights_path is None
        adapter.save(tmp_path)
        assert adapter.weights_path is not None
        assert adapter.weights_path.exists()


class TestAdapterSummary:

    def test_summary_contains_key_fields(self):
        adapter = make_adapter()
        s = adapter.summary()
        assert adapter.job_id in s
        assert adapter.model_name in s
        assert str(adapter.rounds_completed) in s
        assert str(adapter.rank) in s

    def test_repr(self):
        adapter = make_adapter()
        r = repr(adapter)
        assert "Adapter(" in r
        assert adapter.job_id in r
        assert adapter.model_name in r
