"""Integration tests: LocalTrainer ↔ Hub round-trip via httpx.ASGITransport.

No real server or port binding needed — the FastAPI app runs in-process.
"""

import pytest
import httpx
from pathlib import Path

import yenpus
from yenpus.trainer import GradientExtractor, LocalTrainer
from hub_server.aggregator import GradientAggregator
from hub_server.main import create_app
from hub_server.routes import get_aggregator


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("int_data")
    (d / "train.jsonl").write_text(
        '{"instruction": "What is 2+2?", "response": "4"}\n'
        '{"instruction": "What color is the sky?", "response": "Blue"}\n'
        '{"instruction": "Hello", "response": "Hi there"}\n'
    )
    return str(d)


@pytest.fixture
def hub_app():
    """Fresh FastAPI Hub app with a fresh aggregator per test."""
    app = create_app()
    fresh_aggregator = GradientAggregator()
    app.dependency_overrides[get_aggregator] = lambda: fresh_aggregator
    return app


@pytest.fixture(scope="module")
def loaded_trainer(data_dir):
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
# Hub endpoint tests                                                    #
# ------------------------------------------------------------------ #

class TestHubEndpoints:

    async def test_health_endpoint(self, hub_app):
        transport = httpx.ASGITransport(app=hub_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "version" in body

    async def test_submit_gradients_returns_ok(self, hub_app):
        payload = {
            "round_num": 1,
            "client_id": "client_001",
            "gradients": {
                "layer.lora_A.weight": {
                    "data": "AAAAAAAAAAA=",
                    "shape": [1],
                    "dtype": "float32",
                }
            },
        }
        transport = httpx.ASGITransport(app=hub_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/rounds/job_test/submit", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["tensors_received"] == 1

    async def test_get_result_returns_submitted_gradients(self, hub_app):
        extractor = GradientExtractor()
        import torch
        grads = {"layer.lora_A.weight": torch.randn(4, 8)}
        serialized = extractor.serialize(grads)

        transport = httpx.ASGITransport(app=hub_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post(
                "/rounds/job_rt/submit",
                json={"round_num": 1, "client_id": "c1", "gradients": serialized},
            )
            resp = await client.get("/rounds/job_rt/result", params={"round_num": 1})

        assert resp.status_code == 200
        body = resp.json()
        assert body["job_id"] == "job_rt"
        assert body["round_num"] == 1
        assert body["num_clients"] == 1
        assert "layer.lora_A.weight" in body["gradients"]

    async def test_missing_round_returns_404(self, hub_app):
        transport = httpx.ASGITransport(app=hub_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/rounds/job_none/result", params={"round_num": 99})
        assert resp.status_code == 404

    async def test_gradient_identity_round_trip(self, hub_app):
        """Gradients submitted are returned unchanged (identity aggregation)."""
        import torch
        extractor = GradientExtractor()
        original = {
            "model.layer.lora_A.weight": torch.randn(4, 768),
            "model.layer.lora_B.weight": torch.randn(768, 4),
        }
        serialized = extractor.serialize(original)

        transport = httpx.ASGITransport(app=hub_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post(
                "/rounds/job_id_test/submit",
                json={"round_num": 2, "client_id": "c1", "gradients": serialized},
            )
            resp = await client.get(
                "/rounds/job_id_test/result", params={"round_num": 2}
            )

        body = resp.json()
        recovered = extractor.deserialize(body["gradients"])

        for key in original:
            assert key in recovered
            assert torch.allclose(original[key], recovered[key])


# ------------------------------------------------------------------ #
# Full end-to-end: Job.train() with distilgpt2 + in-process Hub        #
# ------------------------------------------------------------------ #

class TestFullRoundTrip:

    async def test_job_train_distilgpt2_produces_real_adapter(self, data_dir):
        """Job.train() with distilgpt2 returns an Adapter with real LoRA weights."""
        import torch
        from unittest.mock import patch, MagicMock, AsyncMock
        from hub_server.main import create_app
        from hub_server.routes import get_aggregator
        from hub_server.aggregator import GradientAggregator

        hub_app = create_app()
        fresh_agg = GradientAggregator()
        hub_app.dependency_overrides[get_aggregator] = lambda: fresh_agg

        await yenpus.init(api_key="yen_test_sk_abc123", hub_url="http://test")

        job = yenpus.Job(
            model="distilgpt2",
            dataset=data_dir,
            epsilon=1.0,
            mode="none",
            rank=4,
            alpha=8.0,
            target_modules=["c_attn"],
            seed=42,
        )

        # Patch httpx.AsyncClient inside RoundManager to use ASGITransport
        original_cls = httpx.AsyncClient

        def patched_client(**kwargs):
            kwargs.pop("base_url", None)
            return original_cls(
                transport=httpx.ASGITransport(app=hub_app),
                base_url="http://test",
                timeout=kwargs.get("timeout", 30.0),
            )

        with patch("yenpus.trainer.round_manager.httpx.AsyncClient", patched_client):
            adapter = await job.train(rounds=2)

        assert adapter.rounds_completed == 2
        assert abs(adapter.epsilon_used - 1.0) < 1e-6
        assert len(adapter.weights) > 0

        for key, val in adapter.weights.items():
            assert "lora_" in key
            assert isinstance(val, torch.Tensor)
            assert val.numel() > 0
