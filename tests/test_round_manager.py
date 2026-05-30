"""Unit tests for RoundManager — Hub HTTP calls are mocked."""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

import torch
from yenpus.trainer import GradientExtractor, LocalTrainer, RoundManager, RoundResult
from yenpus.exceptions import HubConnectionError


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("rm_data")
    (d / "train.jsonl").write_text(
        '{"instruction": "Hello", "response": "Hi"}\n'
        '{"instruction": "Count to 3", "response": "1 2 3"}\n'
    )
    return str(d)


@pytest.fixture(scope="module")
def loaded_trainer(data_dir):
    trainer = LocalTrainer(
        model_id="distilgpt2",
        data_dir=data_dir,
        rank=4,
        seed=42,
        batch_size=2,
    )
    trainer.load_model()
    return trainer


def _make_mock_gradient_response(trainer, round_num=1, job_id="job_test"):
    """Build a valid Hub AggregationResult JSON from real trainer grads."""
    # Run a quick training step to get real grad shapes
    trainer.train_one_epoch(epoch=round_num)
    extractor = GradientExtractor()
    grads = extractor.extract(trainer.model)
    serialized = extractor.serialize(grads)
    return {
        "round_num": round_num,
        "job_id": job_id,
        "gradients": serialized,
        "num_clients": 1,
        "status": "ok",
    }


class TestRoundManager:

    async def test_run_round_returns_round_result(self, loaded_trainer):
        """run_round() with mocked Hub returns a valid RoundResult."""
        job_id = "job_test_001"
        response_body = _make_mock_gradient_response(loaded_trainer, round_num=1, job_id=job_id)

        mock_post_resp = MagicMock()
        mock_post_resp.status_code = 200
        mock_post_resp.raise_for_status = MagicMock()
        mock_post_resp.json.return_value = {"status": "ok", "job_id": job_id, "round_num": 1}

        mock_get_resp = MagicMock()
        mock_get_resp.status_code = 200
        mock_get_resp.raise_for_status = MagicMock()
        mock_get_resp.json.return_value = response_body

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_post_resp
        mock_client.get.return_value = mock_get_resp

        mock_ctx = MagicMock()
        mock_ctx.__aenter__ = AsyncMock(return_value=mock_client)
        mock_ctx.__aexit__ = AsyncMock(return_value=False)

        with patch("yenpus.trainer.round_manager.httpx.AsyncClient", return_value=mock_ctx):
            rm = RoundManager(
                trainer=loaded_trainer,
                extractor=GradientExtractor(),
                hub_url="http://localhost:8000",
                job_id=job_id,
            )
            result = await rm.run_round(round_num=1)

        assert isinstance(result, RoundResult)
        assert result.round_num == 1
        assert result.loss > 0
        assert result.gradients_sent > 0
        assert result.gradients_received > 0

    async def test_hub_connection_error_on_submit(self, loaded_trainer):
        """ConnectError during gradient upload raises HubConnectionError."""
        import httpx

        mock_client = AsyncMock()
        mock_client.post.side_effect = httpx.ConnectError("Connection refused")

        mock_ctx = MagicMock()
        mock_ctx.__aenter__ = AsyncMock(return_value=mock_client)
        mock_ctx.__aexit__ = AsyncMock(return_value=False)

        with patch("yenpus.trainer.round_manager.httpx.AsyncClient", return_value=mock_ctx):
            rm = RoundManager(
                trainer=loaded_trainer,
                extractor=GradientExtractor(),
                hub_url="http://localhost:9999",
                job_id="job_fail",
            )
            with pytest.raises(HubConnectionError, match="Cannot reach Hub"):
                await rm.run_round(round_num=1)
