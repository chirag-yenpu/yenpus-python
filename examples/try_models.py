#!/usr/bin/env python3
"""
Try Multiple Open-Source Models with YenPUs
============================================

Supports these open-source models out of the box (no HuggingFace login needed):

    Small (good for quick demos):
      distilgpt2                                  82M params  ~300 MB
      gpt2                                       124M params  ~500 MB
      EleutherAI/pythia-70m                       70M params  ~150 MB
      EleutherAI/pythia-160m                     160M params  ~400 MB

    Medium (better learning curves):
      gpt2-medium                                355M params  ~1.4 GB
      EleutherAI/pythia-410m                    410M params  ~1.6 GB
      Qwen/Qwen2.5-0.5B                          500M params  ~1.0 GB

    Larger (need more RAM and patience):
      Qwen/Qwen2.5-0.5B-Instruct                 500M params  ~1.0 GB
      Qwen/Qwen2.5-1.5B-Instruct                 1.5B params  ~3.0 GB
      TinyLlama/TinyLlama-1.1B-Chat-v1.0         1.1B params  ~2.2 GB
      microsoft/phi-2                            2.7B params  ~5.5 GB

Usage:
    python examples/try_models.py --list                          # show all options
    python examples/try_models.py --model gpt2                    # quick run
    python examples/try_models.py --model EleutherAI/pythia-160m --rounds 5

Prerequisites:
    Run the Hub in another terminal first:
      uvicorn hub_server.main:app --host 127.0.0.1 --port 8000
"""

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

import yenpus

# Sample dataset (same as run_client.py)
DATASET = [
    {"instruction": "Summarize the contract terms.", "response": "30-day NET-30 payment terms."},
    {"instruction": "What is the penalty clause?", "response": "1.5% monthly late fee."},
    {"instruction": "Who are the signing parties?", "response": "ACME Corp and Globex."},
    {"instruction": "What is the contract duration?", "response": "12 months from effective date."},
    {"instruction": "Is there a termination clause?", "response": "60-day written notice."},
    {"instruction": "What jurisdiction governs?", "response": "Delaware law."},
    {"instruction": "What are the deliverables?", "response": "Monthly reports."},
    {"instruction": "How is confidentiality handled?", "response": "5-year NDA on shared info."},
]

OPEN_SOURCE_MODELS = {
    "tiny": [
        ("distilgpt2", "82M params, ~300MB"),
        ("gpt2", "124M params, ~500MB"),
        ("EleutherAI/pythia-70m", "70M params, ~150MB"),
        ("EleutherAI/pythia-160m", "160M params, ~400MB"),
    ],
    "small": [
        ("gpt2-medium", "355M params, ~1.4GB"),
        ("EleutherAI/pythia-410m", "410M params, ~1.6GB"),
        ("Qwen/Qwen2.5-0.5B", "500M params, ~1.0GB"),
    ],
    "medium": [
        ("Qwen/Qwen2.5-0.5B-Instruct", "500M params, ~1.0GB"),
        ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "1.1B params, ~2.2GB"),
        ("Qwen/Qwen2.5-1.5B-Instruct", "1.5B params, ~3.0GB"),
    ],
    "large": [
        ("microsoft/phi-2", "2.7B params, ~5.5GB"),
    ],
}


def print_model_list():
    print("=" * 70)
    print("  Open-Source Models Supported by YenPUs (no HF login required)")
    print("=" * 70)
    for size, models in OPEN_SOURCE_MODELS.items():
        print(f"\n[{size.upper()}]")
        for name, desc in models:
            print(f"  {name:<45} {desc}")
    print()
    print("Run with: python examples/try_models.py --model <NAME> --rounds 3")
    print()


def write_dataset(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "train.jsonl"
    with open(p, "w") as f:
        for row in DATASET:
            f.write(json.dumps(row) + "\n")
    return p


async def run_model(model_id: str, rounds: int, mode: str, hub_url: str) -> int:
    print("=" * 70)
    print(f"  Testing: {model_id}")
    print(f"  Mode:    {mode}   Rounds: {rounds}   Hub: {hub_url}")
    print("=" * 70)
    print()

    await yenpus.init(api_key="yen_test_sk_demo", hub_url=hub_url)

    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = Path(tmpdir) / "data"
        write_dataset(data_dir)

        job = yenpus.Job(
            model=model_id,
            dataset=str(data_dir),
            epsilon=1.0,
            mode=mode,
            rank=4,
            alpha=8.0,
            seed=42,
        )

        losses = []
        def cb(round_num, loss, eps_left):
            losses.append((round_num, loss))

        try:
            adapter = await job.train(rounds=rounds, callback=cb)
        except yenpus.HubConnectionError as exc:
            print(f"\n❌  {exc}")
            print("    Start the Hub:")
            print("      uvicorn hub_server.main:app --host 127.0.0.1 --port 8000")
            return 1
        except Exception as exc:
            print(f"\n❌  {type(exc).__name__}: {exc}")
            return 1

        # Show learning summary
        print()
        print("─" * 70)
        print(f"  Model: {model_id}")
        print(f"  LoRA params: {len(adapter.weights)} tensors")
        if losses:
            first, last = losses[0][1], losses[-1][1]
            delta = first - last
            arrow = "↓" if delta > 0 else "↑"
            print(f"  Loss: {first:.4f} {arrow} {last:.4f}  (Δ={delta:+.4f})")
        print(f"  ε used: {adapter.epsilon_used:.4f} / 1.0000")
        print("─" * 70)
        print()

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Try YenPUs with various open-source models")
    parser.add_argument("--model", default="gpt2", help="HF model ID (default: gpt2)")
    parser.add_argument("--rounds", type=int, default=3, help="Training rounds")
    parser.add_argument("--mode", default="none", choices=["standard", "hyperfl", "none"],
                        help="Privacy mode (default: none — shows clearest learning)")
    parser.add_argument("--hub-url", default="http://127.0.0.1:8000")
    parser.add_argument("--list", action="store_true", help="List all supported models and exit")
    args = parser.parse_args()

    if args.list:
        print_model_list()
        sys.exit(0)

    sys.exit(asyncio.run(run_model(args.model, args.rounds, args.mode, args.hub_url)))
