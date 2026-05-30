#!/usr/bin/env python3
"""
YenPUs Client Demo — Full End-to-End with Real Model
=====================================================

This script demonstrates the complete YenPUs pipeline acting as a customer:
  1. Authenticate with the SDK
  2. Configure a Job with `distilgpt2` and DP ε=1.0
  3. Run real LoRA training rounds
  4. Each round: extract gradients → add DP noise → top-k+INT8 compress
                 → upload to local Hub → download aggregated → apply
  5. Save the trained Adapter

Prerequisites:
  Run the Hub server in another terminal first:
    uvicorn hub_server.main:app --host 127.0.0.1 --port 8000

Then run this client:
    python examples/run_client.py
    python examples/run_client.py --mode hyperfl --rounds 5
    python examples/run_client.py --mode none --rounds 3       # no privacy
"""

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

import yenpus

# Sample training data — instruction/response pairs
SAMPLE_DATA = [
    {"instruction": "Summarize the contract terms.", "response": "The contract states 30-day payment terms with NET-30 invoicing."},
    {"instruction": "What is the penalty clause?", "response": "Late payments incur a 1.5% monthly fee on the outstanding balance."},
    {"instruction": "Who are the signing parties?", "response": "The signing parties are ACME Corp and Globex Industries."},
    {"instruction": "What is the contract duration?", "response": "The contract is valid for 12 months from the effective date."},
    {"instruction": "Is there a termination clause?", "response": "Yes, either party may terminate with 60 days written notice."},
    {"instruction": "What jurisdiction governs?", "response": "The agreement is governed by the laws of Delaware."},
    {"instruction": "What are the deliverables?", "response": "Monthly reports and quarterly performance reviews."},
    {"instruction": "How is confidentiality handled?", "response": "All shared information is bound by a 5-year NDA."},
]


def _write_sample_dataset(output_dir: Path) -> Path:
    """Write a small JSONL training file to *output_dir*."""
    import json

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "train.jsonl"
    with open(jsonl_path, "w") as f:
        for row in SAMPLE_DATA:
            f.write(json.dumps(row) + "\n")
    return jsonl_path


async def main(args):
    print("=" * 70)
    print(f"  YenPUs Client Demo — model={args.model}  mode={args.mode}  ε={args.epsilon}")
    print("=" * 70)

    # ── Step 1: Initialize SDK with custom Hub URL ──────────────────
    print("\n[1/5] Initializing SDK ...")
    await yenpus.init(api_key="yen_test_sk_demo_abc123", hub_url=args.hub_url)
    print(f"      SDK v{yenpus.__version__} ready ✓")
    print(f"      Hub URL: {args.hub_url}")

    # ── Step 2: Prepare dataset ─────────────────────────────────────
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = Path(tmpdir) / "training_data"
        jsonl = _write_sample_dataset(data_dir)
        print(f"\n[2/5] Sample dataset ready at {data_dir}")
        print(f"      {len(SAMPLE_DATA)} instruction/response pairs")

        # ── Step 3: Create training job ─────────────────────────────
        print(f"\n[3/5] Creating Job ...")
        job = yenpus.Job(
            model=args.model,
            dataset=str(data_dir),
            epsilon=args.epsilon,
            mode=args.mode,
            rank=args.rank,
            alpha=args.alpha,
            target_modules=["c_attn"] if "gpt2" in args.model else None,
            seed=42,
        )
        print(f"      job_id = {job.job_id}")

        # ── Step 4: Train ────────────────────────────────────────────
        print(f"\n[4/5] Running training ({args.rounds} rounds) ...")

        loss_history = []

        def progress(round_num, loss, epsilon_remaining):
            loss_history.append((round_num, loss))

        try:
            adapter = await job.train(
                rounds=args.rounds,
                epochs_per_round=1,
                callback=progress,
            )
        except yenpus.HubConnectionError as exc:
            print()
            print("❌  Cannot connect to Hub.")
            print(f"    {exc}")
            print()
            print("    Make sure the Hub is running:")
            print("      uvicorn hub_server.main:app --host 127.0.0.1 --port 8000")
            return 1

        # ── Step 5: Save adapter ────────────────────────────────────
        print()
        print("[5/5] Saving adapter ...")
        out_dir = Path("./client_adapters")
        out_dir.mkdir(exist_ok=True)
        saved_path = adapter.save(out_dir)
        print(f"      saved to: {saved_path}")
        print()
        print(adapter.summary())

        # ── Loss trajectory ──────────────────────────────────────────
        if len(loss_history) >= 2:
            first, last = loss_history[0][1], loss_history[-1][1]
            delta = first - last
            arrow = "↓" if delta > 0 else "↑"
            print(f"\n📉  Loss trajectory: {first:.4f} {arrow} {last:.4f}  (Δ={delta:+.4f})")

    print("\n✅  Demo complete!\n")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YenPUs single-client end-to-end demo")
    parser.add_argument("--model", default="distilgpt2", help="HF model ID (default: distilgpt2)")
    parser.add_argument("--mode", default="standard", choices=["standard", "hyperfl", "none"],
                        help="Privacy mode (default: standard)")
    parser.add_argument("--epsilon", type=float, default=1.0, help="DP budget ε (default: 1.0)")
    parser.add_argument("--rounds", type=int, default=3, help="Training rounds (default: 3)")
    parser.add_argument("--rank", type=int, default=4, help="LoRA rank (default: 4)")
    parser.add_argument("--alpha", type=float, default=8.0, help="LoRA alpha (default: 8.0)")
    parser.add_argument("--hub-url", default="http://127.0.0.1:8000",
                        help="Hub URL (default: http://127.0.0.1:8000)")
    args = parser.parse_args()

    sys.exit(asyncio.run(main(args)))
