#!/usr/bin/env python3
"""
YenPUs SDK — Local Quickstart Demo
====================================
Run this to see the full SDK flow locally (no Hub, no real model needed).

    python examples/quickstart.py

Steps demonstrated:
  1. yenpus.init()       — authenticate with SDK
  2. yenpus.Job()        — configure a training job
  3. job.train()         — simulate training (local loop)
  4. adapter.save()      — persist adapter to disk
  5. Adapter.load()      — reload and verify
"""

import asyncio
import tempfile
from pathlib import Path

import yenpus


async def main():
    print("=" * 55)
    print("  YenPUs SDK — Local Demo")
    print("=" * 55)

    # ── 1. Init SDK ────────────────────────────────────────────
    print("\n[1/5] Initializing SDK...")
    await yenpus.init(api_key="yen_test_sk_demo_abc123")
    print(f"      SDK v{yenpus.__version__} ready ✓")

    # ── 2. Create training data dir ────────────────────────────
    print("\n[2/5] Preparing dataset directory...")
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = Path(tmpdir) / "training_data"
        data_dir.mkdir()
        # Write a tiny JSONL file so it looks real
        (data_dir / "train.jsonl").write_text(
            '{"instruction": "Summarize the contract.", "response": "The contract states..."}\n'
            '{"instruction": "What is the penalty clause?", "response": "The penalty is..."}\n'
        )
        print(f"      dataset at: {data_dir}  ✓")

        # ── 3. Configure Job ───────────────────────────────────
        print("\n[3/5] Creating Job...")
        job = yenpus.Job(
            model="mistral-7b-instruct",
            dataset=str(data_dir),
            epsilon=1.0,
            mode="standard",
        )
        print(f"      {job}")
        print(f"      LoRA rank={job.rank}, alpha={job.alpha}")
        print(f"      target modules: {job.target_modules}")

        # ── 4. Train ───────────────────────────────────────────
        print("\n[4/5] Training (5 rounds)...")

        def on_round(round_num, loss, epsilon_remaining):
            # Custom callback — could log to W&B, update a UI, etc.
            pass

        adapter = await job.train(rounds=5, callback=on_round)

        print()
        print(adapter.summary())

        # ── 5. Save & reload ───────────────────────────────────
        print("\n[5/5] Saving and reloading adapter...")
        out_dir = Path(tmpdir) / "adapter_output"
        saved_path = adapter.save(out_dir)
        print(f"      saved to: {saved_path}")

        reloaded = yenpus.Adapter.load(saved_path)
        print(f"      reloaded: {reloaded}")
        assert reloaded.job_id == adapter.job_id
        print("      round-trip verification ✓")

    print("\n✅  Demo complete!\n")


if __name__ == "__main__":
    asyncio.run(main())
