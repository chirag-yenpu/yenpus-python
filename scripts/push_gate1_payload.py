#!/usr/bin/env python3
"""Generate a Gate 1 v2 payload and push it to the Hub in one command.

Usage:
    python scripts/push_gate1_payload.py \
        --hub http://ec2-hub:8000 \
        --job-id gate1-poc-test-001

    # Or generate to a local dir only (no upload):
    python scripts/push_gate1_payload.py --out /tmp/gate1 --no-upload
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import requests

from yenpus.payload import PayloadGenerator

DEFAULT_HUB = "http://127.0.0.1:8000"


def generate(out_dir: Path, args: argparse.Namespace) -> dict:
    gen = PayloadGenerator(seed=args.seed)
    return gen.generate_gate1_v2_artifacts(
        in_features=args.in_features,
        out_features=args.out_features,
        rank=args.rank,
        alpha=args.alpha,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        output_dir=out_dir,
        quantize_int8=not args.no_int8,
    )


def upload(artifacts: dict, hub: str, job_id: str) -> None:
    url = f"{hub.rstrip('/')}/payloads/{job_id}"
    files = [
        ("lora_fragment", open(artifacts["lora_fragment"], "rb")),
        ("a_weight", open(artifacts["a_weight"], "rb")),
        ("b_weight", open(artifacts["b_weight"], "rb")),
        ("activation_input", open(artifacts["activation_input"], "rb")),
        ("upstream_grad", open(artifacts["upstream_grad"], "rb")),
        ("reference_gradient", open(artifacts["reference_gradient"], "rb")),
        ("manifest", open(artifacts["manifest"], "rb")),
    ]
    try:
        resp = requests.post(url, files=files, timeout=60)
        resp.raise_for_status()
    finally:
        for _, fh in files:
            fh.close()
    print(f"Uploaded to {url}")
    print(f"Response: {resp.json()}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--hub", default=DEFAULT_HUB, help=f"Hub base URL (default: {DEFAULT_HUB})")
    p.add_argument("--job-id", required=False, default="gate1-poc-test-001",
                   help="Job ID for this payload")
    p.add_argument("--out", type=Path, default=None,
                   help="Where to save generated files (default: temp dir)")
    p.add_argument("--no-upload", action="store_true",
                   help="Only generate; skip Hub upload")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--in-features", type=int, default=768)
    p.add_argument("--out-features", type=int, default=768)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--no-int8", action="store_true",
                   help="Skip INT8 quantization (debug only)")
    args = p.parse_args()

    if args.out is None:
        args.out = Path(tempfile.mkdtemp(prefix="gate1_"))
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"Generating Gate 1 v2 payload → {args.out}")
    print(f"  seed={args.seed}  in={args.in_features}  out={args.out_features}  rank={args.rank}  α={args.alpha}")
    artifacts = generate(args.out, args)

    for k, v in artifacts.items():
        size_kb = v.stat().st_size / 1024
        print(f"  {k:22} {v.name:30} {size_kb:>8.1f} KB")

    if args.no_upload:
        print("\n(Skipping upload — --no-upload)")
        return 0

    print(f"\nUploading to Hub {args.hub}  (job_id={args.job_id})")
    upload(artifacts, args.hub, args.job_id)
    print(f"\nAPK-side: open the app, set:")
    print(f"   Hub URL: {args.hub}")
    print(f"   Job ID:  {args.job_id}")
    print(f"and tap Run Gate 1 Validation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
