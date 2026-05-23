#!/usr/bin/env python3
"""Generate test payloads for Gate 1 APK validation."""

import argparse
from pathlib import Path

from yenpus.payload import PayloadGenerator


def main():
    parser = argparse.ArgumentParser(description="Generate test payloads for YenPUs APK")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./payloads"),
        help="Output directory for payloads",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--in-features",
        type=int,
        default=768,
        help="Input feature dimension",
    )
    parser.add_argument(
        "--out-features",
        type=int,
        default=768,
        help="Output feature dimension",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=4,
        help="LoRA rank",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=16.0,
        help="LoRA alpha scaling factor",
    )

    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating payloads to {args.output_dir}")
    print(f"  Seed: {args.seed}")
    print(f"  Dimensions: in={args.in_features}, out={args.out_features}")
    print(f"  LoRA: rank={args.rank}, alpha={args.alpha}")

    generator = PayloadGenerator(seed=args.seed)
    artifacts = generator.generate_synthetic_lora_fragment(
        in_features=args.in_features,
        out_features=args.out_features,
        rank=args.rank,
        alpha=args.alpha,
        output_dir=args.output_dir,
    )

    print("\nGenerated artifacts:")
    for key, path in artifacts.items():
        size = path.stat().st_size / 1024  # KB
        print(f"  {key}: {path.name} ({size:.1f} KB)")

    if generator.verify_artifacts(artifacts):
        print("\n✓ All artifacts verified successfully!")
    else:
        print("\n✗ Artifact verification failed!")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
