#!/usr/bin/env python3
"""Generate test payloads for Gate 1 APK validation.

Two modes:

    --gate1      Spec-compliant Gate 1 artifacts per Impl Doc v2.0 §2.1
                 Outputs INT8 ONNX + raw .bin floats to app/src/main/assets/.
                 USE THIS for APK testing.

    (default)    Legacy synthetic mode — float32 ONNX + .pt tensors.
                 For internal SDK unit tests only.

Examples:
    # Gate 1 APK artifacts (default location: ./app/src/main/assets/)
    python examples/generate_payload.py --gate1

    # Gate 1 to a custom directory
    python examples/generate_payload.py --gate1 --output-dir ./apk_assets/

    # Gate 1 with Mistral-7B-sized fragment (rank=8 default)
    python examples/generate_payload.py --gate1 --in-features 4096 --out-features 4096

    # Skip INT8 quantization (debugging only — APK expects INT8!)
    python examples/generate_payload.py --gate1 --no-quantize
"""

import argparse
from pathlib import Path

from yenpus.payload import PayloadGenerator


def main():
    parser = argparse.ArgumentParser(
        description="Generate test payloads for YenPUs APK Gate 1 validation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--gate1",
        action="store_true",
        help="Emit Impl Doc v2.0 §2.1 compliant artifacts "
             "(INT8 lora_fragment.onnx + raw .bin float files).",
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Disable INT8 quantization on the ONNX fragment (debug only).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Gate 1 default: ./app/src/main/assets/. "
             "Legacy default: ./payloads/.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")
    parser.add_argument("--in-features", type=int, default=768, help="Input dim (default 768)")
    parser.add_argument("--out-features", type=int, default=768, help="Output dim (default 768)")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank (default 8)")
    parser.add_argument("--alpha", type=float, default=16.0, help="LoRA alpha (default 16.0)")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (Gate 1 only)")
    parser.add_argument("--seq-len", type=int, default=128, help="Sequence length (Gate 1 only)")

    args = parser.parse_args()
    generator = PayloadGenerator(seed=args.seed)

    if args.gate1:
        output_dir = args.output_dir or Path("./app/src/main/assets/")
        print(f"Gate 1 mode — Impl Doc v2.0 §2.1 artifacts")
        print(f"  output dir : {output_dir}")
        print(f"  seed       : {args.seed}")
        print(f"  dimensions : in={args.in_features}, out={args.out_features}")
        print(f"  LoRA       : rank={args.rank}, alpha={args.alpha}")
        print(f"  activation : [{args.batch_size}, {args.seq_len}, {args.in_features}]")
        print(f"  INT8       : {'on' if not args.no_quantize else 'OFF (debug)'}")
        print()

        artifacts = generator.generate_gate1_artifacts(
            in_features=args.in_features,
            out_features=args.out_features,
            rank=args.rank,
            alpha=args.alpha,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            output_dir=output_dir,
            quantize_int8=not args.no_quantize,
        )
    else:
        output_dir = args.output_dir or Path("./payloads")
        print(f"Legacy synthetic mode — float32 ONNX + .pt tensors")
        print(f"  output dir : {output_dir}")
        print()

        artifacts = generator.generate_synthetic_lora_fragment(
            in_features=args.in_features,
            out_features=args.out_features,
            rank=args.rank,
            alpha=args.alpha,
            output_dir=output_dir,
        )

    print("Generated artifacts:")
    for key, path in artifacts.items():
        size = path.stat().st_size / 1024  # KB
        print(f"  {key:<22} {path.name:<32} ({size:>7.1f} KB)")

    if generator.verify_artifacts(artifacts):
        print("\n✓ All artifacts verified successfully!")
    else:
        print("\n✗ Artifact verification failed!")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
