# Phase 0: Payload Generator — Completion Summary

**Timeline:** Days 1-2 ✓  
**Status:** Complete and tested

## Overview

Phase 0 builds the foundational infrastructure for generating test payloads — ONNX fragments of LoRA layers and reference gradients — required for Gate 1 APK validation. These artifacts enable mobile apps to verify they can execute LoRA forward/backward passes correctly.

## Deliverables

### 1. **LoRA Fragment Builder** (`yenpus/payload/fragment_builder.py`)
- `LoRAFragmentBuilder` class: Constructs minimal ONNX models for LoRA computation
  - Supports configurable LoRA rank (default 4) and scaling factor (default 16.0)
  - **ONNX computation graph:** `y = x @ W_down @ W_up * scale`
  - Exports to standard ONNX format (opset 13) compatible with onnxruntime
  - Can extract LoRA weights from PEFT models or use synthetic weights

### 2. **Payload Generator** (`yenpus/payload/payload_generator.py`)
- `PayloadGenerator` class: Generates reproducible test artifacts
  - **Synthetic mode** (recommended for CI/unit tests):
    - No pretrained model required
    - Fixed seed ensures identical output across runs
    - Generates 3 files:
      - `fragment.onnx`: ONNX LoRA subgraph (~24 KB)
      - `activation_input.pt`: Test activations [batch=2, seq=128, dim=768] (~770 KB)
      - `reference_gradient.pt`: Computed gradient via backprop (~14 KB)
  - **Model-based mode** (optional, for real validation):
    - Loads Mistral-7B or other pretrained models
    - Extracts actual LoRA weights from trained adapter
    - Generates full-scale artifacts for gate validation

### 3. **Unit Tests** (`tests/test_payload.py`)
- **7 tests, all passing:**
  - Fragment construction and ONNX export/load
  - Weight extraction from PEFT layers
  - Synthetic payload generation
  - **Reproducibility guarantee** (same seed → identical artifacts)
  - Artifact dimension verification
  - ONNX validity and tensor loading checks

## Generated Artifacts

Running `python examples/generate_payload.py`:
```
✓ fragment.onnx (24.2 KB)      — LoRA forward pass graph
✓ activation_input.pt (769.6 KB) — Synthetic test activations
✓ reference_gradient.pt (13.6 KB) — Ground truth gradient for w_up
```

**Reproducibility:** Run with `--seed 42` to regenerate identical artifacts.

## Usage Examples

### Generate default payloads:
```python
from yenpus.payload import PayloadGenerator

generator = PayloadGenerator(seed=42)
artifacts = generator.generate_synthetic_lora_fragment(
    in_features=768,
    out_features=768,
    rank=4,
    alpha=16.0,
    output_dir="./payloads"
)
# → {
#     "fragment_onnx": Path("payloads/fragment.onnx"),
#     "activation_input_pt": Path("payloads/activation_input.pt"),
#     "reference_gradient_pt": Path("payloads/reference_gradient.pt")
# }
```

### Verify artifacts are valid:
```python
assert generator.verify_artifacts(artifacts)
# Checks ONNX validity, tensor shapes, and onnxruntime inference
```

### CLI usage:
```bash
python examples/generate_payload.py \
  --output-dir ./gate1_payloads \
  --seed 42 \
  --rank 8 \
  --alpha 32.0
```

## Technical Decisions

1. **Synthetic mode by default:** No external dependencies (no model downloads), fast, reproducible for unit tests.
2. **ONNX opset 13:** Widely supported on mobile, good balance of features and compatibility.
3. **PyTorch for gradients:** Reference gradient computed via `torch.autograd`, provides ground truth for APK validation.
4. **Fixed seed in PayloadGenerator:** Ensures CI stability. Each call to `generate_synthetic_lora_fragment()` resets the seed.

## Gate 1 Validation

These artifacts enable the mobile APK to:
1. Load `fragment.onnx` via onnxruntime
2. Run inference on `activation_input.pt`
3. Compute backward pass
4. Compare gradient against `reference_gradient.pt` (cosine similarity >= 0.999)
5. Report pass/fail to build pipeline

## Next Steps

→ **Phase 1: SDK Core (Days 3-5)**
- `yenpus.init(api_key=...)` for authentication
- `yenpus.Job` class for training orchestration
- Hub client (HTTP + WebSocket)
- Model registry (Mistral-7B, Llama-3.2)
