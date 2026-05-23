# YenPUs Python SDK — Development Guide

## Project Overview

YenPUs is a customer-facing Python SDK for distributed mobile training — equivalent to what `.cuda()` is for GPU training. The SDK allows customers to:

```python
pip install yenpus
import yenpus

yenpus.init(api_key="yen_live_sk_abc123")
job = yenpus.Job(model="mistral-7b-instruct", dataset="./data/", epsilon=1.0)
adapter = job.train(rounds=10)
```

**Critical constraint:** Training data NEVER leaves the customer's machine. The SDK runs local LoRA training, applies differential privacy (Opacus, ε=1.0), compresses gradients, encrypts them, and sends ONLY encrypted gradient fragments to the Hub.

## Timeline

- **8 weeks, 40 working days, 74 tasks**
- **Assigned to:** Python/ML Engineer
- **Aligned to:** Tech Arch v5.0, Impl v2.0, Master Execution Plan v1.0

## Phase Breakdown

### Phase 0: Payload Generator (Days 1-2)
- Build test artifacts for Gate 1 APK
- Generate fragment.onnx, activation_input.pt, reference_gradient.pt
- **Outputs:** Reusable payload builder module

### Phase 1: SDK Core (Days 3-5)
- Auth, config, Hub client (HTTP + WebSocket)
- Model registry (Mistral-7B, Llama-3.2)
- **Outputs:** `yenpus.init()`, `yenpus.Job`

### Phase 2: Local Training Loop (Days 6-10)
- HuggingFace Transformers + PEFT LoRA
- Gradient extraction, round manager
- **Outputs:** Full local training (no Hub dependency)

### Phase 3: Privacy Foundation (Days 11-15)
- Differential privacy (Opacus, ε=1.0)
- Gradient compression (top-k + quantization)
- HyperFL encoder for BFSI mode
- **Gate 2 criteria:** Gradient inversion test must fail

### Phase 4: Hub Integration (Days 16-20)
- Encryption, signing, upload/download
- Aggregation polling
- **Outputs:** Full round-trip with Hub

### Phase 5: Training Modes + Registry (Days 21-25)
- Standard, verify-only, HyperFL modes
- Pre-configured models (Mistral-7B, Llama-3.2-1B/3B)
- BYOM (bring your own model) support

### Phase 6: CLI + Testing + Docs (Days 26-30)
- `yenpus train`, `yenpus status` CLI
- 100% unit + integration tests
- README, API docs, performance benchmarks

### Phase 7: Design Partner Integration (Days 31-40)
- Real customer training (Leena AI + Keka)
- **Gate 3 criteria:** Adapter >= 5% above base on benchmark
- First revenue if Gate 3 passes

## Project Structure

```
yenpus/
  __init__.py              # yenpus.init(), yenpus.Job()
  auth.py                  # API key auth, JWT
  job.py                   # Job class
  adapter.py               # Adapter class
  hub_client.py            # HTTP + WebSocket client
  exceptions.py            # Error hierarchy
  models/
    __init__.py
    registry.py            # Model registry
    config.py              # Config, defaults
  trainer/
    __init__.py
    local_trainer.py       # HF Transformers + PEFT
    gradient_extractor.py  # Extract LoRA gradients
    round_manager.py       # Orchestrate rounds
  privacy/
    __init__.py
    dp_engine.py           # Opacus DP
    compressor.py          # Gradient compression
    hyper_encoder.py       # HyperFL encoder
  payload/
    __init__.py
    payload_generator.py   # ONNX fragment builder
    fragment_builder.py    # Build subgraph
  crypto/
    __init__.py
    encrypt.py             # AES-256-GCM
    sign.py                # HMAC-SHA256
  _version.py              # Version string

tests/
  test_*.py                # Unit tests
integration/
  test_*.py                # Integration tests

pyproject.toml
README.md
```

## Dependencies

- **torch**, **transformers**, **peft**, **opacus**, **onnx**, **onnxruntime**
- **cryptography**, **websockets**, **httpx**, **numpy**
- **Dev:** pytest, flake8, mypy

## Key Constraints

1. **Privacy First:** All DP + compression happens on Boundary 1 (customer machine). Raw gradients never leave encrypted.
2. **Local Independence:** Phases 0-3 work with ZERO Hub or device dependency. Can test locally.
3. **Gate Criteria:**
   - **Gate 1 (Week 2):** APK payload artifacts valid and reproducible.
   - **Gate 2 (Day 15):** Gradient inversion attack fails on DP-noised gradient.
   - **Gate 3 (Day 34):** Leena AI adapter >= 5% above base Mistral-7B on HR QA.
4. **Team Dependencies:**
   - Phases 0-3: No external dependencies.
   - Phase 4: Requires DevOps Phase 3 (Hub deployed).
   - Phase 7: Requires Mobile App Phase 4.7 (50 beta devices).

## Running Tests

```bash
pytest tests/                    # Unit tests
pytest tests/integration/        # Integration tests (needs local Hub)
pytest -v                        # Verbose
```

## Common Development Patterns

### Local Training (No Hub)
```python
trainer = LocalTrainer(model_id="mistral-7b", data_dir="./data")
for round_num in range(10):
    loss = trainer.train_epoch()
    grads = trainer.extract_gradients()
    # Apply local update
```

### With DP + Compression
```python
dp_engine = DPEngine(epsilon=1.0)
compressor = Compressor(top_k_percent=10)
noised_grads = dp_engine.add_noise(grads)
compressed = compressor.compress(noised_grads)
```

### With Hub Integration
```python
round_manager = RoundManager(job_id, hub_client)
result = round_manager.run_round(model, training_data)
# result contains aggregated gradient from Hub
```

## Design Decisions

- **LoRA over full fine-tune:** Rank=4-8, ~1-2% of total params. Reduces gradient size 40x.
- **Opacus for DP:** Industry standard, RDP accounting, configurable budget.
- **Top-k + INT8 compression:** 40x reduction, cosine >= 0.99 post-decompression.
- **AES-256-GCM + HMAC:** Defense against tampering and replay attacks.
- **WebSocket for aggregation polling:** Persistent connection, low latency.

## Privacy Modes

1. **Standard (default):** DP ε=1.0 + compression.
2. **HyperFL (BFSI):** Gradient → encoder → DP on encoding → Hub decodes.
3. **None (testing only):** Raw gradients, no DP or compression.

## Glossary

- **Boundary 1:** Customer's machine. Training data and local LoRA weights stay here.
- **Boundary 2:** Hub (YenPUs infrastructure). Aggregates encrypted gradients, never sees raw data.
- **Boundary 3:** Mobile devices. Execute burst-pause training, return results to Hub.
- **LoRA:** Low-Rank Adaptation. Fine-tune only small adapter matrices A, B.
- **DP:** Differential Privacy. Add Gaussian noise to gradients, ensure ε budget tracking.
- **Fragment:** ONNX subgraph of a LoRA layer for phone execution.
- **Round:** One full training cycle: local epoch → gradient extraction → DP → upload → aggregation → apply.

## Contact & Questions

- **Lead:** Python/ML Engineer
- **Tech Review:** Aligned to v5.0 architecture
- **Implementation Reference:** Impl v2.0 (Sections 2.1, 3, 7)
