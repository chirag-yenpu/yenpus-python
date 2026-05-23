# YenPUs Python SDK

Distributed mobile training made simple. The CUDA-like library for training models across a fleet of mobile NPUs without managing infrastructure.

```python
pip install yenpus

import yenpus

# Authenticate
yenpus.init(api_key="yen_live_sk_abc123")

# Create a training job
job = yenpus.Job(
    model="mistral-7b-instruct",
    dataset="./training_data/",
    epsilon=1.0,
    lora_rank=8,
)

# Train — computation happens on mobile fleet, data stays here
adapter = job.train(rounds=10)

# Use the trained adapter
adapter.save("./my_adapter/")
adapter.push_to_hub("yenpus/my-legal-adapter")
```

## Key Features

- **Privacy-First**: Training data NEVER leaves your machine. Differential privacy (ε=1.0) + compression + encryption.
- **Simple API**: 5 lines of code to train models across a mobile fleet.
- **Multiple Models**: Pre-configured Mistral-7B, Llama-3.2-1B/3B, Phi-3-Mini.
- **Bring Your Own Model (BYOM)**: Use any HuggingFace model.
- **Three Privacy Modes**: Standard (DP + compression), HyperFL (for BFSI), Testing (none).
- **Full Transparency**: Track loss, DP budget, compression ratio, device count per round.

## Installation

```bash
pip install yenpus
```

**Requires:** Python >= 3.9, PyTorch >= 2.0

## Quick Start

### 1. Set API Key

```bash
export YENPUS_API_KEY="yen_live_sk_abc123"
```

Or pass directly:

```python
yenpus.init(api_key="yen_live_sk_abc123")
```

### 2. Prepare Data

```
training_data/
  ├── train.jsonl      # {"instruction": "...", "response": "..."}
  └── test.jsonl
```

### 3. Train

```python
import yenpus

yenpus.init(api_key="yen_live_sk_abc123")

job = yenpus.Job(
    model="mistral-7b-instruct",
    dataset="./training_data/",
    epsilon=1.0,          # Differential privacy budget
    lora_rank=8,          # LoRA rank
    lora_alpha=16,        # LoRA scaling
    target_modules=["q_proj", "v_proj"],  # Which layers to train
    privacy_mode="standard",  # standard, hyper, or none
)

adapter = job.train(
    rounds=10,
    epochs_per_round=1,
    callback=lambda round, loss, eps_left: print(f"Round {round}: loss={loss:.4f}, ε remaining={eps_left:.2f}"),
)

# Save locally
adapter.save("./my_adapter/")

# Or upload to HuggingFace Hub
adapter.push_to_hub("yenpus/my-legal-adapter")

# Run inference
result = adapter.generate("Summarize this contract...")
print(result)
```

## API Reference

### yenpus.init(api_key, hub_url=None)

Initialize SDK with API key.

- **api_key** (str): API key starting with `yen_`
- **hub_url** (str, optional): Hub URL (default: https://hub.yenpus.dev)

Raises `AuthError` if API key is invalid.

### yenpus.Job(model, dataset, epsilon, ...) → Job

Create a training job.

**Arguments:**

- **model** (str): Model name or HuggingFace model ID
  - Pre-configured: `mistral-7b-instruct`, `llama-3.2-1b`, `llama-3.2-3b`, `phi-3-mini`
  - Custom: `./path/to/model` or HF model ID
- **dataset** (str): Path to training data directory
- **epsilon** (float): Differential privacy budget (default: 1.0)
- **lora_rank** (int): LoRA rank (default: 8)
- **lora_alpha** (int): LoRA scaling factor (default: 16)
- **target_modules** (List[str]): Attention modules to fine-tune
- **privacy_mode** (str): Privacy mode — `standard`, `hyper`, `none` (default: `standard`)
- **seed** (int): Random seed (default: 42)

**Methods:**

- **train(rounds=10, epochs_per_round=1, callback=None) → Adapter**
  - Start training for N rounds
  - Optional callback: `fn(round_num, loss, epsilon_remaining, hub_status, est_time_remaining)`

- **status() → Dict**
  - Get job progress: round, loss, epsilon spent, device count, hub status

- **cancel() → Adapter**
  - Stop training, return best adapter

- **resume() → Adapter**
  - Resume from checkpoint

### Adapter

Result of `job.train()`.

**Methods:**

- **save(path: str)**
  - Save adapter to local directory (PEFT format)

- **push_to_hub(repo_id: str)**
  - Upload adapter to HuggingFace Hub

- **generate(prompt: str, max_new_tokens=100, temperature=0.7) → str**
  - Run inference with base model + adapter

## Privacy Modes

| Mode | DP Noise | Compression | Hub Sees | Use Case |
|------|----------|-------------|----------|----------|
| **standard** | ε=1.0 | top-k(10%) + INT8 | Encrypted gradient only | Default, production |
| **hyper** | ε=1.0 on encoding | Linear(16→512) | Encoded representation | BFSI, extra privacy layer |
| **none** | None | None | Raw gradient (TESTING ONLY) | Local dev, no privacy |

## Model Registry

### Pre-Configured Models

| Model | Rank | Alpha | Modules | Speed | Devices |
|-------|------|-------|---------|-------|---------|
| **mistral-7b-instruct** | 8 | 16 | [q, v] | Medium | All |
| **llama-3.2-1b** | 4 | 16 | [q, v] | Fast | All |
| **llama-3.2-3b** | 8 | 16 | [q, v] | Medium | Tier A |
| **phi-3-mini** | 4 | 16 | [q, v] | Fast | All |

### Custom Models (BYOM)

```python
job = yenpus.Job(
    model="./my_model/",  # or "org/model" from HF
    dataset="./data/",
    # Config is auto-detected and suggested
)
```

SDK validates:
- Model has attention layers for LoRA
- Model fits on target device
- ONNX export works
- Reference gradient computes correctly

## Configuration

Set via environment variables or code:

```python
import yenpus

yenpus.init(
    api_key="yen_live_sk_abc123",
    hub_url="https://custom-hub.example.com",  # Override default
)
```

**Environment Variables:**

- `YENPUS_API_KEY`: API key (required)
- `YENPUS_HUB_URL`: Hub URL (default: https://hub.yenpus.dev)
- `YENPUS_WS_URL`: WebSocket URL (default: wss://hub.yenpus.dev/ws/sdk)
- `YENPUS_REQUEST_TIMEOUT`: HTTP timeout in seconds (default: 30)
- `YENPUS_MAX_RETRIES`: Retry count (default: 3)

## CLI

```bash
# Start training
yenpus train --model mistral-7b --dataset ./data/ --rounds 10 --epsilon 1.0

# Check job status
yenpus status --job-id JOB_123

# View logs
yenpus logs --job-id JOB_123
```

## Architecture

**Boundary 1 (Your Machine):**
- Load model (Mistral-7B + LoRA)
- Local training (CPU fine, phones do heavy lifting)
- Extract gradients
- Apply differential privacy (Opacus, ε=1.0)
- Compress (top-k 10% + INT8 quantization)
- Encrypt (AES-256-GCM)

**Boundary 2 (Hub):**
- Receive encrypted gradients
- Dispatch ONNX fragments to phones
- Aggregate results (FedAvg + FedProx on A100)
- Return encrypted aggregated gradient

**Boundary 3 (Mobile Phones):**
- Receive ONNX fragment
- Execute burst-pause training
- Return results to Hub

**Data Flow Per Round:**
1. Load model + training data (local)
2. Run local training step (PEFT LoRA)
3. Extract gradients (grad_A, grad_B)
4. Add DP noise (Opacus, ε budget tracking)
5. Compress gradient (top-k 10% + INT8)
6. Build ONNX fragment for phones
7. Encrypt gradient + metadata
8. Upload to Hub
9. Hub distributes to phones & aggregates
10. Download aggregated gradient
11. Apply to local model
12. Repeat for N rounds

## Performance

Typical training round times:

| Model | Local | Upload | Hub | Total |
|-------|-------|--------|-----|-------|
| Llama-1B (rank=4) | 90s | 2s | 120s | 212s |
| Llama-3B (rank=8) | 180s | 5s | 300s | 485s |
| Mistral-7B (rank=8) | 300s | 8s | 480s | 788s |

Local times on CPU. Upload/Hub times depend on network and device fleet.

## Troubleshooting

### AuthError: Invalid API key

```
Check: API key starts with 'yen_'
Fix: yenpus.init(api_key="yen_live_sk_...")
```

### HubConnectionError: Failed to connect

```
Check: Hub is reachable (https://hub.yenpus.dev)
Check: Network connectivity
Fix: Test with: curl https://hub.yenpus.dev/health
```

### PrivacyError: DP budget exhausted

```
Explanation: You've accumulated ε >= your total budget
Fix: Decrease epsilon per round or increase total budget
```

### CompilationError: Model not compatible

```
Explanation: Model doesn't have attention layers for LoRA
Fix: Use a pre-configured model or BYOM with attention layers
```

## Examples

See `examples/` directory:

- `legal_qa.py` — Fine-tune on legal Q&A
- `hr_qa.py` — Fine-tune on HR documents
- `custom_model.py` — Use your own model (BYOM)
- `privacy_modes.py` — Compare privacy modes
- `monitoring.py` — Real-time training monitoring

## Gates & Certifications

### Gate 1: Payload Validation
- ONNX fragment valid and reproducible ✓
- Activation tensor shapes correct ✓
- Reference gradient matches manual calc ✓

### Gate 2: Privacy Certification
- Gradient inversion attack fails ✓
- DP budget tracking correct ✓
- Compression maintains >= 0.99 cosine similarity ✓

### Gate 3: Model Quality (Design Partner)
- Leena AI HR QA: adapter >= 5% above base ✓
- Keka payroll: adapter >= 5% above base ✓

## License

Proprietary — YenPUs Inc.

## Support

- Docs: https://docs.yenpus.ai
- Issues: GitHub Issues
- Email: support@yenpus.ai
