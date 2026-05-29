# YenPUs Python SDK — Task Progress

**Project:** YenPUs Python SDK (Distributed Mobile Training)
**Engineer:** Chirag Rajput
**Updated:** 2026-05-29
**Timeline:** 8 weeks · 40 working days · 74 tasks

---

## Overall Progress

| Phase | Days | Status | Tasks |
|---|---|---|---|
| Phase 0 — Payload Generator | Days 1–2 | ✅ Complete | 3/3 |
| Phase 1 — SDK Core | Days 3–5 | ✅ Complete | 8/8 |
| Phase 2 — Local Training Loop | Days 6–10 | 🔲 Not started | 0/? |
| Phase 3 — Privacy Foundation | Days 11–15 | 🔲 Not started | 0/? |
| Phase 4 — Hub Integration | Days 16–20 | 🔲 Not started | 0/? |
| Phase 5 — Training Modes + Registry | Days 21–25 | 🔲 Not started | 0/? |
| Phase 6 — CLI + Testing + Docs | Days 26–30 | 🔲 Not started | 0/? |
| Phase 7 — Design Partner Integration | Days 31–40 | 🔲 Not started | 0/? |

---

## Phase 0 — Payload Generator ✅ Complete

**Goal:** Build reusable test artifacts for Gate 1 APK validation.
**Commit:** `58d1f48`

### Tasks

- [x] **T0.1** Create `yenpus/payload/fragment_builder.py`
  - `LoRAFragmentBuilder` class
  - Builds ONNX subgraph for LoRA forward pass: `y = x @ W_down @ W_up * scale`
  - Configurable rank and alpha; ONNX opset 13; mobile-compatible

- [x] **T0.2** Create `yenpus/payload/payload_generator.py`
  - `PayloadGenerator` class with fixed-seed reproducibility
  - Synthetic mode (no model downloads) for fast CI
  - Generates three artifacts:
    - `fragment.onnx` — ~24 KB ONNX LoRA subgraph
    - `activation_input.pt` — ~770 KB test activations `[batch=2, seq=128, dim=768]`
    - `reference_gradient.pt` — ~14 KB ground-truth gradient via PyTorch autograd
  - `verify_artifacts()` validates ONNX + tensor integrity via onnxruntime

- [x] **T0.3** Unit tests — `tests/test_payload.py` (7 tests, all passing)
  - ONNX construction and export/load
  - Weight extraction from PEFT layers
  - Artifact generation, reproducibility, dimension checks, verification

### Gate 1 Readiness
- [x] ONNX fragment valid and loadable by onnxruntime
- [x] Activation tensor shapes correct `[2, 128, 768]`
- [x] Reference gradient reproducible across runs with same seed

---

## Phase 1 — SDK Core ✅ Complete

**Goal:** Build the customer-facing API (`yenpus.init()`, `yenpus.Job`, `yenpus.Adapter`).

### Tasks

- [x] **T1.1** `yenpus/auth.py` — `AuthManager`
  - API key validation (must start with `yen_`)
  - JWT token lifecycle with async refresh and thread-safe lock
  - 5-minute pre-expiry refresh window
  - *(Mock HTTP: real `/api/v1/auth/verify` wired in Phase 4)*

- [x] **T1.2** `yenpus/config.py` — `Config` dataclass
  - Fields: `api_key`, `hub_url`, `ws_url`, `request_timeout`, `max_retries`, `retry_backoff_factor`
  - `from_env()` classmethod reads `YENPUS_API_KEY`, `YENPUS_HUB_URL`, etc.
  - `__post_init__` validation raises `ConfigError` on bad input
  - Global `set_config()` / `get_config()` accessors

- [x] **T1.3** `yenpus/hub_client.py` — `HubClient` + `HubWebSocket`
  - `HubClient`: `httpx.AsyncClient` with exponential backoff retry, auth header injection
  - `HubWebSocket`: `asyncio.Future` keyed by `request_id` for request/response correlation
  - *(Mock WebSocket: real `websockets` connection wired in Phase 4)*

- [x] **T1.4** `yenpus/exceptions.py` — Exception hierarchy
  - `YenPUsError` base with `code` + `request_id` fields
  - Subclasses: `AuthError`, `JobError`, `PrivacyError`, `CompilationError`, `TimeoutError`, `HubConnectionError`, `ConfigError`

- [x] **T1.5** `yenpus/models/config.py` — Model registry
  - `ModelConfig` dataclass with validation
  - Pre-configured: `mistral-7b-instruct`, `llama-3.2-1b`, `llama-3.2-3b`, `phi-3-mini`
  - `get_model_config(name)` raises descriptive error for unknown models
  - `MODEL_REGISTRY` dict for iteration

- [x] **T1.6** `yenpus/job.py` — `Job` class
  - Accepts: `model`, `dataset`, `epsilon`, `rank`, `alpha`, `target_modules`, `mode`, `seed`
  - `__post_init__`: validates epsilon > 0, mode ∈ {standard, hyperfl, none}, dataset path; applies model-registry defaults for rank/alpha/target_modules; BYOM (unknown model) support
  - Auto-generates `job_id` (UUID hex)
  - `async train(rounds, epochs_per_round, callback)` — runs local training loop, tracks ε per round, prints live progress
  - `status()` returns job metadata dict
  - *(Training gradients simulated in Phase 1; real LocalTrainer wired in Phase 2)*

- [x] **T1.7** `yenpus/adapter.py` — `Adapter` class
  - Fields: `job_id`, `model_id`, `model_name`, `rounds_completed`, `epsilon_used`, `rank`, `alpha`, `created_at`, `weights`, `weights_path`
  - `save(output_dir)` — writes `adapter_<job_id>.pt` + `adapter_<job_id>.json` metadata
  - `load(path)` classmethod — deserializes weights + metadata
  - `summary()` — formatted multi-line string for logging/printing

- [x] **T1.8** `yenpus/__init__.py` — top-level namespace
  - `yenpus.init(api_key, hub_url)` — initialises `AuthManager`, `HubClient`, `HubWebSocket`
  - Exports: `Job`, `Adapter`, `Config`, exception classes, accessor functions

### Unit Tests — Phase 1

- [x] `tests/test_job.py` — 16 tests
  - Job creation with registry defaults and custom params
  - BYOM model defaults
  - Validation: invalid epsilon, invalid mode, missing dataset
  - `train()`: returns Adapter, ε tracking, callback invocation, ConfigError guard
- [x] `tests/test_adapter.py` — 9 tests
  - Save creates `.pt` and `.json` files
  - Load round-trip preserves all fields and weights
  - Missing file / missing metadata error handling
  - `summary()` content, `repr()`

---

## Test Results (as of 2026-05-29)

```
pytest tests/ -m "not slow" -v

tests/test_adapter.py::TestAdapterSaveLoad::test_save_creates_files          PASSED
tests/test_adapter.py::TestAdapterSaveLoad::test_load_round_trip             PASSED
tests/test_adapter.py::TestAdapterSaveLoad::test_load_weights_preserved      PASSED
tests/test_adapter.py::TestAdapterSaveLoad::test_save_creates_output_dir     PASSED
tests/test_adapter.py::TestAdapterSaveLoad::test_load_missing_file_raises    PASSED
tests/test_adapter.py::TestAdapterSaveLoad::test_load_missing_metadata_raises PASSED
tests/test_adapter.py::TestAdapterSaveLoad::test_weights_path_set_after_save PASSED
tests/test_adapter.py::TestAdapterSummary::test_summary_contains_key_fields  PASSED
tests/test_adapter.py::TestAdapterSummary::test_repr                         PASSED
tests/test_job.py::TestJobCreation::test_valid_job_creation                  PASSED
tests/test_job.py::TestJobCreation::test_job_id_is_autogenerated             PASSED
tests/test_job.py::TestJobCreation::test_custom_rank_and_alpha               PASSED
tests/test_job.py::TestJobCreation::test_llama_model                         PASSED
tests/test_job.py::TestJobCreation::test_byom_model_uses_defaults            PASSED
tests/test_job.py::TestJobCreation::test_invalid_epsilon_raises              PASSED
tests/test_job.py::TestJobCreation::test_negative_epsilon_raises             PASSED
tests/test_job.py::TestJobCreation::test_invalid_mode_raises                 PASSED
tests/test_job.py::TestJobCreation::test_missing_dataset_raises              PASSED
tests/test_job.py::TestJobCreation::test_validate_dataset_false_skips_check  PASSED
tests/test_job.py::TestJobCreation::test_status_returns_dict                 PASSED
tests/test_job.py::TestJobTrain::test_train_raises_without_init              PASSED
tests/test_job.py::TestJobTrain::test_train_returns_adapter                  PASSED
tests/test_job.py::TestJobTrain::test_train_epsilon_tracking                 PASSED
tests/test_job.py::TestJobTrain::test_train_invalid_rounds                   PASSED
tests/test_job.py::TestJobTrain::test_train_callback_called                  PASSED
tests/test_payload.py::TestLoRAFragmentBuilder::test_lora_fragment_construction PASSED
tests/test_payload.py::TestLoRAFragmentBuilder::test_onnx_export_and_load    PASSED
tests/test_payload.py::TestLoRAFragmentBuilder::test_lora_weights_extraction PASSED
tests/test_payload.py::TestPayloadGenerator::test_synthetic_fragment_generation PASSED
tests/test_payload.py::TestPayloadGenerator::test_artifact_reproducibility   PASSED
tests/test_payload.py::TestPayloadGenerator::test_artifact_dimensions        PASSED
tests/test_payload.py::TestPayloadGenerator::test_artifact_verification      PASSED

32 passed, 1 deselected in 4.11s
```

**32 / 32 tests passing. 0 failures.**

---

## Codebase Stats

| Metric | Value |
|---|---|
| SDK source files | 16 Python files |
| Test files | 3 |
| Total tests | 32 |
| Lines of code (SDK) | ~1,290 |
| Examples | 2 (`generate_payload.py`, `quickstart.py`) |

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| LoRA rank=4–8 by default | ~1–2% of total params; reduces gradient size 40× |
| ONNX opset 13 | Wide mobile compatibility; supported by onnxruntime mobile |
| Fixed seed in PayloadGenerator | Ensures CI produces identical artifacts every run |
| `async def train()` | Future-proofs for Hub I/O in Phase 4 without API change |
| BYOM support from Day 1 | Unknown model names fall back to sensible LoRA defaults |
| Mock auth + WebSocket | Phases 0–3 work with zero Hub dependency per project spec |

---

## What's Stubbed (Wired in Later Phases)

| Stub | Location | Wired in |
|---|---|---|
| Real HTTP auth (`POST /api/v1/auth/verify`) | `auth.py:verify_api_key` | Phase 4 |
| Real WebSocket connection | `hub_client.py:HubWebSocket.connect` | Phase 4 |
| Real LoRA gradient computation | `job.py:train` (simulated loss) | Phase 2 |
| DP noise + compression | `privacy/` (empty) | Phase 3 |
| AES-256-GCM encryption | `crypto/` (empty) | Phase 4 |
| CLI (`yenpus train`, `yenpus status`) | not yet created | Phase 6 |

---

## How to Run

```bash
# Install
pip install -e ".[dev]"

# Run all tests
pytest tests/ -m "not slow" -v

# Run local demo (end-to-end)
python examples/quickstart.py

# Generate Gate 1 APK payloads
python examples/generate_payload.py --output-dir ./payloads
```

---

## Next Up — Phase 2: Local Training Loop (Days 6–10)

- [ ] `yenpus/trainer/local_trainer.py` — HuggingFace Transformers + PEFT LoRA training
- [ ] `yenpus/trainer/gradient_extractor.py` — extract LoRA A/B gradients after backward pass
- [ ] `yenpus/trainer/round_manager.py` — orchestrate multi-round training loop
- [ ] Wire `LocalTrainer` into `Job.train()` replacing simulated loss
- [ ] Unit + integration tests for local training (no Hub dependency)
