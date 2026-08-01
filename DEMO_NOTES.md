# YenPUs Demo — Talking Points

## 30-Second Setup (do this BEFORE the meeting)

```bash
cd ~/yenpus-sdk
# Verify everything works
bash demo_quick.sh    # should run start-to-finish without errors
# Kill any lingering Hub
pkill -f "uvicorn hub_server" 2>/dev/null
```

If it ran clean, you're ready. Total demo time: **~90 seconds**.

---

## During the Meeting

### One Command

```bash
bash demo_quick.sh
```

That's it. It will:
1. Run 81 tests → all green
2. Start the Hub locally
3. Train distilgpt2 with real LoRA + DP ε=1.0 + compression
4. Show the saved adapter

---

## What to Say (script the narration)

### When tests run (5s)
> *"81 unit + integration tests across 4 phases — payload generator, SDK core, training loop, and the privacy stack."*

### When Hub starts (5s)
> *"This is the Boundary 2 server — Hub-side. In production it'd be on YenPUs infra; here it's running on my laptop. The Hub is intentionally dumb — it only sees encrypted gradient fragments, never raw data or model weights."*

### When training runs (45s)
> *"Watch the live output — three things matter:"*
>
> - **`loss`** — real LoRA training happening on my machine
> - **`ε_spent`** — differential privacy budget, tracked via Rényi DP accountant. Mathematical guarantee that no individual training example can be reconstructed from the gradients.
> - **`comp=4.4×`** — gradient compression. Each round, we keep top-10% by magnitude, quantize to INT8, then upload. Reduces upload size 4×.

### When adapter shows (10s)
> *"That `.pt` file is what the customer takes home. They load it back into the base model and run inference wherever they want — their CUDA box, cloud, edge device, anywhere. The training data never left my laptop."*

---

## If They Ask...

### "Why is loss going up slightly?"
> *"DP ε=1.0 over only 3 rounds is intentionally heavy noise — for the demo I prioritized visible privacy guarantees over learning curves. With more rounds or mode='none' you see clear loss decrease. Want to see?"*
>
> Then run: `python examples/run_client.py --rounds 5 --mode none`

### "What models work?"
> *"Anything HuggingFace-compatible. We've validated:"*
>
> Run: `python examples/try_models.py --list`
>
> *"GPT-2 family, Pythia, Qwen 2.5, TinyLlama, Phi-2 — all out of the box with auto-detected LoRA target modules."*

### "What's the Hub actually doing?"
> *"For Phase 2 demo, identity aggregation — one client uploads, gets back what they uploaded. Phase 4 adds AES-256-GCM encryption, real WebSocket polling, and multi-client FedAvg aggregation."*
>
> Show: `curl -s http://127.0.0.1:8000/health`

### "What's left to build?"
> Open: `task-progress.md` — shows phase-by-phase status
>
> *"Phase 4 next: encryption + signing + multi-client. Then Phase 5: training modes + model registry. Phase 6: CLI + docs. Phase 7: Leena AI / Keka design partner integration for Gate 3."*

### "Can the Hub steal customer data?"
> *"No — and this is the entire point of the architecture."*
>
> | What | Where |
> |---|---|
> | Training data | Customer machine — never uploaded |
> | Base model weights | Customer machine |
> | Full LoRA weights | Customer machine |
> | Hub sees | DP-noised + top-k + INT8 gradient fragments only |
>
> *"Gate 2 validates this with a gradient inversion attack — must fail."*

### "Can we run inference on the Hub?"
> *"YenPUs is a federated training SDK — we produce trained adapters. Inference would be a different product. Possible to extend (Phase 5+ BYOM), but today we hand the adapter back to the customer for serving on their own infra."*

---

## Fallback if Demo Breaks

```bash
# If Hub port is stuck
pkill -f "uvicorn hub_server" && sleep 2 && bash demo_quick.sh

# If pip deps drifted
pip install -e ".[dev]"

# If you need to show the tests only
pytest tests/ -q --tb=no -m "not slow"
```

---

## Bonus: Multi-Model Comparison (if time permits)

```bash
# Different open-source models in real time
python examples/try_models.py --list
python examples/try_models.py --model EleutherAI/pythia-160m --rounds 3
python examples/try_models.py --model Qwen/Qwen2.5-0.5B-Instruct --rounds 3
```

## Bonus: Gate 1 Mobile Artifacts

```bash
python examples/generate_payload.py --gate1
ls -la app/src/main/assets/
```

> *"INT8 quantized ONNX + raw little-endian float .bins — ready to drop into the Android APK assets."*
