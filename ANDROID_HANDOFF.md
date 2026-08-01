# Gate 1 — Android Handoff Brief

Everything you need to build the Android side. Python SDK + Hub are done and
tested. Your job is the APK.

---

## What Gate 1 Proves (In One Line)

> The phone can correctly compute a LoRA gradient — cosine similarity ≥ 0.999
> vs the PyTorch autograd reference.

That's the only pass criterion. Nothing about performance, no real LLM,
no NPU. Pure math validation.

---

## What's Ready on My Side

### Python SDK — `payload_generator.py`
- Generates the 7-file Gate 1 payload from a single command
- Same seed → byte-identical output every run (reproducibility guaranteed)
- INT8-quantized ONNX + raw little-endian float32 `.bin` files
- Math verified against PyTorch autograd → cosine 1.000000, error ~1e-6

### FastAPI Hub (`hub_server/`)
- 7 new endpoints wired + tested locally
- Filesystem-backed storage (no DB) — good enough for POC
- Not yet deployed to AWS; runs on my laptop for now
- CORS wide open (POC only)

### Kotlin Scaffold (`gate1-apk/`)
- Full Android Studio project already laid out
- All Kotlin components written and math-verified
- **You can start from this scaffold — or rebuild if you prefer.**
  Everything below tells you the contract regardless.

---

## The 7-File Payload

Every payload is a matched set produced by one generator run. They share a
`set_id` in the manifest — verify it in the APK to catch mismatched files.

| File | Shape | Purpose |
|---|---|---|
| `manifest.json` | JSON | Shapes, dtypes, tolerance, hashes |
| `lora_fragment.onnx` | INT8 ONNX opset 13 | The LoRA layer graph |
| `a_weight.bin` | `[in_features, rank]` | LoRA A matrix |
| `b_weight.bin` | `[rank, out_features]` | LoRA B matrix |
| `activation_input.bin` | `[batch, seq, in_features]` | Input to forward pass |
| `upstream_grad.bin` | `[batch*seq, out_features]` | dL/doutput (from downstream) |
| `reference_gradient.bin` | `[rank, out_features]` | Ground-truth dL/dB from PyTorch |

**All `.bin` files are raw little-endian float32, row-major, no header.**

Read them in Kotlin:
```kotlin
val bytes = file.readBytes()
val floats = FloatArray(bytes.size / 4)
ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(floats)
```

For POC defaults: `in_features=768, out_features=768, rank=8, alpha=16.0,
batch=1, seq=128`. The manifest is authoritative — always read shapes from it.

---

## Hub API Contract

Base URL depends on where the Hub is running:
- Emulator + Hub on my laptop: `http://10.0.2.2:8000`
- Real device + Hub on my laptop (same WiFi): `http://<my-lan-ip>:8000`
- Later, when deployed: `http://<ec2-ip>:8000`

### `GET /health`
Sanity check. Returns `{"status":"ok","version":"0.1.0"}`.

### `GET /payloads/{job_id}/{filename}`
Download one of the 7 files. `filename` must be one of:
`manifest.json | lora_fragment.onnx | a_weight.bin | b_weight.bin |
activation_input.bin | upstream_grad.bin | reference_gradient.bin`.

Returns 200 with the file bytes, or 404 if missing.

### `POST /gate1/results`
Upload the pass/fail result after validation. Body:

```json
{
  "job_id": "gate1-poc-test-001",
  "device_id": "unique-per-install",
  "device_model": "SM-S928B",
  "android_version": "14",
  "passed": true,
  "metrics": {
    "cosine_similarity": 0.99987,
    "max_abs_error": 0.0023,
    "forward_time_ms": 12.4,
    "backward_time_ms": 35.7,
    "total_time_ms": 48.1
  },
  "gradient_hash_sha256": "hex-string-of-computed-dL-dB"
}
```

Returns `{"status":"recorded",...}` on success, 400 if the job_id doesn't
exist on the Hub.

### `GET /gate1/results/{job_id}`
For me to verify from the laptop. Not something the APK calls.

---

## The Math the APK Needs to Implement

This is the *only* math that matters. Everything else is plumbing.

### Forward pass
```
intermediate = activation_input @ A                # [bs, rank]
output       = intermediate    @ B * scale         # [bs, out]
```

where `bs = batch * seq`, `scale = alpha / rank`.

### Backward pass — compute dL/dB
```
dL/dB = intermediateᵀ @ upstream_grad * scale       # [rank, out]
```

That's it. `dL/dB` is what you compare against `reference_gradient.bin`.

### Comparison
```
cosine = dot(dL/dB.flat, reference.flat) /
         (|dL/dB.flat| * |reference.flat|)
```

**PASS if `cosine >= manifest.tolerance.cosine_similarity_min` (0.999 by default).**

### Two edge cases in the math

- `A` is stored as `[in, rank]` row-major. When you do `activation @ A`, you're
  doing a standard `matmul(bs×in, in×rank) -> bs×rank`. Nothing tricky.
- For `intermediateᵀ @ upstream`, we need
  `dB[i,j] = Σ_p intermediate[p, i] * upstream[p, j]`. Either
  transpose-then-matmul, or write a specialized loop. Whichever's faster.

I've cross-checked this math against PyTorch autograd — cosine = 1.000, max
absolute error = 1.37e-6 (which is just float32 precision noise). If your
Kotlin math is correct, you will get cosine ≥ 0.999.

---

## APK Flow

1. Take Hub URL and Job ID as user input (two text fields + a Run button is
   enough — no need for pretty UI)
2. `GET /health` — verify Hub reachable
3. Download all 7 files to app storage
4. Parse manifest, validate shapes match
5. Read the 5 float32 `.bin` files
6. Run forward pass on device (CPU is fine, no ORT required)
7. Run backward pass on device
8. Compute cosine similarity vs `reference_gradient.bin`
9. Show PASS/FAIL on screen with numbers
10. `POST /gate1/results` with the result

**On a Samsung Galaxy S24, expected total time is ~50 ms for the math itself.
Downloading is the bulk of wall-clock time.**

---

## What I Suggest You Reuse

The scaffold at `gate1-apk/` already has:

- **`LoRAMath.kt`** — forward + backward + cosine (verified against Python)
- **`BinTensorReader.kt`** — little-endian float32 reader
- **`Manifest.kt`** — data classes matching the JSON schema
- **`HubClient.kt`** — OkHttp client with all 3 calls
- **`Gate1Validator.kt`** — end-to-end pipeline glue
- **`Gate1Activity.kt`** — minimal UI
- **JVM unit tests** for the math — you can run `./gradlew :app:test` without
  a device to sanity-check

**Feel free to use this as-is, refactor, or rebuild in your preferred
architecture (MVVM / Compose / whatever).** The math + API contract are the
only hard constraints.

If you use the scaffold, `gate1-apk/README.md` walks through setup step by
step (Android Studio version, SDK levels, JDK, Gradle, etc.).

---

## Local Testing Setup (Since Hub Isn't on AWS Yet)

For now, we'll run the Hub on my laptop and you'll point the APK to my IP.

### Option 1: You test on the Android emulator
- I run the Hub on my laptop: `uvicorn hub_server.main:app --host 0.0.0.0 --port 8000`
- The emulator reaches my laptop's localhost via the magic IP `10.0.2.2`
- Hub URL in the app: `http://10.0.2.2:8000`
- Only works if we're on the same machine — probably not useful for you

### Option 2: You test on a real phone on same WiFi (recommended)
- I run the Hub: `uvicorn hub_server.main:app --host 0.0.0.0 --port 8000`
- I find my LAN IP: `ipconfig getifaddr en0` (macOS) — e.g. `192.168.1.42`
- I make sure my firewall allows port 8000
- You put your phone on the same WiFi
- Hub URL in the app: `http://192.168.1.42:8000` (my actual IP)
- I generate a payload for you: `python scripts/push_gate1_payload.py --job-id gate1-<yourname>-001`
- Job ID in the app: `gate1-<yourname>-001`
- Tap Run

### Option 3: I run Hub, we screen-share and iterate
- Fastest during initial integration
- I control the payloads, you control the phone
- Once we've done one green run, you can iterate solo

---

## What "Green" Looks Like

On the phone:
```
Gate 1: PASS ✓
cosine        : 0.9998xx
max_abs_err   : ~1e-6
forward       : ~5–20 ms
backward      : ~10–40 ms
```

On my laptop (verification):
```
curl http://localhost:8000/gate1/results/gate1-yourname-001
# → {"passed": true, "min_cosine": 0.9998, "by_device": [...]}
```

If cosine < 0.999 — likely a math bug or a shape mismatch. First thing to
check is the tensor stats (`mean`, `std`, `min`, `max`) — I'll share Python
values you can diff against.

---

## Timeline & Coordination

- **Week 1 (this week):** you get the emulator or real device running with
  a "hello world" APK that just does `GET /health` and displays the response
- **Week 2:** hook up file download + manifest parsing, display file sizes on
  screen
- **Week 3:** forward pass + backward pass math, first PASS on device
- **Week 4:** result upload + polish + demo
- **Weeks 5+:** deploy Hub to AWS, retest end-to-end, cross-device coverage

I'll deploy to AWS around Week 3 so you can test from anywhere without needing
to be on my WiFi.

---

## What NOT to Worry About Yet (Explicitly Out of Scope for Gate 1)

- HTTPS / cert pinning
- Auth on Hub endpoints
- Signed reports (ed25519)
- NPU / GPU acceleration
- Multi-device coordination
- ORT Mobile — pure Kotlin math is enough for Gate 1
- Real Mistral-7B — Gate 1 uses synthetic weights. Mistral comes later.

---

## Ping Me When…

- You've built the project and want a first payload
- Cosine similarity is < 0.999 — I'll help diff the tensors
- Anything looks weird in the manifest or file shapes
- You want me to add fields to the result POST body

I'm going to focus on:
- Deploying Hub to AWS (Week 3ish)
- Adding a "verifier" Python tool that prints intermediate tensors so you
  can compare your Kotlin output line-by-line with Python

Everything you need to start is in `gate1-apk/` and this doc.
