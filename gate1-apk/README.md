# YenPUs Gate 1 — Mobile Runbook

Everything you need to build the APK, install it on your Samsung Galaxy, and run
the full Gate 1 validation loop end-to-end.

If this runbook feels light — that's on purpose. All the hard parts (math,
schemas, transport) are wired up. Your job is to build, install, tap.

---

## What You're About to Run

```
[LAPTOP]                       [HUB — laptop or EC2]              [YOUR PHONE]
                                                                       │
  scripts/push_gate1_       ─► POST /payloads/{job_id}      ─►         │
   payload.py                  (7 files stored)                        │
                                                                       │
                                                                       │◄── Tap "Run"
                              ◄── GET /payloads/{job_id}/*  ◄──────────┤
                                  (7 files downloaded)                 │
                                                                       │ Forward pass
                                                                       │ Backward pass
                                                                       │ Cosine sim
                                                                       │
                              ◄── POST /gate1/results     ◄────────────┤
                                  (pass/fail + metrics)                │
                                                                       ▼
  curl HUB/gate1/           ─► retrieve pass/fail                    Result on screen
   results/{job_id}
```

If cosine similarity ≥ **0.999** — Gate 1 passes.

---

## Prerequisites

- macOS or Linux laptop with Python 3.9+ and the `yenpus-sdk` repo cloned
- Android Studio Hedgehog (2023.1) or newer
- Samsung Galaxy phone with:
  - USB debugging enabled (Settings → Developer options → USB debugging)
  - USB cable that supports data (test with `adb devices` — if the phone shows,
    the cable is good)
- The Hub running somewhere reachable by the phone:
  - **Option A (dev):** laptop Hub + Android emulator: use `http://10.0.2.2:8000`
  - **Option B (real phone on same WiFi):** laptop Hub + `http://<laptop-ip>:8000`
  - **Option C (production POC):** EC2 Hub + `http://<ec2-ip>:8000`

---

## Step 1 — Start the Hub

From the `yenpus-sdk` repo root:

```bash
# One-time install (already done for the SDK)
pip install python-multipart

# Start Hub (foreground; leave it running)
uvicorn hub_server.main:app --host 0.0.0.0 --port 8000

# Sanity check from another terminal
curl http://127.0.0.1:8000/health
# → {"status":"ok","version":"0.1.0"}
```

Notes:
- `--host 0.0.0.0` makes it reachable from the phone (LAN or EC2). `--host 127.0.0.1`
  restricts to localhost — fine only for the Android emulator via `10.0.2.2`.

---

## Step 2 — Generate & Upload a Payload

```bash
python scripts/push_gate1_payload.py \
  --hub http://127.0.0.1:8000 \
  --job-id gate1-poc-test-001
```

You'll see something like:

```
Generating Gate 1 v2 payload → /tmp/gate1_a1b2c3
  lora_fragment          lora_fragment.onnx            13.5 KB
  a_weight               a_weight.bin                  24.0 KB
  ...
Uploading to Hub http://127.0.0.1:8000  (job_id=gate1-poc-test-001)
Response: {'status': 'stored', 'job_id': 'gate1-poc-test-001', ...}
```

Verify it's stored:

```bash
curl http://127.0.0.1:8000/payloads | python -m json.tool
```

---

## Step 3 — Build & Install the APK

### From Android Studio (recommended for first-time setup)

1. Open Android Studio → **File → Open** → select `gate1-apk/`
2. Wait for Gradle sync (5–10 min first time)
3. Plug in your phone via USB. Accept "Allow USB debugging?" on the phone.
4. Confirm phone appears in the toolbar device dropdown
5. Click ▶ Run → app builds and installs

### From command line

```bash
cd gate1-apk

# One-time: run tests (proves LoRA math is correct without a device)
./gradlew :app:test

# Install debug build on the connected phone
./gradlew :app:installDebug

# Then launch it manually (or from your app drawer):
adb shell am start -n ai.yenpus.gate1/.Gate1Activity
```

Watch logcat while it runs:

```bash
adb logcat -s "Gate1"
```

---

## Step 4 — Run the Validation on Device

On the phone, the app shows two text fields and a button:

1. **Hub URL** — set to whatever your Hub is reachable at from the phone.
   Examples:
   - `http://10.0.2.2:8000` (emulator only)
   - `http://192.168.1.42:8000` (laptop Hub, phone on same WiFi — find laptop IP with `ifconfig`)
   - `http://54.211.x.x:8000` (EC2)
2. **Job ID** — `gate1-poc-test-001` (or whatever you passed to `push_gate1_payload.py`)
3. Tap **Run Gate 1 Validation**

You should see, in order:
- "Pinging Hub…"
- "Downloading 1/7: manifest.json" … through 7/7
- "Validating on device…"
- "Uploading result…"
- **"Gate 1: PASS ✓"** in green (or FAIL in red)

Numbers displayed:
```
cosine        : 0.999XXX
max_abs_err   : ~1e-6
forward       : ~2–20 ms
backward      : ~5–40 ms
```

---

## Step 5 — Verify from the Laptop

```bash
curl http://127.0.0.1:8000/gate1/results/gate1-poc-test-001 | python -m json.tool
```

Response:
```json
{
  "job_id": "gate1-poc-test-001",
  "submissions": 1,
  "all_passed": true,
  "min_cosine": 0.99987,
  "max_cosine": 0.99987,
  "by_device": [
    {
      "device_model": "SM-S928B",
      "passed": true,
      "metrics": { ... }
    }
  ]
}
```

**That's Gate 1 POC end-to-end.**

---

## Troubleshooting

### "Cleartext HTTP not permitted"
Only accepts HTTP if it's in the network security config allowlist. For POC we
allowed all HTTP — but if you see this error, double-check `AndroidManifest.xml`
references `@xml/network_security_config`.

### `adb devices` shows nothing / "unauthorized"
- Toggle USB debugging off/on in Developer options
- Change USB mode on phone to "File transfer"
- On first plug-in, a dialog on the phone asks "Allow USB debugging?" — tap Allow
- Try `adb kill-server && adb start-server`

### Phone can't reach the Hub
- Confirm phone + laptop are on the same WiFi
- Find laptop IP: `ipconfig getifaddr en0` (macOS) or `hostname -I` (Linux)
- Confirm Hub is bound to `0.0.0.0`, not `127.0.0.1`
- Test from laptop: `curl http://<laptop-ip>:8000/health` — must work here too
- Firewall on laptop may block port 8000 — allow it temporarily

### Cosine similarity too low (< 0.999)
1. Check the logs — `adb logcat -s Gate1` — for the tensor stats. Compare
   `mean` and `std` of A, B, x, upstream, reference between phone and Python:
   ```python
   import numpy as np
   for name, shape in [("A", (768, 8)), ("B", (8, 768)), ("x", (128, 768))]:
       arr = np.fromfile(f"/tmp/gate1_v2/{name.lower()}_weight.bin" if name != "x"
                         else "/tmp/gate1_v2/activation_input.bin", dtype="<f4")
       print(f"{name}: mean={arr.mean():.4f} std={arr.std():.4f}")
   ```
2. If stats disagree → bin file corrupted in transit. Re-download from Hub.
3. If stats agree but cosine is still bad → math bug. Ping Chirag.

### App crashes on start
Usually a JNI issue with ONNX Runtime on unusual devices. For pure math
(what Gate 1 actually needs), we don't require ORT — only `LoRAMath` and
`BinTensorReader` are on the critical path. If ORT is causing problems,
skip the ORT session creation and it should still work.

---

## What's Inside (Component Map)

| Kotlin file | Job |
|---|---|
| `Gate1Activity.kt` | UI + orchestration |
| `HubClient.kt` | OkHttp client — health, download, submit |
| `Manifest.kt` | Data classes matching Python manifest.json |
| `BinTensorReader.kt` | Read `.bin` files as little-endian float32 |
| `LoRAMath.kt` | **The Gate 1 math** — forward + backward + cosine |
| `Gate1Validator.kt` | End-to-end pipeline (parse → read → compute → compare) |
| `OnnxForwardRunner.kt` | (Optional) ORT-Mobile cross-check for forward pass |

---

## What "PASS" Actually Proves

- Samsung Galaxy CPU can compute a LoRA gradient correctly
- Cosine similarity vs PyTorch autograd ≥ 0.999
- End-to-end plumbing works: SDK → Hub → phone → Hub
- Reproducible: same payload → same gradient hash

That's **Gate 1**. Everything else (multi-device, real Mistral-7B, DP noise on
device, encryption) comes in later phases.

---

## Contact

If you get stuck for more than 2 hours on any single step, ping Chirag.
Debugging Android by yourself is a waste of time when the math is already known-good.
