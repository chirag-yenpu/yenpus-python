# YenPUs Gate 1 — End-to-End Runbook

**One document. Zero to Gate 1 PASS. All environments.**

Follow this sequentially. Each part has verification steps — do not skip them. If a verification fails, stop and troubleshoot before continuing.

---

## Contents

- [Overview](#overview)
- [Prerequisites Matrix](#prerequisites-matrix)
- [Part 1 — Local Developer Machine Setup](#part-1--local-developer-machine-setup)
- [Part 2 — Run the Hub Locally](#part-2--run-the-hub-locally)
- [Part 3 — Generate & Push Payloads](#part-3--generate--push-payloads)
- [Part 4 — Verify Math (No Emulator Needed)](#part-4--verify-math-no-emulator-needed)
- [Part 5 — Build the Android APK](#part-5--build-the-android-apk)
- [Part 6 — Test on Android Emulator](#part-6--test-on-android-emulator)
- [Part 7 — Test on Real Samsung Phone](#part-7--test-on-real-samsung-phone)
- [Part 8 — Deploy Hub to AWS EC2](#part-8--deploy-hub-to-aws-ec2)
- [Part 9 — End-to-End Verification Against AWS](#part-9--end-to-end-verification-against-aws)
- [Part 10 — Operations](#part-10--operations)
- [Part 11 — Troubleshooting](#part-11--troubleshooting)
- [Part 12 — Rollback / Reset](#part-12--rollback--reset)
- [Appendix — Quick Reference](#appendix--quick-reference)

---

## Overview

### What Gate 1 Proves

The phone can correctly compute a LoRA gradient with cosine similarity ≥ 0.999 vs the PyTorch autograd reference. This is the foundational check for the entire YenPUs product.

### The Full Pipeline

```
┌───────────────┐   ┌─────────────┐   ┌──────────────┐   ┌─────────────┐
│  Python SDK   │──▶│  Hub (EC2)  │──▶│ Android APK  │──▶│  Hub (EC2)  │
│  generates    │   │  stores 7   │   │  downloads,  │   │  records    │
│  payload      │   │  files      │   │  runs math,  │   │  result     │
│               │   │             │   │  compares    │   │             │
└───────────────┘   └─────────────┘   └──────────────┘   └─────────────┘
       │                                     │
       └────────── same files, same math ────┘
```

### Success Criteria

| # | Milestone | How to know |
|---|---|---|
| 1 | Local Hub works | `curl http://127.0.0.1:8000/health` returns 200 |
| 2 | Payload generates | 7 files under `./app/src/main/assets/` |
| 3 | Local math verified | Demo verifier prints cosine = 1.0 |
| 4 | APK builds | Emulator installs the APK without Gradle errors |
| 5 | Emulator PASSES | Phone shows cosine ≥ 0.999 on screen |
| 6 | Real device PASSES | Same, but on Samsung Galaxy |
| 7 | AWS Hub deployed | `curl http://<ec2-ip>:8000/health` returns 200 |
| 8 | E2E against AWS | Real phone → AWS Hub → cosine ≥ 0.999 |

Complete all 8 = Gate 1 delivered.

---

## Prerequisites Matrix

Confirm each item before starting the relevant part.

| Item | Needed For | How to verify |
|---|---|---|
| macOS/Linux with Python 3.11 | Parts 1–4 | `python3.11 --version` |
| Git + GitHub repo access | Parts 1, 8 | `git ls-remote <repo-url>` |
| ~4 GB free disk | Parts 1, 5 | `df -h .` |
| Android Studio (Hedgehog+ or Jellyfish) | Parts 5–7 | Open Android Studio |
| Android SDK 33 (via SDK Manager) | Parts 5–7 | AS → Settings → SDK Manager → Platforms |
| USB-C data cable | Part 7 | Physical cable that transfers data (not power-only) |
| Samsung Galaxy phone | Part 7 | Android 9+ (API 28+) |
| AWS account with billing set up | Parts 8–9 | Log into AWS Console |
| SSH client | Part 8 | `ssh -V` |

---

## Part 1 — Local Developer Machine Setup

### 1.1 Clone the Repository

```bash
cd ~
git clone https://github.com/chirag-yenpu/yenpus-python.git yenpus-sdk
cd yenpus-sdk
```

Alternative — if you already have it:
```bash
cd ~/yenpus-sdk
git pull origin main
```

### 1.2 Set Up Python 3.11 Environment

**Install Python 3.11 if you don't have it:**

macOS via Homebrew:
```bash
brew install python@3.11
```

Verify:
```bash
python3.11 --version   # → Python 3.11.x
```

### 1.3 Create Virtual Environment

```bash
cd ~/yenpus-sdk
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel
```

### 1.4 Install All Dependencies

```bash
pip install -e ".[dev]"
pip install python-multipart
```

This takes 5–10 minutes on first install (torch is large).

### 1.5 Verify Part 1

```bash
python -c "import yenpus; import hub_server; print('All imports OK')"
```

Expected: `All imports OK`. If it fails, redo steps 1.3 + 1.4.

---

## Part 2 — Run the Hub Locally

### 2.1 Start the Hub

```bash
cd ~/yenpus-sdk
source .venv/bin/activate
uvicorn hub_server.main:app --host 0.0.0.0 --port 8000
```

**Important:** use `--host 0.0.0.0`, not `127.0.0.1`. The emulator and phone can only reach the Hub if it's listening on all interfaces.

You should see:
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

Leave this terminal running.

### 2.2 Verify Hub from Another Terminal

```bash
curl http://127.0.0.1:8000/health
# → {"status":"ok","version":"0.1.0"}
```

### 2.3 Verify Hub from Your LAN IP

Find your LAN IP:
```bash
ipconfig getifaddr en0     # macOS WiFi
# → e.g. 192.168.1.42
```

Test:
```bash
curl http://192.168.1.42:8000/health
```

Same response → the Hub is reachable from other devices on your WiFi. Save this IP for later parts.

### 2.4 Verify Part 2

Both `curl http://127.0.0.1:8000/health` and `curl http://<lan-ip>:8000/health` return `{"status":"ok",...}`.

---

## Part 3 — Generate & Push Payloads

### 3.1 Generate a Payload

Open a new terminal (leave the Hub running):

```bash
cd ~/yenpus-sdk
source .venv/bin/activate

python -c "
from pathlib import Path
from yenpus.payload import PayloadGenerator

gen = PayloadGenerator(seed=42)
artifacts = gen.generate_gate1_v2_artifacts(
    output_dir=Path('/tmp/gate1_manual_test'),
    in_features=768, out_features=768, rank=8, alpha=16.0,
    batch_size=1, seq_len=128,
)
for name, path in artifacts.items():
    print(f'  {name:22} {path.name:30} {path.stat().st_size:>8} bytes')
"
```

Expected output:
```
  lora_fragment          lora_fragment.onnx                13813 bytes
  a_weight               a_weight.bin                      24576 bytes
  b_weight               b_weight.bin                      24576 bytes
  activation_input       activation_input.bin             393216 bytes
  upstream_grad          upstream_grad.bin                393216 bytes
  reference_gradient     reference_gradient.bin            24576 bytes
  manifest               manifest.json                      1627 bytes
```

### 3.2 Push the Payload to the Hub

```bash
JOB_ID=gate1-manual-001
BASE=/tmp/gate1_manual_test

curl -X POST http://127.0.0.1:8000/payloads/$JOB_ID \
    -F "lora_fragment=@$BASE/lora_fragment.onnx" \
    -F "a_weight=@$BASE/a_weight.bin" \
    -F "b_weight=@$BASE/b_weight.bin" \
    -F "activation_input=@$BASE/activation_input.bin" \
    -F "upstream_grad=@$BASE/upstream_grad.bin" \
    -F "reference_gradient=@$BASE/reference_gradient.bin" \
    -F "manifest=@$BASE/manifest.json"
```

Expected: JSON response with `"status": "stored"` and the artifact URLs.

### 3.3 Verify the Payload is Retrievable

```bash
curl http://127.0.0.1:8000/payloads | jq
curl http://127.0.0.1:8000/payloads/$JOB_ID/manifest.json | jq
```

You should see one payload listed and the manifest content.

### 3.4 Verify Part 3

`GET /payloads/{job_id}/manifest.json` returns the manifest JSON matching the shapes you generated.

---

## Part 4 — Verify Math (No Emulator Needed)

**Skip this only if you already trust the Kotlin math.** For everyone else, run this — it's the fastest way to know if Gate 1 will pass on the phone.

### 4.1 Run the Demo Verifier

The Hub must be running (Part 2). Then:

```bash
cd ~/yenpus-sdk
source .venv/bin/activate
bash demo_gate1.sh
```

This will:
1. Start its own Hub (or use existing)
2. Generate a fresh payload
3. Upload it
4. Download it back
5. Run the exact Kotlin math (as ported to Python)
6. Compare to reference gradient
7. Submit result to Hub
8. Fetch aggregate

### 4.2 What to Expect

The script prints a green box:
```
    ┌────────────────────────────────────────────────────────────┐
    │  cosine similarity      : 1.0000000000                     │
    │  max absolute error     : 1.370907e-06                     │
    │  passes threshold ≥ 0.999?: True                           │
    │  Gate 1 verdict         : PASS ✓                           │
    └────────────────────────────────────────────────────────────┘
```

### 4.3 Verify Part 4

Demo verifier ends with `✓ Gate 1 PASSES`. If yes, the Android emulator (Part 6) and real phone (Part 7) will also PASS once they can build the APK.

---

## Part 5 — Build the Android APK

### 5.1 Open the Project in Android Studio

**File** → **Open** → navigate to `~/yenpus-sdk/gate1-apk` → **Open**.

Wait for **Gradle sync** to complete (first time: 3–10 min).

### 5.2 Fix Gradle If It Fails

If sync fails with "Incompatible Gradle JVM" or "JDK image transform":

```bash
cd ~/yenpus-sdk/gate1-apk
rm -rf ~/.gradle/caches ~/.gradle/wrapper .gradle app/build build
```

In Android Studio:
- **File** → **Invalidate Caches** → **Invalidate and Restart**
- After restart: **File** → **Settings** → **Build, Execution, Deployment** → **Build Tools** → **Gradle** → **Gradle JDK** → select `jbr-17` (JetBrains bundled JDK 17)
- **File** → **Sync Project with Gradle Files**

If Gradle download times out:
```bash
curl -L --retry 5 -o ~/Downloads/gradle-8.7-bin.zip \
    https://services.gradle.org/distributions/gradle-8.7-bin.zip

mkdir -p ~/.gradle/wrapper/dists/gradle-8.7-bin/manual
cp ~/Downloads/gradle-8.7-bin.zip ~/.gradle/wrapper/dists/gradle-8.7-bin/manual/
```

Then re-sync.

### 5.3 Install Android SDK Platform 33

**Tools** → **SDK Manager** → **SDK Platforms** tab → check **Android 13 (Tiramisu, API 33)** → **Apply** → wait for download.

### 5.4 Build the APK

**Build** → **Make Project** (or `⌘F9` on macOS).

First build: 3–5 minutes. Subsequent: seconds.

### 5.5 Verify Part 5

- No red errors in the **Build** window
- **APK Analyzer**: `app/build/outputs/apk/debug/app-debug.apk` exists (~15 MB)

---

## Part 6 — Test on Android Emulator

### 6.1 Create an Emulator

**Tools** → **Device Manager** → **Create Device**

- **Category:** Phone
- **Device:** Pixel 6 (clean Android, well-supported)
- **Next**
- **System image:** Android 13 (API 33) — download if needed
- **Next** → **Finish**

### 6.2 Ensure Hub is Running on Your Mac

In a terminal:
```bash
cd ~/yenpus-sdk
source .venv/bin/activate
uvicorn hub_server.main:app --host 0.0.0.0 --port 8000
```

### 6.3 Push a Fresh Payload

Another terminal:
```bash
cd ~/yenpus-sdk
source .venv/bin/activate
python scripts/push_gate1_payload.py --job-id gate1-emulator-001
```

### 6.4 Run the APK on the Emulator

In Android Studio:
- Top toolbar dropdown → select **Pixel 6 API 33** emulator
- Click ▶ **Run 'app'**

The emulator boots, the APK installs, and the app auto-launches.

### 6.5 Run Gate 1

On the emulator screen:
- **Hub URL:** `http://10.0.2.2:8000` (magic IP — emulator's alias for your Mac's localhost)
- **Job ID:** `gate1-emulator-001`
- Tap **Run Gate 1 Validation**

Expected output on the emulator:
```
Gate 1: PASS ✓
cosine        : 0.9998xx – 1.0
max_abs_err   : ~1e-6
forward       : ~5–20 ms
backward      : ~10–40 ms
```

### 6.6 Verify from Your Mac Terminal

```bash
curl http://127.0.0.1:8000/gate1/results/gate1-emulator-001 | jq
```

You should see the emulator's submission in `by_device`.

### 6.7 Verify Part 6

- Emulator screen shows PASS
- Curl shows `"passed": true` and cosine ≥ 0.999

---

## Part 7 — Test on Real Samsung Phone

### 7.1 Enable USB Debugging

On the Samsung phone:
- **Settings** → **About phone** → **Software information** → tap **Build number** 7 times
- Back to **Settings** → **Developer options** → toggle **USB debugging** ON

### 7.2 Install Samsung USB Drivers on Mac (First Time Only)

Download from https://developer.samsung.com/mobile/android-usb-driver.html and install.

### 7.3 Plug the Phone into the Mac

A dialog appears on the phone: **"Allow USB debugging from this computer?"** → tap **Allow** (check "Always allow").

Verify:
```bash
adb devices
```
Should list your phone (e.g., `R58N123ABCD    device`).

### 7.4 Find Your Mac's LAN IP

```bash
ipconfig getifaddr en0
# → e.g. 192.168.1.42
```

### 7.5 Ensure the Phone and Mac Are on the Same WiFi

Check the phone's WiFi network — must be the same as your Mac.

### 7.6 Ensure Hub is Running

```bash
cd ~/yenpus-sdk
source .venv/bin/activate
uvicorn hub_server.main:app --host 0.0.0.0 --port 8000
```

### 7.7 Push a Fresh Payload

```bash
python scripts/push_gate1_payload.py --job-id gate1-samsung-001
```

### 7.8 Run the APK on the Phone

In Android Studio:
- Toolbar dropdown → select your Samsung phone
- Click ▶ **Run 'app'**

The APK installs on the phone. Some Samsung devices warn about installing from an unknown source — tap **Install anyway**.

### 7.9 Run Gate 1 on the Phone

On the phone screen:
- **Hub URL:** `http://192.168.1.42:8000` (your actual Mac's LAN IP, not the magic IP)
- **Job ID:** `gate1-samsung-001`
- Tap **Run Gate 1 Validation**

Expected:
```
Gate 1: PASS ✓
cosine        : 0.9998xx – 1.0
```

### 7.10 Verify from Your Mac

```bash
curl http://127.0.0.1:8000/gate1/results/gate1-samsung-001 | jq
```

Should show your Samsung's `device_id` and `passed: true`.

### 7.11 Verify Part 7

- Real Samsung shows PASS on screen
- Curl shows the Samsung's device details in the result

**Milestone: Gate 1 achieved on real mobile hardware.**

---

## Part 8 — Deploy Hub to AWS EC2

### 8.1 Provision EC2 Instance

Full detail in `DEVOPS_RUNBOOK.md`. Summary:

| Field | Value |
|---|---|
| Name | `yenpus-hub-poc` |
| AMI | Ubuntu Server 22.04 LTS |
| Instance type | `t2.micro` |
| Storage | 10 GB gp3 |
| Key pair | `yenpus-hub-key.pem` (save it!) |

Note the public IP: `export HUB_IP=<your-public-ip>` on your Mac.

### 8.2 Configure Security Group

Add inbound rules:
- **SSH (22)** — Your IP only
- **Custom TCP (8000)** — Anywhere (0.0.0.0/0)

### 8.3 SSH In

```bash
chmod 400 ~/Downloads/yenpus-hub-key.pem
mv ~/Downloads/yenpus-hub-key.pem ~/.ssh/aws/
ssh -i ~/.ssh/aws/yenpus-hub-key.pem ubuntu@$HUB_IP
```

### 8.4 Install System Dependencies

On the EC2:
```bash
sudo apt-get update && sudo apt-get upgrade -y
sudo apt-get install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv python3.11-dev git curl jq

# Optional: 2 GB swap for tight RAM
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

### 8.5 Deploy Hub Code

On the EC2:
```bash
cd /home/ubuntu
git clone https://github.com/chirag-yenpu/yenpus-python.git
cd yenpus-python

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel
pip install -e ".[dev]"
pip install python-multipart

mkdir -p /home/ubuntu/hub_data/payloads
mkdir -p /home/ubuntu/hub_data/results
```

### 8.6 Create systemd Service

```bash
sudo tee /etc/systemd/system/yenpus-hub.service > /dev/null <<'EOF'
[Unit]
Description=YenPUs Gate 1 Hub
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu/yenpus-python
Environment="PATH=/home/ubuntu/yenpus-python/.venv/bin:/usr/bin:/bin"
Environment="PYTHONUNBUFFERED=1"
ExecStart=/home/ubuntu/yenpus-python/.venv/bin/uvicorn \
    hub_server.main:app --host 0.0.0.0 --port 8000 --log-level info --access-log
Restart=always
RestartSec=5
StandardOutput=journal
StandardError=journal
SyslogIdentifier=yenpus-hub

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now yenpus-hub
sudo systemctl status yenpus-hub
```

### 8.7 Verify Hub is Reachable from Your Mac

Back on your Mac:
```bash
curl http://$HUB_IP:8000/health
# → {"status":"ok","version":"0.1.0"}
```

### 8.8 Verify Part 8

External curl from your Mac returns 200. Systemd service shows `active (running)`.

---

## Part 9 — End-to-End Verification Against AWS

### 9.1 Push a Payload to AWS Hub

From your Mac:
```bash
cd ~/yenpus-sdk
source .venv/bin/activate
python scripts/push_gate1_payload.py \
    --job-id gate1-aws-001 \
    --hub-url http://$HUB_IP:8000
```

### 9.2 Verify Payload Landed

```bash
curl http://$HUB_IP:8000/payloads | jq
curl http://$HUB_IP:8000/payloads/gate1-aws-001/manifest.json | jq
```

### 9.3 Run Gate 1 on Real Samsung Against AWS Hub

- Ensure your phone has internet (LAN not required now)
- In the app: **Hub URL** = `http://<HUB_IP>:8000` (your actual AWS public IP)
- **Job ID** = `gate1-aws-001`
- Tap **Run Gate 1 Validation**

Expected: **PASS ✓** with cosine ≥ 0.999.

### 9.4 Verify Aggregate Result on Hub

```bash
curl http://$HUB_IP:8000/gate1/results/gate1-aws-001 | jq
```

You should see your Samsung device_id and `passed: true`.

### 9.5 Verify Part 9

Full loop works from anywhere:

```
Your Mac (payload push) → AWS Hub → Real Samsung phone (any WiFi/cellular) → AWS Hub → Your Mac (result read)
```

**Milestone: Gate 1 fully end-to-end on production-like infrastructure.**

---

## Part 10 — Operations

### 10.1 Restart the Hub

**Locally:**
Kill the terminal running uvicorn (Ctrl+C), then re-run the command.

**On AWS:**
```bash
sudo systemctl restart yenpus-hub
sudo systemctl status yenpus-hub
```

### 10.2 Deploy New Hub Code to AWS

```bash
ssh $HUB_IP     # from your Mac (if you configured ~/.ssh/config)

# On the EC2:
cd /home/ubuntu/yenpus-python
git pull origin main
source .venv/bin/activate
pip install -e ".[dev]" --upgrade
sudo systemctl restart yenpus-hub
sudo journalctl -u yenpus-hub -n 20 --no-pager
```

### 10.3 View Live Logs

**Locally:** the uvicorn terminal shows logs directly.

**On AWS:**
```bash
sudo journalctl -u yenpus-hub -f
```

### 10.4 Clean Old Payloads

**Locally:**
```bash
rm -rf ~/yenpus-sdk/hub_data/payloads/gate1-*-{ID}
```

**On AWS (older than 7 days):**
```bash
find /home/ubuntu/hub_data/payloads -maxdepth 1 -mindepth 1 -type d -mtime +7 -exec rm -rf {} \;
```

Add to crontab for automation:
```
0 4 * * * find /home/ubuntu/hub_data/payloads -maxdepth 1 -mindepth 1 -type d -mtime +7 -exec rm -rf {} \;
```

### 10.5 Stop/Start EC2 Instance (Save Money)

```bash
# From Mac
aws ec2 stop-instances --instance-ids i-xxxxxxxxxxxxx
# Later
aws ec2 start-instances --instance-ids i-xxxxxxxxxxxxx
```

Or use the AWS console. Public IP changes when you stop/start — use Elastic IP if you need stability.

---

## Part 11 — Troubleshooting

### 11.1 Hub Won't Start

| Symptom | Cause | Fix |
|---|---|---|
| `Address already in use` | Port 8000 occupied | `pkill -f uvicorn; sleep 1; restart` |
| `ImportError: No module named yenpus` | venv not activated | `source .venv/bin/activate` |
| `RuntimeError: Form data requires python-multipart` | Missing dep | `pip install python-multipart` |
| systemd shows `failed` | Various | `sudo journalctl -u yenpus-hub -n 50` |

### 11.2 Curl Times Out

| Symptom | Cause | Fix |
|---|---|---|
| Connect timed out from LAN | Hub bound to `127.0.0.1` | Restart with `--host 0.0.0.0` |
| Connect timed out from Internet | Security Group blocking | Open port 8000 to `0.0.0.0/0` |
| Read timed out on POST | Upload too big or Hub crashed | Check `journalctl`; verify `client_max_body_size` if using nginx |

### 11.3 APK Won't Build

| Symptom | Fix |
|---|---|
| `Incompatible Gradle JVM version` | Set Gradle JDK to `jbr-17` in AS Settings |
| `Failed to transform core-for-system-modules.jar` | Downgrade `compileSdk` to 33 in `app/build.gradle.kts` |
| `SDK not found` | Install target SDK via **Tools → SDK Manager** |
| Gradle download times out | Manually download and copy to `~/.gradle/wrapper/dists/` |

### 11.4 APK Runs but Fails Cosine

| Symptom | Fix |
|---|---|
| Cosine < 0.999 | Very unlikely — bug in Kotlin math. Diff Kotlin output tensor-by-tensor vs Python via `bash demo_gate1.sh` |
| Cosine wildly negative | Wrong upstream_grad shape — check manifest shapes match `.bin` file sizes |
| Cosine NaN | Zero norm in gradient — likely all-zero input; regenerate payload with different seed |

### 11.5 Phone Can't Reach Hub

| Symptom | Fix |
|---|---|
| "Connection refused" on emulator | Hub URL should be `http://10.0.2.2:8000`, not `http://127.0.0.1:8000` |
| "Connection refused" on real phone | Phone must be on same WiFi as Mac; use LAN IP not `10.0.2.2` |
| "Cleartext HTTP not permitted" | Verify `network_security_config.xml` allows HTTP for your IPs; check the URL uses `http://` not `https://` |
| Times out from cellular against AWS | Confirm Security Group opens 8000 to `0.0.0.0/0`; check EC2 is running |

### 11.6 SSH Refused to EC2

| Symptom | Fix |
|---|---|
| Permission denied (publickey) | `chmod 400 ~/.ssh/aws/*.pem` |
| Connection timed out | Instance stopped, Security Group blocks your IP, or your public IP changed |
| Host key verification failed | `ssh-keygen -R <public-ip>` then reconnect |

---

## Part 12 — Rollback / Reset

### 12.1 Reset Local Environment

```bash
cd ~/yenpus-sdk
pkill -f uvicorn 2>/dev/null || true
rm -rf .venv hub_data /tmp/gate1_*
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install python-multipart
```

### 12.2 Reset Local Android Studio Build

```bash
cd ~/yenpus-sdk/gate1-apk
rm -rf ~/.gradle/caches ~/.gradle/wrapper .gradle app/build build
```

In Android Studio: **File** → **Invalidate Caches** → **Invalidate and Restart**.

### 12.3 Reset AWS Hub State

On the EC2:
```bash
sudo systemctl stop yenpus-hub
rm -rf /home/ubuntu/hub_data/*
mkdir -p /home/ubuntu/hub_data/payloads /home/ubuntu/hub_data/results
sudo systemctl start yenpus-hub
```

### 12.4 Rollback Bad Deploy

On the EC2:
```bash
cd /home/ubuntu/yenpus-python
git log --oneline -5
git checkout <previous-good-sha>
sudo systemctl restart yenpus-hub
```

### 12.5 Full AWS Teardown (When Done with POC)

- **EC2** → Terminate instance
- **Elastic IPs** → Release (if you allocated one)
- **Snapshots** → Delete (if you enabled automated snapshots)
- **Security Groups** → Delete `yenpus-hub-sg`
- **Key Pairs** → Delete `yenpus-hub-key`

Confirm on the AWS Billing page that costs stop the next day.

---

## Appendix — Quick Reference

### 🚀 One-Liners

**Start Hub locally:**
```bash
cd ~/yenpus-sdk && source .venv/bin/activate && uvicorn hub_server.main:app --host 0.0.0.0 --port 8000
```

**Push payload locally:**
```bash
python scripts/push_gate1_payload.py --job-id my-test-001
```

**Full demo (Hub + verifier):**
```bash
bash demo_gate1.sh
```

**Push payload to AWS Hub:**
```bash
python scripts/push_gate1_payload.py --job-id aws-test-001 --hub-url http://$HUB_IP:8000
```

**View AWS Hub logs:**
```bash
ssh $HUB_IP 'sudo journalctl -u yenpus-hub -f'
```

**Restart AWS Hub:**
```bash
ssh $HUB_IP 'sudo systemctl restart yenpus-hub'
```

**Check aggregate result:**
```bash
curl http://$HUB_IP:8000/gate1/results/<job-id> | jq
```

### 📋 Reference Materials in This Repo

| File | Purpose |
|---|---|
| `GATE1_END_TO_END_RUNBOOK.md` | This document |
| `DEVOPS_RUNBOOK.md` | Detailed AWS EC2 setup guide |
| `ANDROID_HANDOFF.md` | Handoff brief for Android developer |
| `GATE1_DEMO_NOTES.md` | 2-minute demo talking points |
| `DevOps_AWS_EC2_Handbook.docx` | Shareable DOCX of DevOps runbook |
| `Gate1_Android_Handoff.docx` | Shareable DOCX of Android brief |
| `Gate1_Architecture_Plan.docx` | Deep architecture reference |
| `Gate1_Estimate.docx` | Effort/timeline estimate |
| `demo_gate1.sh` | One-command Gate 1 demo |

### 🎯 Success = All 8 Green

- [ ] Part 2: Local Hub reachable via localhost + LAN
- [ ] Part 3: Payload generates + uploads
- [ ] Part 4: Demo verifier shows cosine = 1.0
- [ ] Part 5: APK builds without Gradle errors
- [ ] Part 6: Emulator shows Gate 1 PASS
- [ ] Part 7: Real Samsung shows Gate 1 PASS
- [ ] Part 8: AWS Hub responds to external curl
- [ ] Part 9: Real Samsung → AWS Hub → Gate 1 PASS

**All checked = Gate 1 delivered.** 🎉

---

**Document version:** 1.0
**Owner:** Chirag Rajput
**Escalation:** Ping for anything blocking Gate 1 delivery.
