# YenPUs Hub — AWS EC2 Deployment Handbook (POC)

**Audience:** DevOps engineer setting up the YenPUs Gate 1 Hub on AWS EC2 for the first time.
**Goal:** Public HTTP endpoint at `http://<ec2-public-ip>:8000` that the SDK and mobile APK can hit.
**Estimated setup time:** 60–90 minutes for someone familiar with AWS + Linux basics.

---

## Table of Contents

1. [Overview & Architecture](#1-overview--architecture)
2. [Prerequisites](#2-prerequisites)
3. [Phase 1 — Provision EC2 Instance](#3-phase-1--provision-ec2-instance)
4. [Phase 2 — Configure Security Group](#4-phase-2--configure-security-group)
5. [Phase 3 — SSH Access](#5-phase-3--ssh-access)
6. [Phase 4 — System Setup](#6-phase-4--system-setup)
7. [Phase 5 — Deploy Hub Code](#7-phase-5--deploy-hub-code)
8. [Phase 6 — systemd Service (Auto-Restart)](#8-phase-6--systemd-service-auto-restart)
9. [Phase 7 — Reverse Proxy with nginx (Optional)](#9-phase-7--reverse-proxy-with-nginx-optional)
10. [Phase 8 — End-to-End Verification](#10-phase-8--end-to-end-verification)
11. [Phase 9 — Logging & Monitoring](#11-phase-9--logging--monitoring)
12. [Phase 10 — Backup Strategy](#12-phase-10--backup-strategy)
13. [Operations Runbook](#13-operations-runbook)
14. [Troubleshooting Guide](#14-troubleshooting-guide)
15. [Cost Management](#15-cost-management)
16. [Security Checklist](#16-security-checklist)
17. [Rollback Procedure](#17-rollback-procedure)

---

## 1. Overview & Architecture

**What we're deploying:**

```
┌──────────────────────────────────────────────────────────┐
│                   AWS EC2 Instance                       │
│                  (t2.micro, Ubuntu 22.04)                │
│                                                          │
│   ┌────────────────────────────────────────────────┐    │
│   │   systemd service: yenpus-hub                   │    │
│   │                                                 │    │
│   │   uvicorn hub_server.main:app                   │    │
│   │       --host 0.0.0.0 --port 8000                │    │
│   │                                                 │    │
│   │   Python 3.11 venv                              │    │
│   │   FastAPI + uvicorn + python-multipart          │    │
│   └────────────────────────────────────────────────┘    │
│                                                          │
│   /home/ubuntu/yenpus-python/    ← code (from GitHub)   │
│   /home/ubuntu/hub_data/         ← payloads + results   │
│                                                          │
│   [Optional] nginx :80 → :8000 (reverse proxy)          │
└──────────────────────────────────────────────────────────┘
                          ▲
                          │  HTTP :8000 (or :80 if nginx)
                          │
        ┌─────────────────┴─────────────────┐
        │                                   │
   [Developer laptop]                [Android APK]
   SDK CLI + curl                    on phone/emulator
```

**What the Hub does:**
- Stores Gate 1 payload bundles (7 files each, ~1 MB total)
- Serves those files over HTTP to the Android APK
- Ingests validation results from the APK
- Returns aggregated results

**What the Hub does NOT do:**
- No ML computation (all math runs on phone/SDK)
- No database (filesystem storage only)
- No auth (POC — trust the network)
- No HTTPS (POC — plain HTTP)

---

## 2. Prerequisites

Before starting, confirm:

| Item | Status |
|---|---|
| AWS account with admin/EC2 permissions | ☐ |
| Billing alerts configured (`$30/month`) | ☐ |
| SSH client on your machine (macOS/Linux built-in) | ☐ |
| The YenPUs code repo access (GitHub) | ☐ |
| Deploy user has `sudo` rights on their laptop | ☐ |
| An email address for AWS alerts | ☐ |

**AWS Free Tier eligibility:** if this is a new account (<12 months old), t2.micro + 30 GB EBS are free. Existing accounts: budget ~$8–10/month.

---

## 3. Phase 1 — Provision EC2 Instance

### 3.1 Log into AWS Console
- URL: https://console.aws.amazon.com
- Select region closest to your team (e.g. `ap-south-1` Mumbai, `us-east-1` N. Virginia)
- Region matters for latency; pick once and stick with it

### 3.2 Launch Instance
Navigate to **EC2** → **Instances** → **Launch Instance**

Fill in **exactly** as follows:

| Field | Value |
|---|---|
| **Name** | `yenpus-hub-poc` |
| **AMI** | `Ubuntu Server 22.04 LTS (HVM), SSD Volume Type — 64-bit (x86)` |
| **Instance type** | `t2.micro` (1 vCPU, 1 GB RAM) |
| **Key pair (login)** | Create new: `yenpus-hub-key` → RSA → `.pem` format → **Download and save securely** |
| **Network settings** | Default VPC / default subnet |
| **Auto-assign public IP** | Enable |
| **Security group** | Create new: `yenpus-hub-sg` (rules configured in Phase 2) |
| **Storage** | 10 GB gp3, delete on termination |
| **Advanced details** | Leave defaults |

### 3.3 Optional — Elastic IP (recommended for stability)
Public IP changes when the instance restarts. For a stable URL:

1. **EC2** → **Elastic IPs** → **Allocate Elastic IP address**
2. Select the newly allocated IP → **Actions** → **Associate Elastic IP address**
3. Select the `yenpus-hub-poc` instance → **Associate**

Cost: **$0** while attached to a running instance. **~$3.60/month if left unattached** (don't forget to release if you tear down the instance).

### 3.4 Note the Public IP
After launch, copy the **Public IPv4 address** from the instance dashboard. You'll need it everywhere. Example: `13.126.45.67`.

**Save it as an environment variable on your laptop:**
```bash
export HUB_IP=13.126.45.67
```

### 3.5 Verify Phase 1 ✓
Instance shows **Running** status in the console. Public IP is assigned.

---

## 4. Phase 2 — Configure Security Group

### 4.1 Edit Inbound Rules
**EC2** → **Security Groups** → select `yenpus-hub-sg` → **Inbound rules** → **Edit inbound rules**

Add these three rules:

| Type | Protocol | Port range | Source | Description |
|---|---|---|---|---|
| SSH | TCP | 22 | **My IP** (auto-fills to your current public IP) | SSH access from your laptop |
| Custom TCP | TCP | 8000 | Anywhere IPv4 (`0.0.0.0/0`) | Hub API — reachable from phones/dev machines |
| HTTP | TCP | 80 | Anywhere IPv4 (`0.0.0.0/0`) | Reserved for future nginx reverse proxy |

Click **Save rules**.

### 4.2 Verify Phase 2 ✓
Outbound rules should already show "all traffic allowed" — default.

**Security note:** SSH restricted to your IP prevents brute-force login attempts. If your IP changes (e.g. on a laptop that travels), update the rule.

---

## 5. Phase 3 — SSH Access

### 5.1 Secure the Key File
On your laptop:

```bash
mkdir -p ~/.ssh/aws
mv ~/Downloads/yenpus-hub-key.pem ~/.ssh/aws/
chmod 400 ~/.ssh/aws/yenpus-hub-key.pem
```

The `chmod 400` is critical — SSH refuses to use keys with loose permissions.

### 5.2 Test the Connection
```bash
ssh -i ~/.ssh/aws/yenpus-hub-key.pem ubuntu@$HUB_IP
```

First connection prompts you to accept the host key fingerprint. Type `yes`.

You should see:
```
Welcome to Ubuntu 22.04.x LTS (GNU/Linux ...)
ubuntu@ip-172-31-...:~$
```

### 5.3 (Optional) Add to `~/.ssh/config` for shortcuts
On your laptop, edit `~/.ssh/config`:

```
Host yenpus-hub
    HostName 13.126.45.67
    User ubuntu
    IdentityFile ~/.ssh/aws/yenpus-hub-key.pem
    ServerAliveInterval 60
```

Now you can just run: `ssh yenpus-hub`.

### 5.4 Verify Phase 3 ✓
```bash
ssh yenpus-hub 'echo "SSH works"; whoami; uname -a'
```

Should return `ubuntu` and the kernel version.

---

## 6. Phase 4 — System Setup

**From this point, all commands run inside the SSH session on the EC2 instance.**

### 6.1 Update the System
```bash
sudo apt-get update
sudo apt-get upgrade -y
```

If the kernel updates: `sudo reboot`, then reconnect after ~60s.

### 6.2 Install Python 3.11
Ubuntu 22.04 ships with Python 3.10, but we prefer 3.11.

```bash
sudo apt-get install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv python3.11-dev python3-pip
```

Verify:
```bash
python3.11 --version
# → Python 3.11.x
```

### 6.3 Install Supporting Tools
```bash
sudo apt-get install -y git curl jq htop nginx-light
```

- `git` — pull code from GitHub
- `curl` — health checks and API tests
- `jq` — pretty-print JSON responses
- `htop` — quick resource monitoring
- `nginx-light` — reverse proxy (used in Phase 7, optional)

### 6.4 Configure Timezone
```bash
sudo timedatectl set-timezone Asia/Kolkata   # or UTC / America/Los_Angeles / etc.
timedatectl
```

Correct timezone matters for log timestamps.

### 6.5 Set Up Swap (Optional but Recommended for t2.micro)
1 GB RAM is tight if Python packages are compiling. Add 2 GB swap:

```bash
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

Verify: `free -h` should show 2 GB swap available.

### 6.6 Verify Phase 4 ✓
```bash
python3.11 --version && git --version && curl --version | head -1
```

All three should return version strings.

---

## 7. Phase 5 — Deploy Hub Code

### 7.1 Clone the Repository

**If the repo is public:**
```bash
cd /home/ubuntu
git clone https://github.com/chirag-yenpu/yenpus-python.git
cd yenpus-python
```

**If the repo is private:**

Generate a read-only deploy key on the EC2:
```bash
ssh-keygen -t ed25519 -f ~/.ssh/github_deploy -N ""
cat ~/.ssh/github_deploy.pub
```

Copy that public key output → GitHub repo → **Settings** → **Deploy keys** → **Add deploy key** → **Read-only** → paste → save.

Then on the EC2:
```bash
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/github_deploy

cd /home/ubuntu
GIT_SSH_COMMAND="ssh -i ~/.ssh/github_deploy" git clone git@github.com:chirag-yenpu/yenpus-python.git
cd yenpus-python
```

### 7.2 Create Python Virtual Environment
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel
```

### 7.3 Install Dependencies
```bash
pip install -e ".[dev]"
pip install python-multipart
```

This installs FastAPI, uvicorn, pydantic, and every other dep declared in `pyproject.toml`.

**Note:** On t2.micro, installing `torch` and other heavy packages takes ~5–8 minutes and might swap. Be patient. If it fails with OOM, add more swap (Phase 4.5).

### 7.4 Prepare Data Directory
```bash
mkdir -p /home/ubuntu/hub_data/payloads
mkdir -p /home/ubuntu/hub_data/results
```

### 7.5 Smoke Test — Manual Startup
```bash
cd /home/ubuntu/yenpus-python
source .venv/bin/activate
uvicorn hub_server.main:app --host 0.0.0.0 --port 8000
```

In another SSH session:
```bash
curl http://localhost:8000/health
# → {"status":"ok","version":"0.1.0"}
```

Kill the manual server with `Ctrl+C`. We'll set up the systemd service next.

### 7.6 Verify Phase 5 ✓
Manual `uvicorn` startup succeeds and `/health` returns 200.

---

## 8. Phase 6 — systemd Service (Auto-Restart)

The Hub should survive reboots and crashes without manual intervention.

### 8.1 Create the Service Unit
```bash
sudo tee /etc/systemd/system/yenpus-hub.service > /dev/null <<'EOF'
[Unit]
Description=YenPUs Gate 1 Hub (FastAPI)
After=network.target
Wants=network-online.target

[Service]
Type=simple
User=ubuntu
Group=ubuntu
WorkingDirectory=/home/ubuntu/yenpus-python
Environment="PATH=/home/ubuntu/yenpus-python/.venv/bin:/usr/bin:/bin"
Environment="PYTHONUNBUFFERED=1"
Environment="HUB_DATA_DIR=/home/ubuntu/hub_data"

ExecStart=/home/ubuntu/yenpus-python/.venv/bin/uvicorn \
    hub_server.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --log-level info \
    --access-log

# Auto-restart on failure with exponential backoff
Restart=always
RestartSec=5
StartLimitInterval=60
StartLimitBurst=3

# Basic hardening
NoNewPrivileges=yes
ProtectSystem=full
ProtectHome=read-only
ReadWritePaths=/home/ubuntu/hub_data

# Resource limits
LimitNOFILE=65535

# Logging
StandardOutput=journal
StandardError=journal
SyslogIdentifier=yenpus-hub

[Install]
WantedBy=multi-user.target
EOF
```

### 8.2 Enable and Start
```bash
sudo systemctl daemon-reload
sudo systemctl enable yenpus-hub
sudo systemctl start yenpus-hub
```

### 8.3 Verify Service Health
```bash
sudo systemctl status yenpus-hub
```

Should show **active (running)** in green. If it fails, jump to Section 14 (Troubleshooting).

Live log tail:
```bash
sudo journalctl -u yenpus-hub -f
```

### 8.4 Verify Externally (From Your Laptop)
On your laptop (not on EC2):
```bash
curl http://$HUB_IP:8000/health
```

Should return `{"status":"ok","version":"0.1.0"}`. **This is the moment the Hub is publicly reachable.**

### 8.5 Verify Phase 6 ✓
- Service status: `active (running)`
- Public curl succeeds
- Rebooting the instance (`sudo reboot`) auto-restarts the Hub

---

## 9. Phase 7 — Reverse Proxy with nginx (Optional)

Skip this if you're happy with `http://<ip>:8000`. Add nginx if you want:
- URLs without the `:8000` suffix
- Future HTTPS via Let's Encrypt
- Request logging separate from the app

### 9.1 Configure nginx
```bash
sudo tee /etc/nginx/sites-available/yenpus-hub > /dev/null <<'EOF'
server {
    listen 80 default_server;
    listen [::]:80 default_server;
    server_name _;

    # Max upload size — Gate 1 payloads are ~1 MB but allow headroom
    client_max_body_size 50M;

    # Timeouts
    proxy_read_timeout 60s;
    proxy_connect_timeout 10s;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    # Access + error logs
    access_log /var/log/nginx/yenpus-hub.access.log;
    error_log /var/log/nginx/yenpus-hub.error.log;
}
EOF

sudo ln -sf /etc/nginx/sites-available/yenpus-hub /etc/nginx/sites-enabled/
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t   # syntax check
sudo systemctl reload nginx
sudo systemctl enable nginx
```

### 9.2 Verify
From your laptop:
```bash
curl http://$HUB_IP/health          # port 80 now works
curl http://$HUB_IP:8000/health     # direct port still works
```

Both should return the same JSON.

### 9.3 (Optional Future) HTTPS via Let's Encrypt
When you have a domain name (`hub.yenpus.ai` or similar):
```bash
sudo apt-get install -y certbot python3-certbot-nginx
sudo certbot --nginx -d hub.yenpus.ai
```

Certbot auto-configures nginx and renews certs every 90 days.

---

## 10. Phase 8 — End-to-End Verification

Run all of these from **your laptop** (not the EC2 instance):

```bash
# 1. Health
curl http://$HUB_IP:8000/health | jq
# → {"status":"ok","version":"0.1.0"}

# 2. List payloads (empty on fresh install)
curl http://$HUB_IP:8000/payloads | jq
# → []

# 3. Generate + upload a test payload
# (Requires the YenPUs SDK checked out locally)
cd /path/to/yenpus-sdk
python scripts/push_gate1_payload.py --job-id gate1-verify-001 --hub-url http://$HUB_IP:8000

# 4. Verify the payload landed
curl http://$HUB_IP:8000/payloads | jq
# → [{"job_id":"gate1-verify-001",...}]

# 5. Download the manifest
curl http://$HUB_IP:8000/payloads/gate1-verify-001/manifest.json | jq

# 6. Submit a fake result
curl -X POST http://$HUB_IP:8000/gate1/results \
  -H "Content-Type: application/json" \
  -d '{
    "job_id":"gate1-verify-001",
    "device_id":"laptop-smoke-test",
    "passed":true,
    "metrics":{"cosine_similarity":0.9999}
  }' | jq

# 7. Read back the aggregate
curl http://$HUB_IP:8000/gate1/results/gate1-verify-001 | jq
```

All 7 commands should succeed. **Phase 8 ✓ means Hub is production-ready for POC.**

---

## 11. Phase 9 — Logging & Monitoring

### 11.1 Application Logs
Live tail:
```bash
sudo journalctl -u yenpus-hub -f
```

Last 100 lines:
```bash
sudo journalctl -u yenpus-hub -n 100 --no-pager
```

Logs from the last hour:
```bash
sudo journalctl -u yenpus-hub --since "1 hour ago"
```

Errors only:
```bash
sudo journalctl -u yenpus-hub -p err --no-pager
```

### 11.2 nginx Access Logs
```bash
sudo tail -f /var/log/nginx/yenpus-hub.access.log
```

### 11.3 Disk Usage Monitoring
```bash
df -h /home/ubuntu/hub_data
du -sh /home/ubuntu/hub_data/*
```

If `hub_data` grows > 5 GB, add a cleanup cron (see Runbook §13.4).

### 11.4 System Resource Snapshot
```bash
htop            # interactive
free -h         # memory
uptime          # load average
```

### 11.5 CloudWatch (Optional, Free Tier Eligible)
Enable detailed monitoring in EC2 console → **Actions** → **Monitor and troubleshoot** → **Manage detailed monitoring** → **Enable**. Adds per-1-min metrics.

Set alarms in **CloudWatch** → **Alarms**:
- CPU > 80% for 5 min → email
- Instance status check fails → email
- Disk > 85% full → email

---

## 12. Phase 10 — Backup Strategy

### 12.1 Automated EBS Snapshots
**AWS Console** → **EC2** → **Volumes** → select the yenpus-hub volume → **Actions** → **Manage Data Lifecycle** → create policy:

- **Frequency:** daily at 03:00 UTC
- **Retention:** 7 snapshots (rolling week)

Cost: negligible (~$0.05/GB/month for incremental snapshots).

### 12.2 Restore from Snapshot (When Needed)
1. **EC2** → **Snapshots** → select snapshot → **Create volume from snapshot**
2. Attach the new volume to a fresh EC2 instance
3. Or spin up a new instance from an **AMI** made from the snapshot

### 12.3 Backup the Data Directory (Alternative)
For finer-grained backups, tar the `hub_data` directory to S3:
```bash
# Set once
aws configure   # requires IAM user with S3 write access

# Add to a daily cron
tar -czf /tmp/hub_data-$(date +%F).tar.gz -C /home/ubuntu hub_data
aws s3 cp /tmp/hub_data-*.tar.gz s3://yenpus-hub-backups/
rm /tmp/hub_data-*.tar.gz
```

---

## 13. Operations Runbook

### 13.1 Restart the Hub
```bash
sudo systemctl restart yenpus-hub
sudo systemctl status yenpus-hub
```

### 13.2 Deploy New Code
```bash
cd /home/ubuntu/yenpus-python
git pull origin main
source .venv/bin/activate
pip install -e ".[dev]" --upgrade
sudo systemctl restart yenpus-hub
sudo journalctl -u yenpus-hub -n 20 --no-pager
```

### 13.3 Rollback to Previous Commit
```bash
cd /home/ubuntu/yenpus-python
git log --oneline -5    # find the good commit
git checkout <sha>
sudo systemctl restart yenpus-hub
```

### 13.4 Clean Old Payloads (Manual)
Payloads older than 7 days:
```bash
find /home/ubuntu/hub_data/payloads -maxdepth 1 -mindepth 1 -type d -mtime +7 -exec rm -rf {} \;
```

Add to `crontab -e` for automation:
```
0 4 * * * find /home/ubuntu/hub_data/payloads -maxdepth 1 -mindepth 1 -type d -mtime +7 -exec rm -rf {} \;
```

### 13.5 Rotate Application Logs
journald auto-rotates. To limit disk usage explicitly:
```bash
sudo tee /etc/systemd/journald.conf.d/yenpus.conf > /dev/null <<EOF
[Journal]
SystemMaxUse=500M
SystemKeepFree=1G
MaxRetentionSec=1month
EOF

sudo systemctl restart systemd-journald
```

### 13.6 Change the Hub Port
Edit `/etc/systemd/system/yenpus-hub.service` → change `--port 8000` → `sudo systemctl daemon-reload && sudo systemctl restart yenpus-hub`. Update Security Group inbound rule to match.

### 13.7 Stop the Instance (Save Money)
When not testing:
```bash
# From your laptop
aws ec2 stop-instances --instance-ids i-xxxxxxxxxxxxx
```
Or use the AWS console. Stopped t2.micro costs $0/month; only EBS storage stays billed (~$0.80/month for 10 GB).

### 13.8 Delete All Payloads (Full Reset)
```bash
sudo systemctl stop yenpus-hub
rm -rf /home/ubuntu/hub_data/*
mkdir -p /home/ubuntu/hub_data/payloads /home/ubuntu/hub_data/results
sudo systemctl start yenpus-hub
```

---

## 14. Troubleshooting Guide

### 14.1 Hub Doesn't Start

**Symptom:** `sudo systemctl status yenpus-hub` shows `failed`.

**Debug:**
```bash
sudo journalctl -u yenpus-hub -n 50 --no-pager
```

Common causes:
- **Port 8000 already in use:** `sudo lsof -i :8000` → kill the offender
- **Python import error:** re-run `pip install -e ".[dev]"` inside the venv
- **Missing python-multipart:** `pip install python-multipart` in the venv
- **Permission error on hub_data:** `chown -R ubuntu:ubuntu /home/ubuntu/hub_data`

### 14.2 Curl from Laptop Times Out

**Symptom:** `curl http://$HUB_IP:8000/health` hangs.

**Check:**
1. Is the Hub running? `ssh yenpus-hub 'sudo systemctl is-active yenpus-hub'`
2. Is port 8000 open in the Security Group?
3. Is `--host 0.0.0.0` used (not `127.0.0.1`)? Check systemd unit.
4. Any host firewall? `sudo ufw status` — if active, `sudo ufw allow 8000/tcp`

### 14.3 500 Errors on Upload

**Cause:** Almost always disk full or missing `python-multipart`.

```bash
df -h                     # check disk
pip install python-multipart
sudo systemctl restart yenpus-hub
```

### 14.4 SSH Refused

- Instance stopped? → **AWS Console** → Start
- Public IP changed? → Reconnect using new IP or attach Elastic IP
- Your public IP changed? → Update Security Group SSH rule to your new IP
- Wrong key permissions? → `chmod 400 ~/.ssh/aws/yenpus-hub-key.pem`

### 14.5 High Memory Usage / OOM

t2.micro has only 1 GB RAM. Symptoms: Hub gets OOM-killed randomly.

Fixes (in order):
1. Add swap (see Phase 4.5)
2. Reduce uvicorn workers to 1 (already default)
3. Upgrade to t3.small (2 GB RAM, ~$15/month)

### 14.6 Instance Reboots on Its Own

Check **CloudWatch** → **Alarms** for any status checks failing. Common causes: hardware degradation (rare) or hitting free-tier CPU credits limit on t2.micro (upgrade to t3.micro burstable).

---

## 15. Cost Management

### 15.1 Expected Monthly Costs

| Resource | Free Tier (first 12 months) | After Free Tier |
|---|---|---|
| EC2 t2.micro (730 hrs) | $0 | ~$8.50 |
| 10 GB gp3 EBS | $0 | ~$0.80 |
| Data transfer out (assuming <5 GB) | $0 | ~$0.45 |
| Elastic IP (attached) | $0 | $0 |
| Elastic IP (detached) | $3.60 | $3.60 |
| **Total** | **$0** | **~$10** |

### 15.2 Set a Budget Alert
**AWS Console** → **Billing** → **Budgets** → **Create budget**:
- **Type:** Cost budget
- **Amount:** $30/month
- **Alerts:** 50%, 80%, 100% → email

### 15.3 Cost-Saving Tips
- Stop the instance when not testing (evenings/weekends)
- Release the Elastic IP if you tear down the instance
- Use CloudWatch free tier (basic metrics free forever)

---

## 16. Security Checklist

Verify these items **before sharing the Hub URL with anyone**:

- [ ] SSH access limited to your IP (Security Group rule)
- [ ] `chmod 400` on the `.pem` key file
- [ ] `.pem` key stored in `~/.ssh/aws/` (not `~/Downloads`)
- [ ] MFA enabled on the AWS root account
- [ ] IAM user (not root) used for daily AWS console access
- [ ] EBS volumes encrypted (default in newer AWS)
- [ ] Automated snapshots enabled (Phase 10)
- [ ] Budget alert configured
- [ ] Ubuntu auto-security-updates enabled: `sudo apt-get install -y unattended-upgrades`

**POC caveats — knowingly out of scope:**
- No HTTPS (plain HTTP)
- No auth on Hub endpoints
- CORS wide open (`*`)
- No rate limiting

Address these before **any production or public demo** use.

---

## 17. Rollback Procedure

### 17.1 Rollback a Bad Deploy
```bash
cd /home/ubuntu/yenpus-python
git log --oneline -10
git checkout <previous-known-good-sha>
sudo systemctl restart yenpus-hub
sudo journalctl -u yenpus-hub -n 20 --no-pager
```

### 17.2 Rollback the Entire Instance
1. Stop the current instance (do not terminate)
2. **EC2** → **Snapshots** → latest snapshot → **Create image (AMI)**
3. **Launch instance from AMI** with same specs
4. Reattach Elastic IP to the new instance
5. Terminate the old instance once verified

### 17.3 Full Rebuild from Scratch
Follow this handbook from Phase 1. The `hub_data/` directory is the only stateful piece — restore from EBS snapshot or S3 backup.

---

## Appendix A — Quick Reference

**SSH:**
```bash
ssh -i ~/.ssh/aws/yenpus-hub-key.pem ubuntu@<ip>
```

**Restart Hub:**
```bash
sudo systemctl restart yenpus-hub
```

**Tail Logs:**
```bash
sudo journalctl -u yenpus-hub -f
```

**Health Check:**
```bash
curl http://<ip>:8000/health
```

**Deploy Update:**
```bash
cd /home/ubuntu/yenpus-python && git pull && sudo systemctl restart yenpus-hub
```

---

## Appendix B — Contact & Escalation

| Situation | Contact |
|---|---|
| Hub is down and blocking a demo | Chirag Rajput |
| AWS billing anomaly | AWS Support + finance |
| Security incident (suspicious login) | Terminate instance immediately, then contact team lead |
| Code deploy questions | Chirag Rajput |

---

**Document version:** 1.0
**Last updated:** {{ date }}
**Owner:** DevOps
**Reviewers:** Chirag Rajput (Engineering)
