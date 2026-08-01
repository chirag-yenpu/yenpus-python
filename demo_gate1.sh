#!/bin/bash
# ============================================================
#  YenPUs Gate 1 — 2-minute Terminal Demo
# ============================================================
#  Zero-clicks demo. Starts Hub, generates payload, simulates
#  the phone running Kotlin math, verifies cosine = 1.0, cleans up.
#
#  Run:  bash demo_gate1.sh
# ============================================================

set -e

BLUE='\033[1;34m'; GREEN='\033[1;32m'; YELLOW='\033[1;33m'; CYAN='\033[1;36m'
BOLD='\033[1m'; DIM='\033[2m'; NC='\033[0m'

cleanup() {
    if [ -n "$HUB_PID" ] && kill -0 "$HUB_PID" 2>/dev/null; then
        kill "$HUB_PID" 2>/dev/null || true
        wait "$HUB_PID" 2>/dev/null || true
    fi
    pkill -f "uvicorn hub_server.main" 2>/dev/null || true
}
trap cleanup EXIT

# ─────────────────────────────────────────────────────────────
echo ""
echo -e "${BLUE}${BOLD}════════════════════════════════════════════════════════════════════${NC}"
echo -e "${BLUE}${BOLD}  YenPUs Gate 1 — Mobile LoRA Gradient Validation Demo${NC}"
echo -e "${BLUE}${BOLD}════════════════════════════════════════════════════════════════════${NC}"
echo ""
echo -e "  ${CYAN}Gate 1 = 'Can the phone correctly compute a LoRA gradient?'${NC}"
echo -e "  ${CYAN}This is the foundational check the entire YenPUs product depends on.${NC}"
echo ""
echo -e "  ${DIM}Status: Phase 0-3 complete. Hub tested. Kotlin math verified.${NC}"
echo -e "  ${DIM}Pending: emulator build (Gradle tooling), AWS Hub deployment.${NC}"
echo ""

# ─────────────────────────────────────────────────────────────
echo -e "${BLUE}${BOLD}──── [1/2] Starting Hub on localhost:8000 ────${NC}"
echo ""

pkill -f "uvicorn hub_server.main" 2>/dev/null || true
sleep 1

rm -rf /Users/chiragrajput/yenpus-sdk/hub_data 2>/dev/null || true

uvicorn hub_server.main:app --host 127.0.0.1 --port 8000 --log-level error &
HUB_PID=$!

for i in {1..20}; do
    if curl -s http://127.0.0.1:8000/health > /dev/null 2>&1; then
        break
    fi
    sleep 1
done

if ! curl -s http://127.0.0.1:8000/health > /dev/null 2>&1; then
    echo -e "  ${YELLOW}✗ Hub failed to start. Exiting.${NC}"
    exit 1
fi

echo -e "${GREEN}  ✓ Hub started (PID $HUB_PID)${NC}"
echo -e "${CYAN}  ▸ curl http://127.0.0.1:8000/health${NC}"
curl -s http://127.0.0.1:8000/health | python -m json.tool | sed 's/^/    /'

sleep 1

# ─────────────────────────────────────────────────────────────
echo ""
echo -e "${BLUE}${BOLD}──── [2/2] Running end-to-end Gate 1 pipeline ────${NC}"

python scripts/gate1_demo_verifier.py \
    --hub http://127.0.0.1:8000 \
    --job-id gate1-live-demo-$(date +%s)

# ─────────────────────────────────────────────────────────────
echo ""
echo -e "${BLUE}${BOLD}════════════════════════════════════════════════════════════════════${NC}"
echo -e "${BLUE}${BOLD}  Demo complete.${NC}"
echo -e "${BLUE}${BOLD}════════════════════════════════════════════════════════════════════${NC}"
echo ""
