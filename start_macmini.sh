#!/bin/bash
# MiniSkydive Mac mini one-shot launcher:
#   source .env.local -> check ECS reachability -> ensure dashscope -> start ASR bridge(8090) -> doctor -> brain+app
# Usage: copy this file, .env.local and config.toml into the MiniSkydive repo root, run ./install.sh first, then ./start_macmini.sh
set -uo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1

if [ ! -f .env.local ]; then
  echo "[ERR] .env.local not found in $ROOT (copy it from the setup bundle first)" >&2
  exit 1
fi
chmod 600 .env.local 2>/dev/null || true
set -a
# shellcheck disable=SC1091
source .env.local
set +a

if [ ! -x .venv/bin/python ]; then
  echo "[ERR] .venv missing. Run ./install.sh in $ROOT first." >&2
  exit 1
fi
mkdir -p "$HOME/Library/Logs/Skydive-Agent"

echo "[1/5] ECS reachability (8001 http / 8003 ws_session / 8004 ws_chat)"
for p in 8001 8003 8004; do
  if nc -z -G 2 8.160.124.134 "$p" >/dev/null 2>&1; then
    echo "  [OK] 8.160.124.134:$p reachable"
  else
    echo "  [WARN] 8.160.124.134:$p NOT reachable (direct). Use the SSH tunnel fallback in README.md, then re-run."
  fi
done

echo "[2/5] Ensure dashscope (needed by scripts/asr_bridge.py)"
if ! .venv/bin/python -c "import dashscope" >/dev/null 2>&1; then
  echo "  installing dashscope into .venv ..."
  .venv/bin/python -m pip install -q dashscope || echo "  [WARN] pip install dashscope failed; install manually"
fi

echo "[3/5] ASR bridge on ws://127.0.0.1:8090"
if lsof -nP -iTCP:8090 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "  [OK] 8090 already listening (reusing existing asr_bridge)"
else
  nohup .venv/bin/python scripts/asr_bridge.py 8090 > "$HOME/Library/Logs/Skydive-Agent/asr_bridge.log" 2>&1 &
  sleep 2
  if lsof -nP -iTCP:8090 -sTCP:LISTEN >/dev/null 2>&1; then
    echo "  [OK] asr_bridge started"
  else
    echo "  [ERR] asr_bridge failed to start; tail of log:"
    tail -n 10 "$HOME/Library/Logs/Skydive-Agent/asr_bridge.log" 2>/dev/null || true
  fi
fi

echo "[4/5] doctor"
./start_app.sh doctor || true

echo "[5/5] brain + app (start_app.sh app)"
./start_app.sh app

echo ""
echo "[OK] Done. health: http://127.0.0.1:8790/health"
echo "     logs:   ~/Library/Logs/Skydive-Agent/{brain.log,asr_bridge.log}"
echo "     smoke:  curl -s -X POST http://127.0.0.1:8790/v1/input/text -H 'Content-Type: application/json' -d '{\"text\":\"2加3等于几？只回答数字\",\"wait\":true,\"session_id\":\"macmini_smoke\"}'"
