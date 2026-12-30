#!/bin/bash
# MiniSkydive Mac mini 一键刷新：清旧授权记录/旧进程 -> 重启 brain+App -> 触发全新授权弹窗
#
# 用法:
#   ./refresh_app.sh             保留授权、重启 brain+App（默认；固定证书签名下重编不再掉权限，日常用这个）
#   ./refresh_app.sh --build     先重新编译 App（bundle.sh）再重启（同样默认保留授权）
#   ./refresh_app.sh --reset-tcc 仅当再次出现"设置里开关已开但 App 不认"时：清 TCC 旧记录并重启（会重新弹授权）
#
# 说明: App 用固定自签名证书 "Skydive-Agent Dev" 签名（缺失时 bundle.sh 会自动调用
#       scripts/setup_dev_signing.sh 创建并信任），TCC 按证书认身份，designated requirement 固定为
#       identifier "ai.miniskydive.app" + certificate leaf，授权一次后重编译不再掉权限。
set -uo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1

KEEP_TCC=1
BUILD=0
for arg in "$@"; do
  case "$arg" in
    --keep-tcc)  KEEP_TCC=1 ;;
    --reset-tcc) KEEP_TCC=0 ;;
    --build)     BUILD=1 ;;
    *) echo "[ERR] unknown arg: $arg (use --keep-tcc / --reset-tcc / --build)" >&2; exit 1 ;;
  esac
done

echo "[1/5] stop old brain & ALL MiniSkydive instances"
./start_app.sh stop >/dev/null 2>&1 || true
pkill -x MiniSkydive 2>/dev/null || true
sleep 1

if [ "$BUILD" = 1 ]; then
  echo "[2/5] rebuild App (app/scripts/bundle.sh)"
  ./app/scripts/bundle.sh || exit 1
else
  echo "[2/5] skip rebuild (add --build to recompile)"
fi

if [ "$KEEP_TCC" = 1 ]; then
  echo "[3/5] keep existing TCC grants (stable signing identity)"
else
  echo "[3/5] reset stale TCC entries for ai.miniskydive.app"
  tccutil reset ScreenCapture ai.miniskydive.app
  tccutil reset Accessibility ai.miniskydive.app
  tccutil reset Microphone ai.miniskydive.app
fi

echo "[4/5] restart brain + ASR bridge + App (start_macmini.sh)"
./start_macmini.sh || exit 1

echo "[5/5] ensure single app instance"
sleep 3
if ! pgrep -x MiniSkydive >/dev/null 2>&1; then
  open -n "$ROOT/app/build/MiniSkydive.app"
  sleep 3
fi
PIDS="$(pgrep -x MiniSkydive || true)"
COUNT="$(printf '%s\n' "$PIDS" | grep -c . || true)"
if [ "$COUNT" -gt 1 ]; then
  echo "  [WARN] $COUNT instances found, keeping the oldest one"
  printf '%s\n' "$PIDS" | tail -n +2 | xargs kill 2>/dev/null || true
  sleep 1
fi
pgrep -x MiniSkydive >/dev/null 2>&1 && echo "  [OK] app running (pid $(pgrep -x MiniSkydive | head -1))" \
  || echo "  [ERR] app not running; check /tmp or Console for launch errors"

echo ""
echo "[OK] refresh done. Next steps:"
echo "  1) 首次从旧 ad-hoc 签名切到固定证书时需要重新授权一次：系统设置 -> 隐私与安全性 ->"
echo "     录屏与系统录音 / 辅助功能 / 麦克风 打开 MiniSkydive 开关（或等系统弹窗点允许）"
echo "  2) 之后重编 App 不再掉权限；如设置里开关已开但 App 不认，跑 ./refresh_app.sh --reset-tcc"
echo "  验收: ./start_app.sh doctor   |   curl -s http://127.0.0.1:8790/health"
curl -s --max-time 5 http://127.0.0.1:8790/health \
  | python3 -c "import json,sys; d=json.load(sys.stdin); p=d['permissions']; print('  brain perms now: screen_recording=%s accessibility=%s' % (p['screen_recording'], p['accessibility']))" \
  2>/dev/null || true