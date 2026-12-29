#!/bin/bash
# MiniSkydive Mac mini 一键刷新：清旧授权记录/旧进程 -> 重启 brain+App -> 触发全新授权弹窗
#
# 用法:
#   ./refresh_app.sh             清掉 ai.miniskydive.app 的旧 TCC 记录并重启（系统重新弹授权，点允许即可）
#   ./refresh_app.sh --keep-tcc  保留已有授权、只重启进程（稳定签名授权成功后的日常用法，不用重复点）
#   ./refresh_app.sh --build     先重新编译 App（bundle.sh）再执行上述流程
#
# 说明: App 现用固定自签名证书 "Skydive-Agent Dev" 签名，TCC 按证书认身份；
#       授权一次后重编译不再掉权限，日常只需 --keep-tcc（或直接 ./start_macmini.sh）。
#       仅当再次出现"设置里开关已开但 App 不认"的陈旧记录时才需要默认模式清记录。
set -uo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1

KEEP_TCC=0
BUILD=0
for arg in "$@"; do
  case "$arg" in
    --keep-tcc) KEEP_TCC=1 ;;
    --build)    BUILD=1 ;;
    *) echo "[ERR] unknown arg: $arg (use --keep-tcc / --build)" >&2; exit 1 ;;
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
  echo "[3/5] keep existing TCC grants (--keep-tcc)"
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
echo "  1) 系统会依次弹 麦克风 / 屏幕录制 授权弹窗 -> 点允许"
echo "  2) 辅助功能: 系统设置 -> 隐私与安全性 -> 辅助功能 -> 打开 MiniSkydive 开关"
echo "  3) 授完后点浮条上的「重新启动」(或再跑 ./refresh_app.sh --keep-tcc) 让权限生效"
echo "  验收: ./start_app.sh doctor   |   curl -s http://127.0.0.1:8790/health"
curl -s --max-time 5 http://127.0.0.1:8790/health \
  | python3 -c "import json,sys; d=json.load(sys.stdin); p=d['permissions']; print('  brain perms now: screen_recording=%s accessibility=%s' % (p['screen_recording'], p['accessibility']))" \
  2>/dev/null || true