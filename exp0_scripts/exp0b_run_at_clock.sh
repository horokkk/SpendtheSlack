#!/usr/bin/env bash
# #0b 래퍼: 클럭 고정 → 임의 커맨드(기존 config 스윕) 실행 → 해제. 전력로그 동반.
# 사용: bash exp0b_run_at_clock.sh <MHZ> -- <커맨드...>
#   예: bash exp0b_run_at_clock.sh 1500 -- python3 full_sweep.py --out sweep_1500.csv
# 두 클럭의 스윕 결과를 비교해 (a) latency 챔피언 vs 에너지 챔피언 (b) 클럭별 플립 판정.
set -euo pipefail
MHZ="$1"; shift; [ "$1" = "--" ] && shift
HERE="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$HERE/out"
PLOG="$HERE/out/power_sweep_${MHZ}_$(date +%m%d_%H%M).csv"

cleanup(){ sudo -n nvidia-smi -rgc >/dev/null 2>&1 || true; kill "$MONPID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

sudo -n nvidia-smi -lgc "$MHZ","$MHZ"
echo "[exp0b] clock locked @ ${MHZ}MHz, power log -> $PLOG"
( echo "t,power_w,sm_mhz"
  while :; do
    echo "$(date +%s.%N),$(nvidia-smi --query-gpu=power.draw,clocks.sm --format=csv,noheader,nounits | tr -d ' ')"
    sleep 0.1
  done ) > "$PLOG" & MONPID=$!

"$@"
echo "[exp0b] done @ ${MHZ}MHz — 스윕 산출물은 전 config 원본째 보존할 것 (top-1만 남기기 금지)"
