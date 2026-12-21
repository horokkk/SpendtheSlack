#!/usr/bin/env bash
# exp0 preflight — GPU/권한/폴링 확인. 실패 항목은 관리자 요청 목록.
set -u
PASS=0; FAIL=0
ok(){ echo "  [OK] $1"; PASS=$((PASS+1)); }
bad(){ echo "  [FAIL] $1"; FAIL=$((FAIL+1)); }

echo "== 1. GPU 인벤토리 =="
nvidia-smi --query-gpu=index,name,driver_version,persistence_mode,power.limit,power.min_limit,power.max_limit,clocks.sm,clocks.max.sm --format=csv || { bad "nvidia-smi 자체 실패"; exit 1; }

echo "== 2. 전력 폴링 (무권한) =="
if nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits >/dev/null 2>&1; then
  ok "power.draw 읽기"
else bad "power.draw 읽기"; fi

echo "== 3. pynvml =="
if python3 -c "import pynvml,sys; pynvml.nvmlInit(); h=pynvml.nvmlDeviceGetHandleByIndex(0); print('   pynvml power(mW):', pynvml.nvmlDeviceGetPowerUsage(h))" 2>/dev/null; then
  ok "pynvml (고해상도 폴링 사용)"
else echo "  [WARN] pynvml 없음 → nvidia-smi 폴백 (해상도 ~100ms, 실험엔 충분)"; fi

echo "== 4. sudo -lgc (생명줄) =="
MAXC=$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits | head -1 | tr -d ' ')
if sudo -n nvidia-smi -lgc "${MAXC}","${MAXC}" >/dev/null 2>&1; then
  ok "-lgc 설정"
  sudo -n nvidia-smi -rgc >/dev/null 2>&1 && ok "-rgc 해제" || bad "-rgc 해제 (수동 해제 필요!)"
else
  bad "-lgc: sudo 비번 필요하거나 권한 없음 → 'sudo -v' 후 재시도, 그래도 안 되면 관리자에게 NOPASSWD:/usr/bin/nvidia-smi 요청"
fi

echo "== 5. (선택) -pl 캡 =="
sudo -n nvidia-smi -q -d POWER >/dev/null 2>&1 && ok "-pl 쿼리" || echo "  [WARN] -pl은 보조 노브 — 없어도 #0 진행 가능"

echo "== 6. (선택) ncu 카운터 (Fig3용) =="
if command -v ncu >/dev/null 2>&1; then
  ncu --query-metrics >/dev/null 2>&1 && ok "ncu" || echo "  [WARN] ncu 권한(ERR_NVGPUCTRPERM 가능성) — Fig3은 dT/df 폴백"
else echo "  [WARN] ncu 미설치 — Fig3은 dT/df 폴백"; fi

echo; echo "PASS=$PASS FAIL=$FAIL"
[ "$FAIL" -eq 0 ] && echo ">> #0a 발사 가능: sudo -v && python3 exp0a_clock_ladder.py --points 8"
