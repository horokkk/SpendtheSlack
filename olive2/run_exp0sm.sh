#!/bin/bash
# === #0sm : M-스윕 통제실험 (가드 v2) ===
# 목적: 16x1536x4608(config문 -9.8%) vs 40x1536x4608(전압문 -21%)은 K,N 동일·M만 다른데 문이 뒤집힘.
#       K=1536, N=4608 고정 + M만 스윕 → 문의 전이점을 통제변수로 측정.
# 가드 v2 변경점(12/21): ①사용자 GO 토큰 필수(사회적 점유=예약은 탐지 불가) ②다중신호·시간축 샘플링
#       ③측정 중 침입 감지 시 조기 중단(기존엔 2h 다 쓰고 DIRTY 판정) ④포렌식 덤프 ⑤재시도 전 재대기
PW="${LGC_PASS:?set LGC_PASS=<sudo password> before running}"
G=0
PY=~/mf/envs/pw/bin/python
LOG=~/exp0sm.log
GO=~/GO_EXP0SM
source ~/exp0_guard.sh

MS="8 12 16 18 20 24 28 32 40 48 64 80 98 128"
K=1536
N=4608
CLOCKS="2842 2242 1642"   # 1042는 oracle/survey서 전 shape 손해 확인 → 제외
MEMPT=7001                # 대역폭문 포인트 (0 이면 건너뜀)
SHAPES=$(for m in $MS; do printf "%sx%sx%s," "$m" "$K" "$N"; done | sed 's/,$//')

lock(){ echo $PW | sudo -S -p "" nvidia-smi -i $G -lgc $1,$1 >/dev/null 2>&1; }
lockm(){ echo $PW | sudo -S -p "" nvidia-smi -i $G -lmc $1,$1 >/dev/null 2>&1; }
unlockall(){ echo $PW | sudo -S -p "" nvidia-smi -i $G -rgc >/dev/null 2>&1; echo $PW | sudo -S -p "" nvidia-smi -i $G -rmc >/dev/null 2>&1; }

g_log "=== #0sm M-sweep (guard v2) ==="
g_log "shapes=$SHAPES"
g_log "clocks=$CLOCKS mem=$MEMPT  shape_count=$(echo $SHAPES | tr ',' '\n' | wc -l)"

# --- 잠금 자가검증 (GPU 점유 없이 2초) ---
lock 2842; sleep 2
CUR=$(nvidia-smi -i $G --query-gpu=clocks.sm --format=csv,noheader,nounits 2>/dev/null)
unlockall
if [ -z "$CUR" ] || [ "$CUR" -lt 2000 ]; then g_log "LOCK_SELFTEST_FAIL cur=$CUR"; exit 1; fi
g_log "lock selftest OK (sm=$CUR)"

# --- 게이트 1: 사용자 GO 토큰 (예약 등 탐지 불가 점유에 대한 유일한 해법) ---
g_forensics
g_wait_go "$GO"

# --- 게이트 2: 토큰 받은 뒤에도 텔레메트리 재확인 (120s 연속 샘플링 최대값) ---
g_log "GO received — verifying GPU$G is actually idle (120s sampling)"
until g_free 120; do
  g_log "GPU$G shows activity despite GO token — waiting 120s"
  sleep 120
done
g_log "GPU$G verified free, M-sweep start"

run_point(){
  local tag=$1 clk=$2 mem=$3
  local SMP=/tmp/exp0sm_smp_${tag}
  for try in 1 2 3; do
    [ "$mem" != "0" ] && lockm $mem
    lock $clk
    g_log "point $tag try $try era:"; g_era
    : > $SMP
    EXP0_SHAPES=$SHAPES GPU_IDX=$G CUDA_VISIBLE_DEVICES=$G $PY ~/exp0_power/exp0s_survey.py --tag $tag >> $LOG 2>&1 &
    local CHILD=$!
    g_watch $CHILD $SMP 1500
    local wrc=$?
    wait $CHILD; local rc=$?
    g_log "point $tag end era:"; g_era
    unlockall
    # 텔레메트리 요약 (오염을 사후에도 볼 수 있게)
    g_log "point $tag telemetry: $(awk '{for(i=1;i<=NF;i++){if($i~/^u=/){u=substr($i,3)+0; if(u>mu)mu=u} if($i~/^p=/){p=substr($i,3)+0; if(p>mp)mp=p} if($i~/^m=/){m=substr($i,3)+0; if(m>mm)mm=m}}} END{printf "samples=%d maxutil=%d%% maxpower=%dW maxmem=%dMiB", NR, mu, mp, mm}' $SMP 2>/dev/null)"
    if [ $wrc -eq 0 ] && [ $rc -eq 0 ]; then
      g_log "point $tag CLEAN (try $try)"
      return 0
    fi
    g_log "point $tag DIRTY/FAIL wrc=$wrc rc=$rc (try $try)"
    [ $try -lt 3 ] && { g_log "waiting for GPU$G to free before retry"; until g_free 60; do g_log "still occupied, waiting"; sleep 120; done; }
  done
  g_log "point $tag FAILED after 3 tries — continuing with remaining points (partial dataset)"
  return 1
}

for clk in $CLOCKS; do
  run_point sm1_c$clk $clk 0
done
if [ "$MEMPT" != "0" ]; then
  run_point sm1_c2842m$MEMPT 2842 $MEMPT
fi
unlockall
g_log "EXP0SM_DONE"
