#!/bin/bash
# cold-L2 재측정 (#0sc) — GPU0 전용. 러너 패턴=mn3/0s (PW-sudo, lock selftest, stable-free 대기, 침입자 샘플러, 시대 메타).
# ⚠️이 스크립트는 '준비'용: 명시 발사 전까지 실행하지 말 것.
PW="${LGC_PASS:?set LGC_PASS=<sudo password> before running}"
G=0
PY=~/mf/envs/pw/bin/python
LOG=~/exp0sc.log
# 6 shape: config문 승자 4 + 내장 대조군(32x4096x14336=ws 118MB>L2라 이미 cold) + 최소 ws(격차 최대 예상)
SHAPES="16x1536x1536,16x1536x4608,16x1536x8192,16x3072x1536,16x4096x1536,16x5632x1536,16x6144x4096,18x1536x1536,18x1536x4608,18x1536x8192,18x4096x1536,80x4096x4608,80x4096x21844,98x5632x1536,98x6144x4096,613x4096x8192,4096x4096x4096"
GO=~/GO_EXP0SC
source ~/exp0_guard.sh
# WARN: gate replaced by guard v2, but mid-run early abort (g_watch) NOT retrofitted.
#       An intruder arriving mid-point still burns the whole point, judged DIRTY after.
log(){ echo "[guard $(date -u "+%m/%d %H:%M:%S")] $*" >> $LOG; }
era(){ nvidia-smi -i $G --query-gpu=power.limit,temperature.gpu,clocks.sm,clocks.mem --format=csv,noheader >> $LOG; }
napps(){ nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | sed "/^$/d" | wc -l; }
lock(){ echo $PW | sudo -S -p "" nvidia-smi -i $G -lgc $1,$1 >/dev/null 2>&1; }
unlockall(){ echo $PW | sudo -S -p "" nvidia-smi -i $G -rgc >/dev/null 2>&1; echo $PW | sudo -S -p "" nvidia-smi -i $G -rmc >/dev/null 2>&1; }
lock 2842; sleep 2
CUR=$(nvidia-smi -i $G --query-gpu=clocks.sm --format=csv,noheader,nounits 2>/dev/null)
unlockall
if [ -z "$CUR" ] || [ "$CUR" -lt 2000 ]; then log "LOCK_SELFTEST_FAIL cur=$CUR"; exit 1; fi
log "lock selftest OK (sm=$CUR)"
# --- gate v2: user GO token required (container/root/reservation occupancy is undetectable) ---
g_forensics
g_wait_go "$GO"
log "GO received - verifying GPU$G actually idle (120s sampling)"
until g_free 120; do
  log "GPU$G shows activity despite GO token - waiting 120s"
  sleep 120
done
log "GPU$G stable-free, cold campaign start"
run_point(){
  local tag=$1 clk=$2
  for try in 1 2; do
    lock $clk
    log "point $tag era:"; era
    SMP=/tmp/exp0sc_smp_$$
    : > $SMP
    ( while true; do nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader >> $SMP 2>/dev/null; sleep 10; done ) &
    SPID=$!
    EXP0_SHAPES=$SHAPES GPU_IDX=$G CUDA_VISIBLE_DEVICES=$G $PY ~/exp0_power/exp0sc_cold.py --tag $tag >> $LOG 2>&1
    rc=$?
    kill $SPID 2>/dev/null
    intruders=$(sort -u $SMP | sed "/^$/d" | wc -l)
    log "point $tag end era:"; era
    unlockall
    if [ $rc -eq 0 ] && [ "$intruders" -le 1 ]; then log "point $tag CLEAN (try $try)"; break
    else log "point $tag DIRTY/FAIL rc=$rc intruders=$intruders (try $try)"; fi
  done
}
run_point c2842 2842
run_point c2242 2242
log "EXP0SC_A_DONE"

# ---- Stage B: 메모리 축 요인설계 (A 결과에서 config 3종 추출 후) ----
CFGS=$($PY ~/exp0_power/pick_cfgs.py ~/exp0_power/out/exp0sc_c2842.csv 2>>$LOG)
log "stage B cfgs: $CFGS"
if [ -n "$CFGS" ]; then
  for try in 1 2; do
    lock 2842
    log "point sd_c2842 era:"; era
    SMP=/tmp/exp0sd_smp_$$; : > $SMP
    ( while true; do nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader >> $SMP 2>/dev/null; sleep 10; done ) &
    SPID=$!
    EXP0_SHAPES=$SHAPES EXP0_CFGS="$CFGS" GPU_IDX=$G CUDA_VISIBLE_DEVICES=$G $PY ~/exp0_power/exp0sd_mem.py --tag c2842 >> $LOG 2>&1
    rc=$?; kill $SPID 2>/dev/null
    intruders=$(sort -u $SMP | sed "/^$/d" | wc -l)
    unlockall
    if [ $rc -eq 0 ] && [ "$intruders" -le 1 ]; then log "point sd_c2842 CLEAN (try $try)"; break
    else log "point sd_c2842 DIRTY/FAIL rc=$rc intruders=$intruders (try $try)"; fi
  done
else
  log "stage B skipped (no cfgs)"
fi
unlockall
log "EXP0SC_DONE"
