#!/bin/bash
# A+B 킬테스트 러너(가드판): oracle 캠페인(EXP0J_ALL_DONE) 후 자동 시작.
# A: 자원축 확장 전수(W 1~16, S 1~4) @2842 / B: 챔피언 subset mem 14001 vs 7001 쌍대.
PW="${LGC_PASS:?set LGC_PASS=<sudo password> before running}"
log(){ echo "[guard $(date -u "+%m/%d %H:%M:%S")] $*"; }
napps(){ nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader | sed "/^$/d" | wc -l; }
unlockall(){ echo $PW | sudo -S -p "" nvidia-smi -i $G -rgc >/dev/null 2>&1; echo $PW | sudo -S -p "" nvidia-smi -i $G -rmc >/dev/null 2>&1; }
while ! grep -q EXP0J_ALL_DONE ~/exp0j_all.log 2>/dev/null; do sleep 300; done
G=$(grep -o "picked GPU [01]" ~/exp0j_all.log | tail -1 | awk "{print \$3}")
[ -z "$G" ] && G=0
log "oracle done, using GPU $G"
wait_free(){
  while true; do
    ok=1
    for i in 1 2 3; do
      if [ $(napps $G) -ne 0 ]; then ok=0; break; fi
      sleep 60
    done
    [ $ok -eq 1 ] && return
    log "GPU$G occupied, waiting..."; sleep 240
  done
}
run_point(){ # $1=script $2=tag $3=clk $4=mem $5=extra
  local script=$1 tag=$2 clk=$3 mem=$4 extra=$5
  for try in 1 2 3; do
    wait_free
    echo $PW | sudo -S -p "" nvidia-smi -i $G -lgc $clk,$clk >/dev/null
    [ "$mem" = "7001" ] && echo $PW | sudo -S -p "" nvidia-smi -i $G -lmc 7001,7001 >/dev/null
    sleep 2
    local smp=/tmp/exp0k_smp_$$
    rm -f $smp
    ( while true; do nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader >> $smp; sleep 20; done ) &
    local SP=$!
    GPU_IDX=$G CUDA_VISIBLE_DEVICES=$G ~/mf/envs/pw/bin/python $script --tag $tag $extra
    local rc=$?
    kill $SP 2>/dev/null
    local uniq=$(sort -u $smp 2>/dev/null | sed "/^$/d" | wc -l)
    rm -f $smp
    unlockall
    if [ $rc -eq 0 ] && [ $uniq -le 1 ]; then log "point $tag CLEAN (try $try)"; return 0; fi
    log "point $tag dirty/fail (uniqpids=$uniq rc=$rc), retrying"
  done
  log "point $tag GIVEUP"; return 1
}
run_point ~/exp0_power/exp0k_resource.py w2842 2842 14001 ""
~/mf/envs/pw/bin/python ~/exp0_power/build_b_subset.py || { log B_SUBSET_FAIL; exit 1; }
BSUB=~/exp0_power/out/b_subset.json
run_point ~/exp0_power/exp0h_v2f.py bmem14001 2842 14001 "--subset $BSUB"
run_point ~/exp0_power/exp0h_v2f.py bmem7001 2842 7001 "--subset $BSUB"
unlockall
log "EXP0K_DONE GPU$G"
