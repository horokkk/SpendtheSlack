#!/bin/bash
# oracle 통합 러너(가드판): 빈 GPU 대기 -> 1단(4클럭 전수) -> 숏리스트 -> 2단(11+5점).
# 포인트마다 침입자 감시(20s 샘플), 오염 시 그 포인트 재측정(3회). 대기 중 클럭 잠금 해제.
PW="${LGC_PASS:?set LGC_PASS=<sudo password> before running}"
log(){ echo "[guard $(date -u "+%m/%d %H:%M:%S")] $*"; }
napps(){ nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader | sed "/^$/d" | wc -l; }
unlockall(){ echo $PW | sudo -S -p "" nvidia-smi -i $G -rgc >/dev/null 2>&1; echo $PW | sudo -S -p "" nvidia-smi -i $G -rmc >/dev/null 2>&1; }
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
G=""
while [ -z "$G" ]; do
  for g in 0 1; do
    if [ $(napps $g) -eq 0 ]; then G=$g; break; fi
  done
  [ -z "$G" ] && { log "both GPUs busy, waiting..."; sleep 300; }
done
log "picked GPU $G"
wait_free
log "GPU $G stable-free, campaign start"
run_point(){ # $1=script $2=tag $3=clk $4=mem(14001|7001) $5=extra
  local script=$1 tag=$2 clk=$3 mem=$4 extra=$5
  for try in 1 2 3; do
    wait_free
    echo $PW | sudo -S -p "" nvidia-smi -i $G -lgc $clk,$clk >/dev/null
    [ "$mem" = "7001" ] && echo $PW | sudo -S -p "" nvidia-smi -i $G -lmc 7001,7001 >/dev/null
    sleep 2
    local smp=/tmp/exp0j_smp_$$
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
for clk in 2842 2200 1800 1300; do
  run_point ~/exp0_power/exp0h_v2.py v2clk$clk $clk 14001 ""
done
~/mf/envs/pw/bin/python ~/exp0_power/build_oracle_shortlist.py || { log SHORTLIST_FAIL; exit 1; }
SUB=~/exp0_power/out/oracle_subset.json
for clk in 2842 2767 2692 2617 2542 2467 2392 2317 2242 2167 2092 2017 1942 1867 1792 1717 1642 1567 1492 1417 1342 1267 1192 1117 1042; do
  run_point ~/exp0_power/exp0h_v2f.py c${clk}m14001 $clk 14001 "--subset $SUB"
done
for clk in 2842 2542 2242 2017 1792 1567 1342 1117; do
  run_point ~/exp0_power/exp0h_v2f.py c${clk}m7001 $clk 7001 "--subset $SUB"
done
unlockall
log "EXP0J_ALL_DONE GPU$G"
