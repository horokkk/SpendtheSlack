#!/bin/bash
# === #0v (5-arm) : 계측 바닥 진단 + 표준 베이스라인 재정초 ===
# 배경: (1) survey 16 shape 중 10개 min_t가 FLOP 5.3배 차이에도 12.2~13.3us 고정
#       (2) RLDX 하네스 37,056 측정에 q=2.065us 양자 재현(p<0.005) -> 올리브2에도 있나
#       (3) 문헌 표준 = cuBLAS / torch.compile / 손작성 Triton. Triton은 cuBLAS의 60~100%.
#           우리 144-config는 split-K가 없어 그 수준 미달 의심 -> 약한 베이스라인 위의 '문'
# arms: null / torch(cuBLAS) / tcomp(max-autotune) / our144 / trisk(split-K 360) + graph 진단
# 소요: ~25~40분 (tcomp 컴파일 + splitK 360-config 오토튠 포함). 5분 아님.
# 결과에 따라 #0sc cold 캠페인 발사 여부와 베이스라인 교체 여부가 갈림.
PW="${LGC_PASS:?set LGC_PASS=<sudo password> before running}"
G=0
PY=~/mf/envs/pw/bin/python
LOG=~/exp0v.log
GO=~/GO_EXP0V
source ~/exp0_guard.sh

lock(){ echo $PW | sudo -S -p "" nvidia-smi -i $G -lgc $1,$1 >/dev/null 2>&1; }
unlockall(){ echo $PW | sudo -S -p "" nvidia-smi -i $G -rgc >/dev/null 2>&1; echo $PW | sudo -S -p "" nvidia-smi -i $G -rmc >/dev/null 2>&1; }

g_log "=== #0v 5-arm 바닥진단 + 베이스라인 재정초 ==="

lock 2842; sleep 2
CUR=$(nvidia-smi -i $G --query-gpu=clocks.sm --format=csv,noheader,nounits 2>/dev/null)
unlockall
if [ -z "$CUR" ] || [ "$CUR" -lt 2000 ]; then g_log "LOCK_SELFTEST_FAIL cur=$CUR"; exit 1; fi
g_log "lock selftest OK (sm=$CUR)"

g_forensics
g_wait_go "$GO"
g_log "GO received - verifying GPU$G idle (120s)"
until g_free 120; do g_log "activity seen, waiting"; sleep 120; done

# survey CSV에서 shape별 argmin-t config 추출 (우리 144공간의 최선을 our144 arm으로)
CFGS=$($PY - <<'PYX'
import csv, json, os
p = os.path.expanduser("~/exp0_power/out/exp0h_s1_c2842.csv")
best = {}
for r in csv.DictReader(open(p)):
    try: t = float(r["median_us"])
    except: continue
    if t <= 0: continue
    sh = r["shape"]
    cfg = [int(r["BM"]), int(r["BN"]), int(r["BK"]), int(r["warps"]), int(r["stages"])]
    if sh not in best or t < best[sh][0]: best[sh] = (t, cfg)
print(json.dumps({k: v[1] for k, v in best.items()}))
PYX
)
g_log "cfgs extracted: ${#CFGS} chars"

lock 2842
g_log "era:"; g_era
EXP0V_SHAPES="16x1536x1536,16x1536x4608,16x1536x8192,18x4096x1536,16x5632x1536,98x6144x4096,613x4096x8192" \
EXP0V_CFGS="$CFGS" EXP0V_OUT=~/exp0_power/out/exp0v5.json \
GPU_IDX=$G CUDA_VISIBLE_DEVICES=$G $PY ~/exp0_power/exp0v_floor5.py >> $LOG 2>&1
rc=$?
unlockall
g_log "exp0v5 rc=$rc"
g_log "EXP0V_ALLDONE"
