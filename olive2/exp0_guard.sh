#!/bin/bash
# === exp0 공유 가드 라이브러리 (12/21) ===
# 배경: 기존 가드는 --query-compute-apps 로만 점유를 판정 → 컨테이너/root 작업을 못 봄.
#       12/21 사례: GPU0이 user 기준 점유 중인데 텔레메트리는 전 항목 유휴 판독(0%/14.5W/180MHz/pmon 공란).
# 설계: 실패를 둘로 분리.
#   (1) 기술적 미탐지 → 다중신호 + 시간축 샘플링으로 보강 (아래 g_free)
#   (2) 사회적 점유(예약) → 탐지 불가. 사용자 발급 GO 토큰으로만 통과 (아래 g_wait_go)
# 사용법: source ~/exp0_guard.sh  (G, PW, LOG 를 미리 정의할 것)

g_log(){ echo "[guard $(date -u "+%m/%d %H:%M:%S")] $*" >> $LOG; }
g_era(){ nvidia-smi -i $G --query-gpu=power.limit,temperature.gpu,clocks.sm,clocks.mem --format=csv,noheader >> $LOG; }

g_napps(){ nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | sed "/^$/d" | wc -l; }
g_pidset(){ nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | sed "/^$/d" | sort -u | tr "\n" " "; }
g_mem(){ nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits; }

# --- (1) 기술적 미탐지 보강: 순간 판독 대신 N초 연속 1Hz 샘플링의 '최대값'으로 판정 ---
#     이유: 커널 사이 공백에 0%를 읽는 것이 기존 오탐의 주원인.
# 반환 0 = 비어있음 / 1 = 점유
g_free(){
  local secs=${1:-60} mx_u=0 mx_p=0 mx_m=0 u p m
  for ((i=0;i<secs;i++)); do
    read u p m < <(nvidia-smi -i $G --query-gpu=utilization.gpu,power.draw,memory.used \
                   --format=csv,noheader,nounits | tr -d ' ' | tr ',' ' ')
    u=${u%%.*}; p=${p%%.*}; m=${m%%.*}
    (( u > mx_u )) && mx_u=$u
    (( p > mx_p )) && mx_p=$p
    (( m > mx_m )) && mx_m=$m
    sleep 1
  done
  local napp=$(g_napps)
  g_log "g_free(${secs}s): max util=${mx_u}% power=${mx_p}W mem=${mx_m}MiB apps=${napp}"
  # 임계: util>5% | power>80W | mem>100MiB | 보이는 프로세스 존재  → 점유
  if (( mx_u > 5 || mx_p > 80 || mx_m > 100 || napp > 0 )); then return 1; fi
  return 0
}

# 포렌식 덤프: 가드가 못 보는 것을 사후 추적하기 위한 원본 기록
g_forensics(){
  g_log "--- forensics ---"
  nvidia-smi -i $G -q -d PIDS 2>&1 | sed -n '1,40p' >> $LOG
  { fuser -v /dev/nvidia$G 2>&1 | head -20; } >> $LOG
  nvidia-smi pmon -i $G -c 2 2>&1 | head -10 >> $LOG
  g_log "--- /forensics ---"
}

# --- (2) 사회적 점유: 사용자 발급 GO 토큰 (탐지 불가능한 예약에 대한 유일한 해법) ---
#     토큰은 1회용 — 집어들면 즉시 삭제. 묵은 토큰이 미래의 런을 자동 승인하는 사고 방지.
g_wait_go(){
  local tok=$1
  if [ ! -f "$tok" ]; then
    g_log "WAITING FOR GO TOKEN: $tok   (사용자가 'touch $tok' 해야 측정 시작)"
    while [ ! -f "$tok" ]; do sleep 30; done
  fi
  rm -f "$tok"
  g_log "GO token consumed — user authorized launch"
}

# --- 측정 중 감시 + 조기 중단 ---
# 기존: 포인트(최대 2h) 끝난 뒤에야 오염 판정 → 2h 낭비. 개선: 오염 감지 즉시 kill.
# $1=감시대상 PID  $2=샘플파일  $3=우리 메모리 피크 허용치(MiB)
g_watch(){
  local target=$1 smp=$2 margin=${3:-1500}
  local base_pids="$(g_pidset)" ourmax=0 u p m
  while kill -0 $target 2>/dev/null; do
    read u p m < <(nvidia-smi -i $G --query-gpu=utilization.gpu,power.draw,memory.used \
                   --format=csv,noheader,nounits | tr -d ' ' | tr ',' ' ')
    m=${m%%.*}
    echo "$(date -u +%H:%M:%S) u=$u p=$p m=$m pids=$(g_pidset)" >> $smp
    (( m > ourmax )) && ourmax=$m
    # 새 PID 등장 → 즉시 중단
    for pid in $(g_pidset); do
      case " $base_pids " in
        *" $pid "*) ;;
        *) if [ "$pid" != "$target" ]; then
             g_log "INTRUDER PID $pid detected → aborting point early (saved wall time)"
             kill -TERM $target 2>/dev/null; sleep 5; kill -KILL $target 2>/dev/null
             return 1
           fi ;;
      esac
    done
    # 메모리가 우리 피크+margin 초과 → 보이지 않는 점유자 의심, 즉시 중단
    if (( m > ourmax + margin )); then
      g_log "MEMORY JUMP ${m}MiB > peak+${margin} → invisible intruder suspected, aborting early"
      kill -TERM $target 2>/dev/null; sleep 5; kill -KILL $target 2>/dev/null
      return 1
    fi
    sleep 10
  done
  return 0
}
