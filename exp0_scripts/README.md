# exp0_power — "Spend the Slack" 생사판정 하네스 (#0a / #0b / #0c)

작성: 2026-12-16 (<gpu-host> 대기 중 선작성). 박스 열리면 이 폴더째 복사 → preflight → 발사.

## 전제
- python3 + torch(cuda) 환경 (RLDX 백업 venv 또는 아무 torch env)
- `sudo nvidia-smi -lgc` 권한 (preflight가 확인)
- 전력 폴링은 무권한 (pynvml 또는 nvidia-smi)

## 순서
```bash
# 0) 박스에 복사
scp -r ~/Desktop/Libra/exp0_power <user>@<gpu-host>:~/

# 1) preflight — 권한/GPU/폴링 확인 (여기서 FAIL이면 관리자에게 sudo 요청)
bash preflight.sh

# 2) #0a — 클럭 사다리 (주제2 kill-test + 주제1 입력 생산) × (T, J). 기본: RLDX 실측 GEMM shape 15종 + 포화 대조군
sudo -v && python3 exp0a_clock_ladder.py --points 8
#    e2e 모드(스택 복원 후): 임의 커맨드를 각 클럭에서 실행
#    python3 exp0a_clock_ladder.py --points 6 --cmd "python3 rldx_step.py --iters 50"

# 3) #0b — 클럭 2점에서 config 스윕 재서열 (기존 스윕 커맨드를 래핑)
bash exp0b_run_at_clock.sh 3105 -- <기존 스윕 커맨드...>   # 최고클럭
bash exp0b_run_at_clock.sh 1500 -- <기존 스윕 커맨드...>   # 저클럭
#    → 두 결과의 top-k 교집합/순위 비교 = 플립 판정. 전력로그 자동 동반.

# 4) #0c — 클럭 스위칭 레이턴시 (phase-aware future work 근거, 10분)
python3 exp0c_switch_latency.py
```

## 판정 기준 (#0a)
- 각 shape마다 클럭을 내리며 **T 증가율 vs J 감소율** 비교.
- `기아 shape에서 dT ≪ dJ` (T 거의 평평, J 급락) → **여지 실재, 논문 성립.**
- 포화 shape(대조군)은 dT ≈ dClock이어야 정상 (벽 위 = race-to-idle).
- 둘 다 dT ≈ dClock이면 가설 기각 → race-to-idle 판정 논문으로 선회.

## 산출물
- `out/exp0a_results.csv` — (clock, shape, group, t_us, p_w, j_mj) 전수
- `out/exp0a_summary.txt` — shape별 T/J 곡선 + 판정 플래그
- `out/power_*.csv` — 원본 전력 트레이스 (md 노트 부록용 — 원본 덤프 보존 원칙)
- `out/exp0c_switch.csv` — 스위칭 레이턴시 분포

## 주의
- 측정 전 persistence mode 권장: `sudo nvidia-smi -pm 1`
- 스크립트는 종료/중단 시 반드시 `-rgc`(클럭 해제) — trap 처리돼 있음. 수동 해제: `sudo nvidia-smi -rgc`
- 공유 박스면 다른 사용자 작업 중 클럭 고정 금지 — `nvidia-smi`로 프로세스 확인 먼저.

## (12/17 추가) 주제별 kill-test 매핑
- **주제 2 (config×클럭 joint)**: `exp0a_clock_ladder.py` 그대로 — summary의 "FREE ENERGY" 플래그가 판정.
- **주제 1 (Loop Tax in Joules)**: exp0a 실행 후 `python3 exp0d_looptax_bound.py` — 기아 vs 포화의 J/FLOP 배율로 세금 상한 산출, 스텝 에너지 15% 기준 판정.
- 측정 주의(전장지도 반영): NVML 폴링 오차 최대 65% 사례 보고됨 → exp0a는 HW 에너지 적분 카운터(`nvmlDeviceGetTotalEnergyConsumption`)를 병기 기록. preflight에서 카운터 지원 확인. idle 베이스라인은 측정 시작 전 GPU 유휴 상태에서 power_*.csv 첫 구간으로 확보(워크로드 시작 전 1초).
