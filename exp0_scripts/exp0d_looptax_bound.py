#!/usr/bin/env python3
"""#0d: Loop Tax kill-test 판정기 — exp0a 결과에서 '루프 세금'의 에너지 상한을 추정.

로직: 기아(starved) shape과 포화(saturated) shape의 J/FLOP을 같은 클럭에서 비교.
기아 커널이 FLOP당 에너지를 k배 더 내면, 그 초과분 × (스텝 중 기아 구간의
에너지 비중)이 '빈-부스트 세금'의 1차 상한. 스텝 해부 상수는 nsys 분석
(1216_power_room_nsys_analysis.md) 기본값, CLI로 교체 가능.

사용: python3 exp0d_looptax_bound.py [--csv out/exp0a_results.csv] [--clock <MHz>]
      (exp0a를 먼저 실행해야 함. --clock 생략 시 최고 클럭 사용)
판정: 세금 상한 ≥ 스텝 에너지의 15% → 주제 1 생존.
"""
import argparse, csv, os, sys

HERE=os.path.dirname(os.path.abspath(__file__))

# 스텝 해부 기본값 (nsys 로컬 분석 12/16, DROID 224 Path D)
STEP_BUSY_MS   = 43.0   # production 스텝 GPU busy
STARVED_MS     = 14.9   # wave<1 구간 (busy의 34.7%)
SUB2WAVE_MS    = 22.4   # <2 wave 합계 (52%)

def flops(shape):
    M,K,N = map(int, shape.split("x")); return 2.0*M*K*N

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(HERE,"out","exp0a_results.csv"))
    ap.add_argument("--clock", type=int, default=0, help="판정에 쓸 클럭(MHz), 0=최고")
    ap.add_argument("--starved-ms", type=float, default=STARVED_MS)
    ap.add_argument("--step-ms", type=float, default=STEP_BUSY_MS)
    a=ap.parse_args()

    rows=list(csv.DictReader(open(a.csv)))
    if not rows: sys.exit("exp0a_results.csv 비어있음 — exp0a 먼저")
    clocks=sorted({int(r["sm_mhz"]) for r in rows}, reverse=True)
    clk = a.clock or clocks[0]
    sel=[r for r in rows if int(r["sm_mhz"])==clk and r["group"] in ("starved","saturated")]

    # shape별 J/FLOP (pJ/FLOP) = (mJ/iter) / FLOPs * 1e9
    per={}
    for r in sel:
        f=flops(r["shape"]); jmj=float(r["j_mj_poll"])
        per[(r["group"],r["shape"])]=(jmj/f*1e9, float(r["p_w"]), float(r["t_us"]))

    st=[v for (g,_),v in per.items() if g=="starved"]
    sa=[v for (g,_),v in per.items() if g=="saturated"]
    if not st or not sa: sys.exit("starved/saturated 그룹 누락")
    jf_st=sorted(x[0] for x in st); jf_sa=sorted(x[0] for x in sa)
    med_st=jf_st[len(jf_st)//2]; med_sa=jf_sa[len(jf_sa)//2]
    p_st=sum(x[1] for x in st)/len(st); p_sa=sum(x[1] for x in sa)/len(sa)

    k = med_st/med_sa                         # FLOP당 에너지 배율
    # 스텝 에너지 분해: 기아 구간 에너지 ≈ P_starved × starved_ms (측정 전력 기준)
    e_starved = p_st * a.starved_ms / 1e3     # J
    e_step    = p_st * a.starved_ms/1e3 + p_sa * (a.step_ms-a.starved_ms)/1e3  # 1차 근사
    # 세금 상한: 기아 구간이 포화 수준 J/FLOP으로 돌았다면 아꼈을 몫
    tax = e_starved * (1.0 - 1.0/k) if k>1 else 0.0
    share = tax/e_step*100

    print(f"[clock {clk}MHz]  J/FLOP 중앙값: starved {med_st:.2f} pJ vs saturated {med_sa:.2f} pJ  →  k = {k:.2f}×")
    print(f"평균 전력: starved {p_st:.0f}W / saturated {p_sa:.0f}W  (기아가 낮으면 '벽 아래' 정합)")
    print(f"스텝 에너지(1차 근사) {e_step:.2f} J  중 기아 구간 {e_starved:.2f} J")
    print(f"**Loop Tax 상한(빈-부스트 성분) ≈ {tax:.2f} J/step = 스텝 에너지의 {share:.1f}%**")
    print(f"판정: {'>>> 주제1 생존 (≥15%)' if share>=15 else '<<< 15% 미달 — 재왕복/경계 성분 실측 추가 후 재판정 또는 폐기'}")
    print("\n주의: 이 상한은 '기아 구간을 포화 효율로 바꿀 수 있다면'의 이상치 —")
    print("E2(oracle 융합 마이크로벤치)가 실제 회수 가능분을 측정한다. 재왕복·경계 세금은 미포함(+α).")

if __name__=="__main__": main()
