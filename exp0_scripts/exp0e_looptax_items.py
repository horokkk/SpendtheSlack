#!/usr/bin/env python3
"""#0e: 루프 세금 항목 2·3 측정 — 재왕복(weight re-fetch) / 경계(boundary).
척추: "denoise 루프는 벽 아래에서 돌고, 반복 실행의 비용은 전력으로 샌다."

E-재왕복: MSAT식 체인(15 shape 가중치, 총량 > L2)을
  (A) iteration-major: [L1..L15]×4  — 매 iteration 가중치 재스트리밍 (실제 루프)
  (B) layer-major:     [L1×4 .. L15×4] — 각 가중치 L2-hot 재사용 (의존성 무시 oracle)
  같은 총 연산·같은 커널, 순서만 다름 → ΔJ = 재왕복 세금.

E-경계: 같은 총 FLOP을
  (a) eager 소형 GEMM N연타 (launch 포함)
  (b) CUDA graph replay   (launch 상각 — production 조건)
  (c) M-concat 한 방 GEMM (경계·미달 소멸 oracle)
  (a)-(b)=launch 세금, (b)-(c)=graph가 못 걷는 경계+미달 세금.

사용: CUDA_VISIBLE_DEVICES=0 LGC_PASS=... python3 exp0e_looptax_items.py --clock 2800
출력: out/exp0e_results.csv + 콘솔 청구서
"""
import argparse, csv, os, time
from exp0a_clock_ladder import PowerMon, lock, unlock, temp_gate, OUT, nvme_temp

CHAIN = ["18x1536x4608","18x1536x1536","18x1536x8192","18x4096x1536",
         "16x1536x4608","16x1536x8192","16x1536x1536","16x3072x1536",
         "16x4096x1536","16x5632x1536","16x6144x4096",
         "80x4096x4608","80x4096x21844","98x5632x1536","98x6144x4096"]
BOUNDARY_SHAPES = ["18x1536x4608","16x4096x1536","98x6144x4096"]
ITERS_PER_STEP = 4   # denoise 4회

def mk(shape, torch):
    M,K,N = map(int, shape.split("x"))
    a=torch.randn(M,K,device="cuda",dtype=torch.bfloat16)
    b=torch.randn(K,N,device="cuda",dtype=torch.bfloat16)
    c=torch.empty(M,N,device="cuda",dtype=torch.bfloat16)
    return a,b,c,(K*N*2)

def measure(fn, mon, min_sec, torch):
    fn(); torch.cuda.synchronize()               # warm
    t0=time.time(); n=0; e0=mon.energy_mj()
    s=torch.cuda.Event(True); e=torch.cuda.Event(True); s.record()
    while time.time()-t0 < min_sec:
        fn(); n+=1
    e.record(); torch.cuda.synchronize(); t1=time.time(); e1=mon.energy_mj()
    ms=s.elapsed_time(e)/n
    p=mon.mean_power(t0,t1)
    ehw=(e1-e0)/n if (e0 is not None and e1 is not None) else float("nan")
    return ms, p, ms*p, ehw   # ms/call, W, mJ/call(poll), mJ/call(hw)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--clock", type=int, default=2800)
    ap.add_argument("--min-sec", type=float, default=4.0)
    a=ap.parse_args()
    import torch
    rows=[]
    tg=temp_gate(); print(f"[gate] NVMe {tg:.1f}C | clock {a.clock} lock", flush=True)
    lock(a.clock); time.sleep(1)
    mon=PowerMon(os.path.join(OUT,f"power_e_{a.clock}.csv")); mon.start()
    try:
        # ---------- E-재왕복 ----------
        layers=[mk(s,torch) for s in CHAIN]
        tot_w=sum(w for _,_,_,w in layers)/1e6
        print(f"[재왕복] 체인 가중치 총량 {tot_w:.0f}MB (L2 초과 여부가 전제)", flush=True)
        def step_iter_major():
            for _ in range(ITERS_PER_STEP):
                for aa,bb,cc,_ in layers: torch.mm(aa,bb,out=cc)
        def step_layer_major():
            for aa,bb,cc,_ in layers:
                for _ in range(ITERS_PER_STEP): torch.mm(aa,bb,out=cc)
        for tag,fn in [("iter_major(실제)",step_iter_major),("layer_major(oracle)",step_layer_major)]:
            ms,p,jp,jh=measure(fn,mon,a.min_sec,torch)
            rows.append(["refetch",tag,ms,p,jp,jh])
            print(f"  {tag:>18}: {ms:7.3f}ms/step  {p:6.1f}W  {jp:7.2f}mJ(poll) {jh:9.2f}mJ(hw)", flush=True)
        del layers; torch.cuda.empty_cache()
        # ---------- E-경계 ----------
        for shp in BOUNDARY_SHAPES:
            M,K,N=map(int,shp.split("x")); REP=64  # 호출 64회 = 경계 64개
            aa,bb,cc,_=mk(shp,torch)
            big_a=torch.randn(M*REP,K,device="cuda",dtype=torch.bfloat16)
            big_c=torch.empty(M*REP,N,device="cuda",dtype=torch.bfloat16)
            def eager():
                for _ in range(REP): torch.mm(aa,bb,out=cc)
            g=torch.cuda.CUDAGraph()
            eager(); torch.cuda.synchronize()
            with torch.cuda.graph(g):
                for _ in range(REP): torch.mm(aa,bb,out=cc)
            def graphed(): g.replay()
            def fat(): torch.mm(big_a,bb,out=big_c)
            print(f"[경계] {shp} ×{REP}", flush=True)
            for tag,fn in [("eager",eager),("graph",graphed),("fat_oracle",fat)]:
                ms,p,jp,jh=measure(fn,mon,a.min_sec,torch)
                rows.append([f"boundary:{shp}",tag,ms,p,jp,jh])
                print(f"  {tag:>10}: {ms:7.3f}ms/call  {p:6.1f}W  {jp:7.2f}mJ(poll) {jh:9.2f}mJ(hw)", flush=True)
            del aa,bb,cc,big_a,big_c; torch.cuda.empty_cache()
    finally:
        mon.halt(); unlock()
    with open(os.path.join(OUT,"exp0e_results.csv"),"w",newline="") as f:
        w=csv.writer(f); w.writerow(["item","variant","ms","p_w","j_mj_poll","j_mj_hw"]); w.writerows(rows)
    # 청구서
    print("\n=== 청구서 (고정 "+str(a.clock)+"MHz) ===")
    d={(r[0],r[1]):r for r in rows}
    im=d[("refetch","iter_major(실제)")]; lm=d[("refetch","layer_major(oracle)")]
    print(f"재왕복 세금: ΔJ = {im[4]-lm[4]:+.2f} mJ/step ({(im[4]/lm[4]-1)*100:+.1f}%)  [ΔT {(im[2]/lm[2]-1)*100:+.1f}%]")
    for shp in BOUNDARY_SHAPES:
        e=d[(f"boundary:{shp}","eager")]; gr=d[(f"boundary:{shp}","graph")]; ft=d[(f"boundary:{shp}","fat_oracle")]
        print(f"경계 {shp}: launch세금 J {(e[4]/gr[4]-1)*100:+.1f}% | graph잔여(경계+미달) J {(gr[4]/ft[4]-1)*100:+.1f}%, T {(gr[2]/ft[2]-1)*100:+.1f}%")

if __name__=="__main__": main()
