#!/usr/bin/env python3
"""#0g: 동거(co-location) kill-test — wave<1 체인의 빈 SM을 동거로 채우면 J/step이 떨어지는가.
coordinator: MPS 가정(호출측이 데몬 준비), N개 client 프로세스 동시 실행,
GPU 에너지 카운터(프로세스 무관, GPU 단위)로 ΔE 측정 → J/step = ΔE / Σsteps.

사용:
  client:  CUDA_VISIBLE_DEVICES=0 python3 exp0g_colocation.py client --secs 60 --out /tmp/c0.json
  coord :  GPU_IDX=1 python3 exp0g_colocation.py coord --procs 2 --secs 60
출력: out/exp0g_coloc.csv (procs, steps_total, dE_j, j_per_step, p50_ms, p95_ms)
"""
import argparse, csv, json, os, statistics, subprocess, sys, time

CHAIN = ["18x1536x4608","18x1536x1536","18x1536x8192","18x4096x1536",
         "16x1536x4608","16x1536x8192","16x1536x1536","16x3072x1536",
         "16x4096x1536","16x5632x1536","16x6144x4096",
         "80x4096x4608","80x4096x21844","98x5632x1536","98x6144x4096"]
ITERS_PER_STEP = 4  # denoise 4회

def client(secs, out):
    import torch
    layers = []
    for s in CHAIN:
        M,K,N = map(int, s.split("x"))
        a = torch.randn(M,K,device="cuda",dtype=torch.bfloat16)
        w = torch.randn(K,N,device="cuda",dtype=torch.bfloat16)
        c = torch.empty(M,N,device="cuda",dtype=torch.bfloat16)
        layers.append((a,w,c))
    def step():
        for _ in range(ITERS_PER_STEP):
            for a,w,c in layers:
                torch.mm(a,w,out=c)
    for _ in range(20): step()
    torch.cuda.synchronize()
    lat, n = [], 0
    t_end = time.time() + secs
    while time.time() < t_end:
        t0 = time.perf_counter()
        step(); torch.cuda.synchronize()
        lat.append((time.perf_counter()-t0)*1e3); n += 1
    lat.sort()
    json.dump({"steps": n, "p50_ms": lat[len(lat)//2], "p95_ms": lat[int(len(lat)*0.95)-1]}, open(out,"w"))

def coord(procs, secs):
    import pynvml
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("GPU_IDX","1")))
    here = os.path.abspath(__file__)
    outdir = os.path.join(os.path.dirname(here),"out"); os.makedirs(outdir, exist_ok=True)
    rows = []
    for N in procs:
        outs = [f"/tmp/exp0g_c{i}.json" for i in range(N)]
        for o in outs:
            if os.path.exists(o): os.remove(o)
        e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)  # mJ
        t0 = time.time()
        ps = [subprocess.Popen([sys.executable, here, "client", "--secs", str(secs), "--out", outs[i]],
                               env={**os.environ, "CUDA_VISIBLE_DEVICES":"0"}) for i in range(N)]
        for p in ps: p.wait()
        e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
        wall = time.time()-t0
        res = [json.load(open(o)) for o in outs]
        steps = sum(r["steps"] for r in res)
        dE = (e1-e0)/1e3  # J
        jps = dE/steps
        p50 = statistics.median(r["p50_ms"] for r in res)
        p95 = max(r["p95_ms"] for r in res)
        print(f"N={N}: steps={steps} dE={dE:.0f}J  J/step={jps:.3f}  p50={p50:.2f}ms p95={p95:.2f}ms wall={wall:.0f}s", flush=True)
        rows.append([N, steps, round(dE,1), round(jps,4), round(p50,3), round(p95,3)])
        time.sleep(5)
    with open(os.path.join(outdir,"exp0g_coloc.csv"),"w",newline="") as f:
        w = csv.writer(f); w.writerow(["procs","steps_total","dE_j","j_per_step","p50_ms","p95_ms"]); w.writerows(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["client","coord"])
    ap.add_argument("--secs", type=int, default=60)
    ap.add_argument("--out", default="/tmp/exp0g_c.json")
    ap.add_argument("--procs", default="1,2,4")
    a = ap.parse_args()
    if a.mode == "client": client(a.secs, a.out)
    else: coord([int(x) for x in a.procs.split(",")], a.secs)
