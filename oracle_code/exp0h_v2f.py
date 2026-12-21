#!/usr/bin/env python3
"""exp0h_v2의 subset판: --subset json의 shape별 shortlist+holdout config만 측정. 프로토콜 v2 동일."""
import argparse, csv, json, os, time
import torch, triton
import triton.language as tl
import pynvml

SHAPES = ["16x4096x4096", "16x6144x4096", "32x4096x14336", "40x1536x4608"]

@triton.jit
def mm_kernel(A,B,C,M,N,K, sam,sak, sbk,sbn, scm,scn,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1)
    rm = pid_m*BM + tl.arange(0,BM); rn = pid_n*BN + tl.arange(0,BN)
    rk = tl.arange(0,BK)
    acc = tl.zeros((BM,BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(A + rm[:,None]*sam + (k+rk)[None,:]*sak, mask=(rm[:,None]<M)&((k+rk)[None,:]<K), other=0.)
        b = tl.load(B + (k+rk)[:,None]*sbk + rn[None,:]*sbn, mask=((k+rk)[:,None]<K)&(rn[None,:]<N), other=0.)
        acc += tl.dot(a, b)
    c = acc.to(tl.bfloat16)
    tl.store(C + rm[:,None]*scm + rn[None,:]*scn, c, mask=(rm[:,None]<M)&(rn[None,:]<N))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--subset", required=True)
    a=ap.parse_args()
    subset=json.load(open(a.subset))
    pynvml.nvmlInit()
    h=pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("GPU_IDX","1")))
    def energy_mj(): return pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
    out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"out"); os.makedirs(out,exist_ok=True)
    rows=[]
    _a=torch.randn(4096,4096,device="cuda",dtype=torch.bfloat16)
    _t0=time.time()
    while time.time()-_t0<30: _a@_a
    torch.cuda.synchronize(); print("warmup done",flush=True)
    for shp in SHAPES:
        M,K,N=map(int,shp.split("x"))
        cfgsets=subset[shp]
        cfglist=[(tuple(c),"short") for c in cfgsets["shortlist"]]+[(tuple(c),"hold") for c in cfgsets["holdout"]]
        A=torch.randn(M,K,device="cuda",dtype=torch.bfloat16)
        B=torch.randn(K,N,device="cuda",dtype=torch.bfloat16)
        C=torch.empty(M,N,device="cuda",dtype=torch.bfloat16)
        ref=A@B
        ok=0
        for cfg,cset in cfglist:
            BM,BN,BK,W,S=cfg
            grid=(triton.cdiv(M,BM),triton.cdiv(N,BN))
            def call():
                mm_kernel[grid](A,B,C,M,N,K,A.stride(0),A.stride(1),B.stride(0),B.stride(1),
                                C.stride(0),C.stride(1),BM=BM,BN=BN,BK=BK,num_warps=W,num_stages=S)
            try:
                call(); torch.cuda.synchronize()
            except Exception:
                continue
            cos=torch.nn.functional.cosine_similarity(ref.float().flatten(),C.float().flatten(),dim=0).item()
            if cos<0.99: continue
            for _ in range(50): call()
            torch.cuda.synchronize()
            s=torch.cuda.Event(True); e=torch.cuda.Event(True)
            s.record()
            for _ in range(30): call()
            e.record(); torch.cuda.synchronize()
            us1=s.elapsed_time(e)*1000/30
            reps=max(500,int(0.5/max(us1*1e-6,1e-7)))
            ts=[]
            for _ in range(3):
                s.record()
                for _ in range(reps): call()
                e.record(); torch.cuda.synchronize()
                ts.append(s.elapsed_time(e)*1000/reps)
            # v3: Kernel Tuner NVMLContinuousObserver 방식 — 카운터 tick 정렬 전력 x event-timed latency
            us_med=sorted(ts)[1]
            bn=max(48,int(6000.0/max(us1,1.0)))  # 배치 GPU시간 ~6ms 고정: 듀티사이클 편향 제거
            ems=[]
            for _ in range(3):
                samples=[]
                t_start=time.time()
                while time.time()-t_start<0.6:
                    for _ in range(bn): call()
                    torch.cuda.synchronize()
                    samples.append((time.time(),energy_mj()))
                ticks=[samples[0]]
                for tt,en in samples[1:]:
                    if en!=ticks[-1][1]: ticks.append((tt,en))
                if len(ticks)>=3:
                    pw=(ticks[-1][1]-ticks[1][1])/(ticks[-1][0]-ticks[1][0])/1000.0
                    ems.append(pw*us_med*1e-3)
            if not ems: continue
            rows.append([shp,*cfg,grid[0]*grid[1],cset,round(sorted(ts)[1],3),round(sorted(ems)[len(ems)//2],4)])
            ok+=1
        print(f"{shp}: {ok}/{len(cfglist)} valid", flush=True)
    with open(os.path.join(out,f"exp0j2_{a.tag}.csv"),"w",newline="") as f:
        w=csv.writer(f); w.writerow(["shape","BM","BN","BK","warps","stages","blocks","set","median_us","mj_per_call"]); w.writerows(rows)

if __name__=="__main__": main()
