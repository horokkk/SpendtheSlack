#!/usr/bin/env python3
"""#0f: 조각 GPU kill-test — SM 예산이 바뀌면 config 챔피언이 바뀌는가.
MPS CUDA_MPS_ACTIVE_THREAD_PERCENTAGE 로 조각 에뮬레이트 (호출측에서 env 설정).
config 공간 = Triton GEMM 격자 (탐색 기반 생성기의 스탠드인 — Bilanx 공간 대역).

사용(예산별 별도 프로세스):
  CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50 python3 exp0f_fractional.py --tag 50
출력: out/exp0f_<tag>.csv  (shape, config, median_us)
"""
import argparse, csv, os, time
import torch, triton
import triton.language as tl

SHAPES = ["613x4096x8192", "98x6144x4096", "4096x4096x4096", "18x1536x4608"]
CONFIGS = [(BM,BN,BK,W,S)
           for BM in (32,64,128) for BN in (64,128,256)
           for BK in (64,) for W in (4,8) for S in (2,4)]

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

def bench(shape, cfg):
    M,K,N = map(int, shape.split("x")); BM,BN,BK,W,S = cfg
    if BM>M*4 and M<32 and BM>32: pass  # 소형 M에 큰 BM도 합법(패딩) — 그대로 측정
    a=torch.randn(M,K,device="cuda",dtype=torch.bfloat16)
    b=torch.randn(K,N,device="cuda",dtype=torch.bfloat16)
    c=torch.empty(M,N,device="cuda",dtype=torch.bfloat16)
    grid=(triton.cdiv(M,BM), triton.cdiv(N,BN))
    def call():
        mm_kernel[grid](a,b,c,M,N,K,a.stride(0),a.stride(1),b.stride(0),b.stride(1),
                        c.stride(0),c.stride(1),BM=BM,BN=BN,BK=BK,num_warps=W,num_stages=S)
    try:
        call(); torch.cuda.synchronize()
    except Exception:
        return None, grid[0]*grid[1]
    # 정합성 1회 (cuBLAS 대비 cos)
    ref = a@b
    cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), c.float().flatten(), dim=0).item()
    if cos < 0.99: return None, grid[0]*grid[1]
    for _ in range(20): call()
    torch.cuda.synchronize()
    s=torch.cuda.Event(True); e=torch.cuda.Event(True)
    reps=max(30, int(0.2/max(1e-6, 1e-3)))  # 최소 30회
    ts=[]
    for _ in range(3):
        s.record()
        for _ in range(reps): call()
        e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e)*1000/reps)
    return sorted(ts)[1], grid[0]*grid[1]   # median-of-3, us

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--tag", required=True)
    a=ap.parse_args()
    out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"out")
    os.makedirs(out,exist_ok=True)
    pct=os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE","100")
    print(f"[budget {pct}%] device={torch.cuda.get_device_name(0)}", flush=True)
    rows=[]
    for shp in SHAPES:
        best=None
        for cfg in CONFIGS:
            us,blocks=bench(shp,cfg)
            if us is None: continue
            rows.append([shp,*cfg,blocks,us])
            if best is None or us<best[1]: best=(cfg,us,blocks)
        if best is None:
            print(f"  {shp}: NO VALID CONFIG (전 config 컴파일/정합 실패 — env 확인)", flush=True)
        else:
            print(f"  {shp}: champ {best[0]} {best[1]:.2f}us (blocks {best[2]})", flush=True)
    with open(os.path.join(out,f"exp0f_{a.tag}.csv"),"w",newline="") as f:
        w=csv.writer(f); w.writerow(["shape","BM","BN","BK","warps","stages","blocks","median_us"]); w.writerows(rows)

if __name__=="__main__": main()
