#!/usr/bin/env python3
"""#0sd Stage B: 메모리-측 자원 축 요인설계 — 레이아웃·패딩·타일순서(DRAM row locality)가 에너지에 얼마나.

user 지적(12/21): "타일 기하만"은 우리가 안 건드린 축 때문에 과한 주장.
DRAM row-buffer 히트/미스는 물리적으로 에너지 2~3× 차이 → 소프트웨어 레버가 있으면 새 '문'.

축 3종 (전부 출력 불변):
  layout : B를 (K,N) row-major vs (N,K) 전치뷰로 적재 → 로드 coalescing 경로가 바뀜
  pad    : ldb = N vs N+64 → DRAM 뱅크/채널 정렬 변화
  scatter: 타일 순서 pid_n' = (pid_n*S) % n_tiles → 동시 실행 타일이 touch하는 DRAM row 분산도.
           S=1(연속=현행) / 중간 / 큰 값. 연속이면 같은 row 재사용, 분산이면 row-buffer thrash.
           ⚠️M이 작은 VLA shape은 grid가 사실상 1-D(N축)라 GROUP_M 스윙글은 퇴화 → scatter가 올바른 등가물.

config는 A단계에서 뽑은 3개만(cold-best / warm-best / argmin-t) 교차 → 2×2×3=12 arm.
캐시 체제는 cold(rotate) 기준, 일부 warm 대조.
사용: EXP0_SHAPES=.. EXP0_CFGS='BM,BN,BK,W,S;..' python3 exp0sd_mem.py --tag ..
출력: out/exp0sd_<tag>.csv
"""
import argparse, csv, os, time, math
import torch, triton
import triton.language as tl
import pynvml

@triton.jit
def mm_scatter(A,B,C,M,N,K, sam,sak, sbk,sbn, scm,scn,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               NTILE: tl.constexpr, SCATTER: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n_raw = tl.program_id(1)
    pid_n = (pid_n_raw * SCATTER) % NTILE     # 타일→DRAM row 매핑 재배열
    rm = pid_m*BM + tl.arange(0,BM); rn = pid_n*BN + tl.arange(0,BN)
    rk = tl.arange(0,BK)
    acc = tl.zeros((BM,BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(A + rm[:,None]*sam + (k+rk)[None,:]*sak, mask=(rm[:,None]<M)&((k+rk)[None,:]<K), other=0.)
        b = tl.load(B + (k+rk)[:,None]*sbk + rn[None,:]*sbn, mask=((k+rk)[:,None]<K)&(rn[None,:]<N), other=0.)
        acc += tl.dot(a, b)
    c = acc.to(tl.bfloat16)
    tl.store(C + rm[:,None]*scm + rn[None,:]*scn, c, mask=(rm[:,None]<M)&(rn[None,:]<N))

def coprime_near(target, n):
    """n과 서로소인 target 근처 값 (전단사 보장)."""
    if n <= 2: return 1
    for d in range(0, n):
        for cand in (target+d, target-d):
            if 1 <= cand < n and math.gcd(cand, n) == 1: return cand
    return 1

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--tag",required=True)
    a=ap.parse_args()
    pynvml.nvmlInit(); h=pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("GPU_IDX","0")))
    E=lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
    props=torch.cuda.get_device_properties(0); L2=getattr(props,"L2_cache_size",96*1024*1024)
    print(f"L2={L2/1e6:.0f}MB",flush=True)
    out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"out"); os.makedirs(out,exist_ok=True)
    SHAPES=os.environ["EXP0_SHAPES"].split(",")
    CFGS=[tuple(int(x) for x in c.split(",")) for c in os.environ["EXP0_CFGS"].split(";") if c.strip()]
    rows=[]
    _w=torch.randn(4096,4096,device="cuda",dtype=torch.bfloat16); t0=time.time()
    while time.time()-t0<30: _w@_w
    torch.cuda.synchronize(); del _w; torch.cuda.empty_cache(); print("warmup done",flush=True)

    def measure(call, us1):
        s=torch.cuda.Event(True); e=torch.cuda.Event(True)
        bn=max(48,int(6000.0/max(us1,1.0)))
        for _ in range(20): call()
        torch.cuda.synchronize()
        ts=[]
        for _ in range(3):
            s.record()
            for _ in range(bn): call()
            e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e)*1000/bn)
        us=sorted(ts)[1]
        pws=[]
        for _ in range(3):
            sm=[]; tS=time.time()
            while time.time()-tS<0.6:
                for _ in range(bn): call()
                torch.cuda.synchronize(); sm.append((time.time(),E()))
            tk=[sm[0]]
            for tt,en in sm[1:]:
                if en!=tk[-1][1]: tk.append((tt,en))
            if len(tk)>=3: pws.append((tk[-1][1]-tk[1][1])/(tk[-1][0]-tk[1][0])/1000.0)
        if not pws: return None,None
        return us, sorted(pws)[len(pws)//2]*us*1e-3

    for shp in SHAPES:
        M,K,N=map(int,shp.split("x"))
        Bb=2*K*N; ROT=max(2, math.ceil(1.6*L2/Bb))
        A_=torch.randn(M,K,device="cuda",dtype=torch.bfloat16)
        C_=torch.empty(M,N,device="cuda",dtype=torch.bfloat16)
        print(f"{shp}: rot={ROT} buf={ROT*Bb/1e6:.0f}MB",flush=True)
        for layout in ("row","trans"):
            for pad in (0,64):
                # B 적재: row=(K,N) 연속 / trans=(N,K) 연속의 전치뷰 (커널은 stride만 봄)
                Bs=[]
                for _ in range(ROT):
                    if layout=="row":
                        buf=torch.randn(K, N+pad, device="cuda", dtype=torch.bfloat16)[:, :N]
                    else:
                        buf=torch.randn(N, K+pad, device="cuda", dtype=torch.bfloat16)[:, :K].t()
                    Bs.append(buf)
                ref=A_@Bs[0].contiguous()
                for cfg in CFGS:
                    BM,BN,BK,W,S=cfg
                    ntile=triton.cdiv(N,BN); grid=(triton.cdiv(M,BM), ntile)
                    for stag,starget in (("s1",1),("s_mid",max(1,ntile//3)),("s_big",max(1,ntile-1))):
                        SC=coprime_near(starget, ntile)
                        idx={"i":0}
                        def call():
                            b=Bs[idx["i"]]; idx["i"]=(idx["i"]+1)%ROT
                            mm_scatter[grid](A_,b,C_,M,N,K,A_.stride(0),A_.stride(1),b.stride(0),b.stride(1),
                                             C_.stride(0),C_.stride(1),BM=BM,BN=BN,BK=BK,
                                             NTILE=ntile,SCATTER=SC,num_warps=W,num_stages=S)
                        try:
                            call(); torch.cuda.synchronize()
                        except Exception as ex:
                            print(f"  skip {cfg} {layout} pad{pad} {stag}: {type(ex).__name__}",flush=True); continue
                        cos=torch.nn.functional.cosine_similarity(ref.float().flatten(),C_.float().flatten(),dim=0).item()
                        if cos<0.99:
                            print(f"  COS FAIL {cfg} {layout} pad{pad} {stag} cos={cos:.4f}",flush=True); continue
                        s=torch.cuda.Event(True); e=torch.cuda.Event(True)
                        s.record()
                        for _ in range(30): call()
                        e.record(); torch.cuda.synchronize(); us1=s.elapsed_time(e)*1000/30
                        us,mj=measure(call, us1)
                        if us is None: continue
                        rows.append([shp,layout,pad,stag,SC,ntile,*cfg,round(us,3),round(mj,4),ROT])
                del Bs; torch.cuda.empty_cache()
        del A_,C_; torch.cuda.empty_cache()
        print(f"{shp} done, rows={len(rows)}",flush=True)
    with open(os.path.join(out,f"exp0sd_{a.tag}.csv"),"w",newline="") as f:
        w=csv.writer(f); w.writerow(["shape","layout","pad","scatter_tag","scatter","ntile","BM","BN","BK","warps","stages","median_us","mj_per_call","rot"]); w.writerows(rows)
    print("WROTE",f"out/exp0sd_{a.tag}.csv",len(rows),flush=True)

if __name__=="__main__": main()
