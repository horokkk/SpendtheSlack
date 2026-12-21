#!/usr/bin/env python3
"""#0sc: cold-L2 재측정 — warm 체제에서 뽑은 config 랭킹이 cold에서도 유효한가.

배경: 기존 전 캠페인이 L2-warm(같은 텐서 반복 호출, 16/20 shape은 working set<96MB)이라
DRAM 에너지가 측정에 거의 없음. compulsory 트래픽은 config 불변이라 원리적으로도 β에 안 잡힘.
production(가중치≫L2, 매 스텝 레이어별 스트리밍)과 체제가 다름.

3-arm:
  W (warm)   : 단일 버퍼 반복 — 기존 캠페인과 동일 (대조군)
  R (rotate) : B를 R벌 순환 — 매 호출 B가 cold, 오버헤드 0
  F (flush)  : 호출 간 explicit L2 flush + 대조감산 — 프로젝트 표준 basis(오라클),
               flush 자체 에너지를 (flush only) 런으로 빼서 커널분 추출
R과 F가 랭킹에서 일치하면 R을 본 캠페인 계측기로 쓰고 F를 검증으로 인용.

에너지 프로토콜 v3.1 동일(tick정렬 카운터 × event-timed latency, 0.6s창 ×3 중앙).
사용: EXP0_SHAPES=a,b GPU_IDX=0 CUDA_VISIBLE_DEVICES=0 python3 exp0sc_cold.py --tag c2842 [--fsub N]
출력: out/exp0sc_<tag>.csv  (shape,arm,BM,BN,BK,warps,stages,blocks,median_us,mj_per_call,rot,bufMB)
"""
import argparse, csv, os, time, math
import torch, triton
import triton.language as tl
import pynvml

SHAPES = os.environ["EXP0_SHAPES"].split(",")
CONFIGS = [(BM,BN,BK,W,S)
           for BM in (16,32,64,128) for BN in (64,128,256)
           for BK in (32,64) for W in (4,8) for S in (2,3,4)]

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
    ap=argparse.ArgumentParser(); ap.add_argument("--tag", required=True)
    ap.add_argument("--fsub", type=int, default=24, help="F-arm 검증 대상 config 수 (E 상위 n + 무작위 n/2)")
    a=ap.parse_args()
    pynvml.nvmlInit()
    h=pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("GPU_IDX","0")))
    def energy_mj(): return pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
    props=torch.cuda.get_device_properties(0)
    L2=getattr(props,"L2_cache_size",96*1024*1024)
    print(f"device={props.name} L2={L2/1e6:.1f}MB SMs={props.multi_processor_count}",flush=True)
    out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"out"); os.makedirs(out,exist_ok=True)
    rows=[]

    _w=torch.randn(4096,4096,device="cuda",dtype=torch.bfloat16)
    t0=time.time()
    while time.time()-t0<30: _w@_w
    torch.cuda.synchronize(); print("warmup done",flush=True)
    del _w; torch.cuda.empty_cache()

    # flush 버퍼: L2 전체를 덮어써 확실히 축출
    flush=torch.empty(int(L2), dtype=torch.uint8, device="cuda")

    def energy_per_call(call, us1, pre=None):
        """v3.1: tick정렬 전력 × event-timed latency. pre가 있으면 (pre+call) - (pre) 감산."""
        s=torch.cuda.Event(True); e=torch.cuda.Event(True)
        bn=max(48,int(6000.0/max(us1,1.0)))
        def window(fn):
            ems=[]
            for _ in range(3):
                samples=[]; tS=time.time()
                while time.time()-tS<0.6:
                    for _ in range(bn): fn()
                    torch.cuda.synchronize()
                    samples.append((time.time(),energy_mj()))
                ticks=[samples[0]]
                for tt,en in samples[1:]:
                    if en!=ticks[-1][1]: ticks.append((tt,en))
                if len(ticks)>=3:
                    ems.append(((ticks[-1][1]-ticks[1][1]), (ticks[-1][0]-ticks[1][0])))
            return ems
        def wall(fn):
            for _ in range(20): fn()
            torch.cuda.synchronize()
            ts=[]
            for _ in range(3):
                s.record()
                for _ in range(max(20,bn)): fn()
                e.record(); torch.cuda.synchronize()
                ts.append(s.elapsed_time(e)*1000/max(20,bn))
            return sorted(ts)[1]
        if pre is None:
            ems=window(call)
            if not ems: return None,None
            pw=[dj/dt/1000.0 for dj,dt in ems]           # W
            us=wall(call)
            return us, sorted(pw)[len(pw)//2]*us*1e-3
        # 감산 방식: (pre+call) - (pre)
        both=lambda: (pre(), call())
        e_b=window(both); e_p=window(pre)
        if not e_b or not e_p: return None,None
        t_b=wall(both); t_p=wall(pre)
        us=max(t_b-t_p, 1e-3)
        pw_b=sorted([dj/dt/1000.0 for dj,dt in e_b])[len(e_b)//2]
        pw_p=sorted([dj/dt/1000.0 for dj,dt in e_p])[len(e_p)//2]
        mj=(pw_b*t_b - pw_p*t_p)*1e-3
        return us, mj

    for shp in SHAPES:
        M,K,N=map(int,shp.split("x"))
        Bbytes=2*K*N
        ROT=max(2, math.ceil(1.6*L2/Bbytes))
        A_=torch.randn(M,K,device="cuda",dtype=torch.bfloat16)
        Bs=[torch.randn(K,N,device="cuda",dtype=torch.bfloat16) for _ in range(ROT)]
        C_=torch.empty(M,N,device="cuda",dtype=torch.bfloat16)
        bufMB=ROT*Bbytes/1e6
        print(f"{shp}: B={Bbytes/1e6:.1f}MB rot={ROT} buf={bufMB:.0f}MB",flush=True)
        ref=A_@Bs[0]
        ok=0; shape_rows=[]
        for cfg in CONFIGS:
            BM,BN,BK,W,S=cfg
            grid=(triton.cdiv(M,BM),triton.cdiv(N,BN))
            idx={"i":0}
            def mk(b):
                def f():
                    mm_kernel[grid](A_,b,C_,M,N,K,A_.stride(0),A_.stride(1),b.stride(0),b.stride(1),
                                    C_.stride(0),C_.stride(1),BM=BM,BN=BN,BK=BK,num_warps=W,num_stages=S)
                return f
            warm_call=mk(Bs[0])
            def rot_call():
                b=Bs[idx["i"]]; idx["i"]=(idx["i"]+1)%ROT
                mm_kernel[grid](A_,b,C_,M,N,K,A_.stride(0),A_.stride(1),b.stride(0),b.stride(1),
                                C_.stride(0),C_.stride(1),BM=BM,BN=BN,BK=BK,num_warps=W,num_stages=S)
            try:
                warm_call(); torch.cuda.synchronize()
            except Exception:
                continue
            cos=torch.nn.functional.cosine_similarity(ref.float().flatten(),C_.float().flatten(),dim=0).item()
            if cos<0.99: continue
            for _ in range(50): warm_call()
            torch.cuda.synchronize()
            s=torch.cuda.Event(True); e=torch.cuda.Event(True)
            s.record()
            for _ in range(30): warm_call()
            e.record(); torch.cuda.synchronize()
            us1=s.elapsed_time(e)*1000/30
            for arm,fn in (("W",warm_call),("R",rot_call)):
                us,mj=energy_per_call(fn, us1)
                if us is None: continue
                shape_rows.append([shp,arm,*cfg,grid[0]*grid[1],round(us,3),round(mj,4),ROT,round(bufMB,1)])
            ok+=1
        # F-arm: R에서 E 상위 n + 무작위 n/2 만 (flush 비용 때문에 전수 불가)
        import random
        R_rows=[r for r in shape_rows if r[1]=="R"]
        R_rows.sort(key=lambda r:r[9])
        pick=[tuple(r[2:7]) for r in R_rows[:a.fsub]]
        rest=[tuple(r[2:7]) for r in R_rows[a.fsub:]]
        random.Random(42).shuffle(rest); pick+=rest[:max(1,a.fsub//2)]
        for cfg in pick:
            BM,BN,BK,W,S=cfg
            grid=(triton.cdiv(M,BM),triton.cdiv(N,BN))
            def fcall():
                mm_kernel[grid](A_,Bs[0],C_,M,N,K,A_.stride(0),A_.stride(1),Bs[0].stride(0),Bs[0].stride(1),
                                C_.stride(0),C_.stride(1),BM=BM,BN=BN,BK=BK,num_warps=W,num_stages=S)
            fflush=lambda: flush.zero_()
            s.record()
            for _ in range(30): fcall()
            e.record(); torch.cuda.synchronize()
            us1=s.elapsed_time(e)*1000/30
            us,mj=energy_per_call(fcall, us1, pre=fflush)
            if us is None: continue
            shape_rows.append([shp,"F",*cfg,grid[0]*grid[1],round(us,3),round(mj,4),ROT,round(bufMB,1)])
        rows+=shape_rows
        print(f"{shp}: {ok}/{len(CONFIGS)} valid, F-arm {len(pick)}",flush=True)
        del Bs, A_, C_; torch.cuda.empty_cache()

    with open(os.path.join(out,f"exp0sc_{a.tag}.csv"),"w",newline="") as f:
        w=csv.writer(f); w.writerow(["shape","arm","BM","BN","BK","warps","stages","blocks","median_us","mj_per_call","rot","bufMB"]); w.writerows(rows)
    print("WROTE", f"out/exp0sc_{a.tag}.csv", len(rows),flush=True)

if __name__=="__main__":
    main()
