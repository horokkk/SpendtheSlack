#!/usr/bin/env python3
"""#0v (5-arm) — 계측 바닥 진단 + 표준 베이스라인 재정초.

배경1: survey 16 shape 중 10개의 min_t가 FLOP 5.3배 차이에도 12.2~13.3us 고정.
배경2: RLDX 하네스 37,056개 측정에서 q=2.065us 양자 재현(p<0.005). 올리브2에도 있는지 확인 필요.
배경3: 문헌 표준은 cuBLAS / torch.compile / 손작성 Triton 3종이고 Triton은 cuBLAS의 60~100%를
       받는다. 우리 144-config 공간은 split-K가 없어 그 수준에 못 미칠 가능성이 큼.

5 arms (+graph 진단):
  null   : 출력 1원소만 쓰는 빈 커널          -> 하네스+런치 바닥
  torch  : torch.matmul (cuBLAS/cuBLASLt)     -> 벤더 레퍼런스 (문헌 기준점)
  tcomp  : torch.compile(max-autotune)        -> 컴파일러 베이스라인 (문헌 표준)
  our144 : 우리 5차원 144공간 argmin-t (CSV)  -> 현재 캠페인이 쓰는 커널
  trisk  : Triton + split-K, 360-config       -> 문헌급 손작성 Triton
  graph  : our144 / trisk를 CUDA graph replay -> 런치 오버헤드 + 양자 진단

판정:
  null  > 8us            -> 계측 결함 (치명, 전 캠페인 재측정)
  our144/torch > 1.3     -> 우리 공간 결핍 (베이스라인이 약함)
  trisk/our144 < 0.85    -> split-K가 탈출구. 144공간 위의 '문'은 과소/왜곡.
  trisk/torch in 0.6~1.0 -> 문헌 Triton 수준 도달 (베이스라인 적법)
"""
import os, sys, math, json, itertools, time
import torch, triton, triton.language as tl

torch._dynamo.config.cache_size_limit = 256          # memory: libra-torchcompile-recompile-limit-bug
torch._dynamo.config.accumulated_cache_size_limit = 1024

GPU = int(os.environ.get("GPU_IDX", "0"))
torch.cuda.set_device(GPU)
dev = f"cuda:{GPU}"
SHAPES = os.environ.get("EXP0V_SHAPES",
    "16x1536x1536,16x1536x4608,16x1536x8192,18x4096x1536,16x5632x1536,98x6144x4096,613x4096x8192").split(",")
CFGS   = json.loads(os.environ.get("EXP0V_CFGS", "{}"))
SKIP_TCOMP = os.environ.get("EXP0V_SKIP_TCOMP", "0") == "1"
OUTJSON = os.environ.get("EXP0V_OUT", os.path.expanduser("~/exp0_power/out/exp0v5.json"))

# ---------------------------------------------------------------- kernels
@triton.jit
def _null(C):
    if tl.program_id(0) == 0:
        tl.store(C + 0, tl.zeros((), dtype=tl.float32))

@triton.jit
def _mm(A, B, C, M, N, K, sam, sak, sbk, sbn, scm, scn,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1)
    offm = pid_m*BM + tl.arange(0, BM); offn = pid_n*BN + tl.arange(0, BN)
    offk = tl.arange(0, BK)
    a_ptr = A + offm[:, None]*sam + offk[None, :]*sak
    b_ptr = B + offk[:, None]*sbk + offn[None, :]*sbn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptr, mask=(offm[:, None] < M) & (offk[None, :] + k*BK < K), other=0.0)
        b = tl.load(b_ptr, mask=(offk[:, None] + k*BK < K) & (offn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptr += BK*sak; b_ptr += BK*sbk
    c_ptr = C + offm[:, None]*scm + offn[None, :]*scn
    tl.store(c_ptr, acc.to(tl.bfloat16), mask=(offm[:, None] < M) & (offn[None, :] < N))

@triton.jit
def _mm_sk(A, B, C, M, N, K, sam, sak, sbk, sbn, scm, scn,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SK: tl.constexpr):
    """split-K. C는 fp32. SK>1이면 atomic_add (호출 전 zero 필요)."""
    pid_m = tl.program_id(0); pid_n = tl.program_id(1); pid_k = tl.program_id(2)
    offm = pid_m*BM + tl.arange(0, BM); offn = pid_n*BN + tl.arange(0, BN)
    offk = tl.arange(0, BK)
    CH = tl.cdiv(tl.cdiv(K, BK), SK) * BK          # K-chunk per split, BK 배수
    ks = pid_k * CH
    ke = tl.minimum(ks + CH, K)
    a_ptr = A + offm[:, None]*sam + (ks + offk)[None, :]*sak
    b_ptr = B + (ks + offk)[:, None]*sbk + offn[None, :]*sbn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(ks, ke, BK):
        a = tl.load(a_ptr, mask=(offm[:, None] < M) & (k + offk[None, :] < ke), other=0.0)
        b = tl.load(b_ptr, mask=(k + offk[:, None] < ke) & (offn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptr += BK*sak; b_ptr += BK*sbk
    c_ptr = C + offm[:, None]*scm + offn[None, :]*scn
    m = (offm[:, None] < M) & (offn[None, :] < N)
    if SK == 1:
        tl.store(c_ptr, acc, mask=m)
    else:
        tl.atomic_add(c_ptr, acc, mask=m)

# ---------------------------------------------------------------- timing
def timed(fn, iters=200, warm=50, reps=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    xs = []
    for _ in range(reps):
        s = torch.cuda.Event(True); e = torch.cuda.Event(True)
        s.record()
        for _ in range(iters): fn()
        e.record(); torch.cuda.synchronize()
        xs.append(s.elapsed_time(e)*1000.0/iters)      # us/call
    xs.sort(); return xs[len(xs)//2]

def quick(fn, iters=20, warm=5):
    """오토튠용 저비용 측정"""
    try:
        for _ in range(warm): fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(True); e = torch.cuda.Event(True)
        s.record()
        for _ in range(iters): fn()
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e)*1000.0/iters
    except Exception:
        return float("inf")

def cgraph(fn):
    g = torch.cuda.CUDAGraph()
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(st)
    with torch.cuda.graph(g): fn()
    return g

# ---------------------------------------------------------------- split-K space (360, gemm_sk_exp.py와 동일)
SK_SPACE = [(bm, bn, bk, sk, w, s)
            for bm in (16, 32, 64) for bn in (64, 128, 256) for bk in (32, 64)
            for sk in (1, 2, 4, 8, 16) for w in (4, 8) for s in (3, 4)]

print(f"device={torch.cuda.get_device_name(GPU)}  torch={torch.__version__}  triton={triton.__version__}", flush=True)
print(f"shapes={len(SHAPES)}  splitK space={len(SK_SPACE)}  skip_tcomp={SKIP_TCOMP}", flush=True)
hdr = f"{'shape':<18}{'null':>8}{'torch':>9}{'tcomp':>9}{'our144':>9}{'trisk':>9}{'graph144':>10}{'graphSK':>9}  {'skcfg':<26}{'cos':>9}"
print(hdr, flush=True); print("-"*len(hdr), flush=True)

out = []
for shp in SHAPES:
    M, K, N = map(int, shp.split("x"))
    A  = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    B  = torch.randn(K, N, device=dev, dtype=torch.bfloat16)
    C  = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
    C32 = torch.zeros(M, N, device=dev, dtype=torch.float32)
    Cn = torch.zeros(4, device=dev, dtype=torch.float32)
    ref = torch.matmul(A, B).float()

    # arm 1: null
    t_null = timed(lambda: _null[(1,)](Cn))

    # arm 2: torch.matmul (cuBLAS)
    t_torch = timed(lambda: torch.matmul(A, B, out=C))

    # arm 3: torch.compile max-autotune
    t_tcomp = float("nan")
    if not SKIP_TCOMP:
        try:
            f = torch.compile(lambda a, b: a @ b, mode="max-autotune-no-cudagraphs", dynamic=False)
            f(A, B); torch.cuda.synchronize()
            t_tcomp = timed(lambda: f(A, B))
        except Exception as ex:
            print(f"  [tcomp FAIL {shp}] {type(ex).__name__}: {ex}", flush=True)

    # arm 4: our 144-space argmin-t
    cfg = CFGS.get(shp, [64, 128, 64, 4, 3])
    BM, BN, BK, W, S = cfg
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    def our():
        _mm[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1),
                  C.stride(0), C.stride(1), BM=BM, BN=BN, BK=BK, num_warps=W, num_stages=S)
    try:
        t_our = timed(our)
    except Exception as ex:
        print(f"  [our144 FAIL {shp}] {type(ex).__name__}: {ex}", flush=True); t_our = float("nan")

    # arm 5: triton + split-K, 360-config 수동 오토튠
    best = (float("inf"), None, None)
    t0 = time.time(); ntried = 0; nok = 0
    for (bm, bn, bk, sk, w, s) in SK_SPACE:
        if bm > max(16, 1 << (M-1).bit_length()) * 4: continue       # 극단적 M-낭비 컷
        gk = (triton.cdiv(M, bm), triton.cdiv(N, bn), sk)
        def mk(bm=bm, bn=bn, bk=bk, sk=sk, w=w, s=s, gk=gk):
            if sk > 1: C32.zero_()
            _mm_sk[gk](A, B, C32, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1),
                       C32.stride(0), C32.stride(1), BM=bm, BN=bn, BK=bk, SK=sk,
                       num_warps=w, num_stages=s)
        ntried += 1
        t = quick(mk)
        if math.isfinite(t):
            nok += 1
            if t < best[0]: best = (t, (bm, bn, bk, sk, w, s), mk)
    skcfg = best[1]; cos = float("nan"); t_sk = float("nan")
    if skcfg is not None:
        t_sk = timed(best[2])
        best[2]()                                                      # 정확도 확인
        torch.cuda.synchronize()
        cos = torch.nn.functional.cosine_similarity(
            C32.flatten().float(), ref.flatten(), dim=0).item()

    # graph replay 진단
    try:   t_g144 = timed(lambda g=cgraph(our): g.replay())
    except Exception: t_g144 = float("nan")
    try:   t_gsk = timed(lambda g=cgraph(best[2]): g.replay()) if skcfg else float("nan")
    except Exception: t_gsk = float("nan")

    print(f"{shp:<18}{t_null:8.2f}{t_torch:9.2f}{t_tcomp:9.2f}{t_our:9.2f}{t_sk:9.2f}"
          f"{t_g144:10.2f}{t_gsk:9.2f}  {str(skcfg):<26}{cos:9.5f}", flush=True)
    print(f"    [splitK autotune: {nok}/{ntried} ok, {time.time()-t0:.0f}s]", flush=True)
    out.append(dict(shape=shp, M=M, K=K, N=N, null=t_null, torch=t_torch, tcomp=t_tcomp,
                    our144=t_our, trisk=t_sk, graph144=t_g144, graphSK=t_gsk,
                    our_cfg=cfg, sk_cfg=skcfg, cos=cos, sk_ok=nok, sk_tried=ntried))
    del A, B, C, C32, Cn, ref; torch.cuda.empty_cache()

os.makedirs(os.path.dirname(OUTJSON), exist_ok=True)
json.dump(out, open(OUTJSON, "w"), indent=1)
print(f"\nwrote {OUTJSON}", flush=True)

# ---------------------------------------------------------------- 판정
print("\n=== 판정 ===", flush=True)
fin = lambda xs: [x for x in xs if isinstance(x, float) and math.isfinite(x)]
if out:
    mn = min(o["null"] for o in out)
    print(f"[1] null 바닥 = {mn:.2f} us", flush=True)
    print("    " + ("치명: 빈 커널이 바닥값 -> 13us는 계측/런치 오버헤드. 전 캠페인 재측정."
                    if mn > 8 else "OK: 하네스는 깨끗. 13us 바닥은 커널 쪽."), flush=True)
    print("[2] 우리 144공간 vs 벤더/컴파일러", flush=True)
    for o in out:
        r1 = o["our144"]/o["torch"] if o["torch"] else float("nan")
        r2 = o["our144"]/o["tcomp"] if o["tcomp"] == o["tcomp"] and o["tcomp"] else float("nan")
        flag = "  <= 공간 결핍" if (r1 == r1 and r1 > 1.3) else ""
        print(f"    {o['shape']:<18} our/torch={r1:5.2f}  our/tcomp={r2:5.2f}{flag}", flush=True)
    print("[3] split-K가 바닥을 뚫는가", flush=True)
    for o in out:
        if o["trisk"] != o["trisk"]: continue
        r = o["trisk"]/o["our144"] if o["our144"] else float("nan")
        rt = o["trisk"]/o["torch"] if o["torch"] else float("nan")
        tag = ""
        if r == r and r < 0.85: tag = f"  <= split-K가 {100*(1-r):.0f}% 빠름. 144공간 '문'은 왜곡."
        if o["cos"] == o["cos"] and o["cos"] < 0.99: tag += f"  [COS LOW {o['cos']:.4f}]"
        print(f"    {o['shape']:<18} trisk/our144={r:5.2f}  trisk/torch={rt:5.2f}  SK={o['sk_cfg'][3] if o['sk_cfg'] else '-'}{tag}", flush=True)
    rr = fin([o["trisk"]/o["torch"] for o in out if o["torch"]])
    if rr:
        print(f"    문헌 Triton 대역 0.6~1.0 대비: 우리 trisk/torch = {min(rr):.2f} ~ {max(rr):.2f}", flush=True)
    print("[4] 런치 오버헤드 / 양자 (RLDX에서 q=2.065us 관측)", flush=True)
    for o in out:
        if o["graph144"] == o["graph144"] and o["our144"]:
            r = o["graph144"]/o["our144"]
            if r < 0.85: print(f"    {o['shape']:<18} graph가 {100*(1-r):.0f}% 빠름 = 런치 오버헤드 실재", flush=True)
    gv = fin([o["graph144"] for o in out] + [o["graphSK"] for o in out])
    if len(gv) >= 4:
        def sc(q): return sum(abs(v/q - round(v/q)) for v in gv)/len(gv)
        bq = min(((sc(1.0+0.0005*i), 1.0+0.0005*i) for i in range(6000)))
        print(f"    graph 측정값 최적 양자 q={bq[1]:.4f}us score={bq[0]:.4f} (랜덤~0.25, 격자~0.0)", flush=True)
print("EXP0V_DONE", flush=True)
