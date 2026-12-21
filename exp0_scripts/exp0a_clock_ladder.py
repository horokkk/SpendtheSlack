#!/usr/bin/env python3
"""#0a: 클럭 사다리 × (T, J) — "개선 여지 존재" 생사판정.

기본 워크로드 = RLDX DROID 실측 GEMM shape 15종(기아, M=16~98, bf16)
             + 포화 대조군 2종(벽 위 — dT≈dClock이어야 정상).
--cmd 로 임의 커맨드(e2e 등)를 각 클럭에서 실행하는 모드도 지원.

사용: sudo -v && python3 exp0a_clock_ladder.py --points 8
출력: out/exp0a_results.csv, out/exp0a_summary.txt, out/power_<clock>.csv
"""
import argparse, csv, os, re, signal, subprocess, sys, threading, time

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)

# RLDX DROID physics-on 실측 shape (gemm_droid_results.json, M x K x N)
STARVED = ["18x1536x4608","18x1536x1536","18x1536x8192","18x4096x1536",
           "16x1536x4608","16x1536x8192","16x1536x1536","16x3072x1536",
           "16x4096x1536","16x5632x1536","16x6144x4096",
           "80x4096x4608","80x4096x21844","98x5632x1536","98x6144x4096"]
# 벽 위 대조군 (compute-bound): 백본급 M=613 + 정사각 레퍼런스
SATURATED = ["613x4096x8192", "4096x4096x4096"]

def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"cmd failed: {cmd}\n{r.stderr.strip()}")
    return r.stdout.strip()

def gpu_query(fields):
    return sh(f"nvidia-smi --query-gpu={fields} --format=csv,noheader,nounits").splitlines()[0]

def supported_clocks():
    txt = sh("nvidia-smi -q -d SUPPORTED_CLOCKS")
    clocks = sorted({int(m) for m in re.findall(r"Graphics\s*:\s*(\d+)\s*MHz", txt)}, reverse=True)
    if not clocks:  # 폴백: max만 알 때 등간격 합성
        mx = int(gpu_query("clocks.max.sm"))
        clocks = list(range(mx, mx // 3, -(mx // 12)))
    return clocks

def pick_ladder(clocks, n):
    if len(clocks) <= n: return clocks
    idx = [round(i * (len(clocks) - 1) / (n - 1)) for i in range(n)]
    return [clocks[i] for i in idx]

def _sudo(cmd):
    pw=os.environ.get("LGC_PASS","")
    if pw: return f"echo '{pw}' | sudo -S -p '' {cmd}"
    return f"sudo -n {cmd}"
NVME_T=None
def nvme_temp():
    global NVME_T
    import glob
    if NVME_T is None:
        for n in glob.glob("/sys/class/hwmon/hwmon*/name"):
            if open(n).read().strip()=="nvme":
                NVME_T=n.replace("name","temp1_input"); break
        else: NVME_T=""
    try: return int(open(NVME_T).read())/1000 if NVME_T else -1
    except Exception: return -1

def temp_gate(limit=61.0, max_wait=240):
    t0=time.time()
    while time.time()-t0 < max_wait:
        t=nvme_temp()
        if t<0 or t<limit: return t
        print(f"  [gate] NVMe {t:.1f}C >= {limit}C — 냉각 대기...", flush=True)
        time.sleep(10)
    return nvme_temp()

def lock(mhz):   sh(_sudo(f"nvidia-smi -lgc {mhz},{mhz}"))
def unlock():    subprocess.run(_sudo("nvidia-smi -rgc"), shell=True, capture_output=True)

class PowerMon(threading.Thread):
    """20Hz 전력/클럭 폴러. pynvml 우선, nvidia-smi 폴백. CSV 원본 보존."""
    def __init__(self, path, hz=20):
        super().__init__(daemon=True); self.path=path; self.dt=1.0/hz
        self.stop_ev=threading.Event(); self.samples=[]
        try:
            import pynvml; pynvml.nvmlInit()
            gi=int(os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")[0])
            self.h=pynvml.nvmlDeviceGetHandleByIndex(gi); self.nv=pynvml
        except Exception:
            self.nv=None
    def read(self):
        if self.nv:
            p=self.nv.nvmlDeviceGetPowerUsage(self.h)/1000.0
            c=self.nv.nvmlDeviceGetClockInfo(self.h, self.nv.NVML_CLOCK_SM)
            return p, c
        row=sh(f"nvidia-smi -i {os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]} --query-gpu=power.draw,clocks.sm --format=csv,noheader,nounits").splitlines()[0]; p,c=[x.strip() for x in row.split(",")]
        return float(p), int(c)
    def read_limit(self):
        try: return self.nv.nvmlDeviceGetPowerManagementLimit(self.h)/1000.0
        except Exception: return -1
    def energy_mj(self):
        # 1차 소스: HW 적분 카운터 (샘플링 듀티사이클 오차 회피 — 2312.02741 지뢰 대응)
        if self.nv:
            try: return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)  # mJ since driver load
            except Exception: return None
        return None
    def run(self):
        with open(self.path,"w",newline="") as f:
            w=csv.writer(f); w.writerow(["t","power_w","sm_mhz","plimit_w","nvme_c"])
            while not self.stop_ev.is_set():
                try:
                    p,c=self.read(); t=time.time()
                    self.samples.append((t,p,c)); w.writerow([f"{t:.3f}",f"{p:.1f}",c,f"{self.read_limit():.0f}",f"{nvme_temp():.1f}"])
                except Exception: pass
                time.sleep(self.dt)
    def halt(self): self.stop_ev.set(); self.join(timeout=2)
    def mean_power(self, t0, t1):
        xs=[p for t,p,_ in self.samples if t0<=t<=t1]
        if len(xs)>=10: xs=sorted(xs)[len(xs)//10 : -len(xs)//10 or None]  # 양끝 10% 트림
        return sum(xs)/len(xs) if xs else float("nan")

def bench_gemm(shape, min_sec=3.0, warmup=50):
    import torch
    M,K,N=map(int,shape.split("x"))
    a=torch.randn(M,K,device="cuda",dtype=torch.bfloat16)
    b=torch.randn(K,N,device="cuda",dtype=torch.bfloat16)
    c=torch.empty(M,N,device="cuda",dtype=torch.bfloat16)  # out 재사용 — 메모리 고정
    for _ in range(warmup): torch.mm(a,b,out=c)
    torch.cuda.synchronize()
    # 반복수 자동 캘리브레이션 → 클럭점당 min_sec 이상 지속 (전력 폴링 안정화)
    s=torch.cuda.Event(True); e=torch.cuda.Event(True)
    s.record()
    for _ in range(200): torch.mm(a,b,out=c)
    e.record(); torch.cuda.synchronize()
    per=s.elapsed_time(e)/200/1000  # sec/iter
    iters=min(max(200, int(min_sec/max(per,1e-7))), 2_000_000)
    t0=time.time(); s.record()
    for _ in range(iters): torch.mm(a,b,out=c)
    e.record(); torch.cuda.synchronize(); t1=time.time()
    return s.elapsed_time(e)*1000/iters, t0, t1  # us/iter, wall window

def bench_cmd(cmd):
    t0=time.time(); subprocess.run(cmd, shell=True, check=True); t1=time.time()
    return (t1-t0)*1e6, t0, t1  # us total

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=8)
    ap.add_argument("--clocks", type=str, default="", help="예: 3105,2500,2000,1500 (지정 시 --points 무시)")
    ap.add_argument("--cmd", type=str, default="", help="e2e 모드: 각 클럭에서 이 커맨드 실행")
    ap.add_argument("--min-sec", type=float, default=3.0)
    a=ap.parse_args()

    name=gpu_query("name")
    ladder=[int(x) for x in a.clocks.split(",")] if a.clocks else pick_ladder(supported_clocks(), a.points)
    print(f"GPU: {name} | ladder: {ladder}")
    sh(_sudo("nvidia-smi -lgc 0,99999"), check=False)  # sudo 캐시/권한 프로브
    unlock()

    shapes=[("starved",s) for s in STARVED]+[("saturated",s) for s in SATURATED]
    rows=[]
    signal.signal(signal.SIGINT, lambda *x:(unlock(), sys.exit(1)))
    try:
        for mhz in ladder:
            tg=temp_gate(); print(f"[rung {mhz}MHz] NVMe {tg:.1f}C에서 시작", flush=True)
            lock(mhz); time.sleep(1.0)
            mon=PowerMon(os.path.join(OUT,f"power_{mhz}.csv")); mon.start()
            if a.cmd:
                e0=mon.energy_mj(); us,t0,t1=bench_cmd(a.cmd); e1=mon.energy_mj()
                p=mon.mean_power(t0,t1)
                e_hw=(e1-e0) if (e0 is not None and e1 is not None) else float("nan")
                rows.append([mhz,"cmd","e2e",us,p,us*p/1e3,e_hw])
                print(f"  {mhz}MHz e2e: {us/1e6:.3f}s  {p:.0f}W  poll {us*p/1e9:.1f}J  hw {e_hw/1e3:.1f}J")
            else:
                for grp,s in shapes:
                    e0=mon.energy_mj(); us,t0,t1=bench_gemm(s, a.min_sec); e1=mon.energy_mj()
                    p=mon.mean_power(t0,t1)
                    e_hw=(e1-e0) if (e0 is not None and e1 is not None) else float("nan")
                    rows.append([mhz,grp,s,us,p,us*p/1e3,e_hw])  # j_mj_poll = mJ/iter
                    print(f"  {mhz}MHz {s:>16} [{grp}]: {us:8.2f}us  {p:6.1f}W  {us*p/1e3:8.3f}mJ  hw{e_hw:9.0f}mJ", flush=True)
            mon.halt()
            clks=[c for _,_,c in mon.samples]
            if clks:
                off=sum(1 for c in clks if abs(c-mhz)>60)/len(clks)
                if off>0.10: print(f"  [DIRTY] {mhz}MHz rung: 샘플 {off*100:.0f}%가 락 이탈(데몬 개입 의심) — 재측정 필요", flush=True)
    finally:
        unlock()

    with open(os.path.join(OUT,"exp0a_results.csv"),"w",newline="") as f:
        w=csv.writer(f); w.writerow(["sm_mhz","group","shape","t_us","p_w","j_mj_poll","window_mj_hw"]); w.writerows(rows)

    # 판정 요약: 최고클럭 대비 각 클럭의 dT%, dJ%
    lines=[f"GPU {name} | ladder {ladder}",
           f"{'shape':>16} {'clk':>5} {'dT%':>7} {'dJ%':>7}  verdict(dT<<dJ ?)"]
    base={ (r[1],r[2]):(r[3],r[5]) for r in rows if r[0]==ladder[0] }
    for r in rows:
        m,g,s2,t,p,j=r[0],r[1],r[2],r[3],r[4],r[5]
        if m==ladder[0]: continue
        bt,bj=base[(g,s2)]; dT=(t/bt-1)*100; dJ=(1-j/bj)*100
        v="<<< FREE ENERGY" if (dJ>10 and dT<dJ/3) else ""
        lines.append(f"{s2:>16} {m:>5} {dT:>+6.1f} {dJ:>+6.1f}  {v}")
    open(os.path.join(OUT,"exp0a_summary.txt"),"w").write("\n".join(lines))
    print("\n".join(lines[:40])); print(f"\n>> out/exp0a_results.csv, out/exp0a_summary.txt")

if __name__=="__main__": main()
