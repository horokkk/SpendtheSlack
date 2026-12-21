#!/usr/bin/env python3
"""#0c: 클럭 스위칭 레이턴시 — -lgc 발행 후 실제 SM 클럭이 목표에 도달할 때까지.
phase-aware(스텝 내 동작점 전환) 성립 여부의 근거. 소요 ~10분.
사용: GPU_IDX=1 CUDA_VISIBLE_DEVICES=1 LGC_PASS=... python3 exp0c_switch_latency.py
출력: out/exp0c_switch.csv (방향별 레이턴시 분포)
"""
import csv, os, statistics, subprocess, time

OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"out"); os.makedirs(OUT,exist_ok=True)
GPU=os.environ.get("GPU_IDX","1")

def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True).stdout.strip()
def _sudo(cmd):
    pw=os.environ.get("LGC_PASS","")
    if pw: return f"echo '{pw}' | sudo -S -p '' {cmd}"
    return f"sudo -n {cmd}"
def smclk(): return int(sh(f"nvidia-smi -i {GPU} --query-gpu=clocks.sm --format=csv,noheader,nounits"))

mx=int(sh(f"nvidia-smi -i {GPU} --query-gpu=clocks.max.sm --format=csv,noheader,nounits"))
lo=max(600, mx//2)
print(f"GPU{GPU}: max={mx}MHz low={lo}MHz, 20회 왕복 측정", flush=True)

# 주의: idle 상태에선 클럭이 안 올라갈 수 있어 가벼운 부하를 건다
import torch
a=torch.randn(2048,2048,device="cuda",dtype=torch.bfloat16)
import threading
stop=False
def burn():
    while not stop: a@a
th=threading.Thread(target=burn,daemon=True); th.start(); time.sleep(2)

rows=[]
try:
    for i in range(20):
        for tgt,label in [(lo,"down"),(mx,"up")]:
            t0=time.time()
            subprocess.run(_sudo(f"nvidia-smi -i {GPU} -lgc {tgt},{tgt}"),shell=True,check=True,capture_output=True)
            t_cmd=time.time()-t0
            while abs(smclk()-tgt)>60 and time.time()-t0<5: pass
            t_eff=time.time()-t0
            rows.append([i,label,tgt,round(t_cmd*1e3,1),round(t_eff*1e3,1)])
            print(f"  #{i} {label}->{tgt}MHz: cmd {t_cmd*1e3:.0f}ms, effective {t_eff*1e3:.0f}ms", flush=True)
finally:
    stop=True
    subprocess.run(_sudo(f"nvidia-smi -i {GPU} -rgc"),shell=True,capture_output=True)

with open(os.path.join(OUT,"exp0c_switch.csv"),"w",newline="") as f:
    w=csv.writer(f); w.writerow(["trial","dir","target_mhz","cmd_ms","effective_ms"]); w.writerows(rows)
eff=[r[4] for r in rows]
print(f"\neffective latency: median {statistics.median(eff):.0f}ms  p95 {sorted(eff)[int(len(eff)*0.95)-1]:.0f}ms")
print("판정: RLDX 스텝(~42ms)과 비교 — median이 수 ms대면 phase-aware 성립 가능, 수백 ms면 구간 수를 보수적으로.")
