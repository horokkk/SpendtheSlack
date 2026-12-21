#!/usr/bin/env python3
"""oracle 2단 준비: 거친 사다리(4클럭) 결과에서 shape별 config 숏리스트 생성.
숏리스트 = 각 클럭에서 (에너지 top-15 ∪ latency top-5) 합집합 — 순위 재편 대비 양축 포함.
홀드아웃 = 숏리스트 밖 무작위 10개(seed 42) — 숏리스트 누락 상한 검증용.
출력: out/oracle_subset.json {shape: {"shortlist": [...], "holdout": [...]}}
"""
import csv, json, os, random
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
subset = {}
data = {}  # shape -> cfg -> list of (us, mj)
for clk in (2842, 2200, 1800, 1300):
    for r in csv.DictReader(open(os.path.join(out, f"exp0h_v2clk{clk}.csv"))):
        cfg = (int(r["BM"]), int(r["BN"]), int(r["BK"]), int(r["warps"]), int(r["stages"]))
        data.setdefault(r["shape"], {}).setdefault(cfg, []).append(
            (clk, float(r["median_us"]), float(r["mj_per_call"])))
for shape, cfgs in data.items():
    short = set()
    for i, clk in enumerate((2842, 2200, 1800, 1300)):
        rows = [(c, v) for c, vs in cfgs.items() for v in vs if v[0] == clk]
        short |= set(c for c, v in sorted(rows, key=lambda x: x[1][2])[:20])
        short |= set(c for c, v in sorted(rows, key=lambda x: x[1][1])[:8])
    rest = sorted(set(cfgs) - short)
    rnd = random.Random(42)
    hold = rnd.sample(rest, min(10, len(rest)))
    subset[shape] = {"shortlist": sorted(short), "holdout": sorted(hold)}
    print(shape, "shortlist", len(short), "holdout", len(hold))
json.dump(subset, open(os.path.join(out, "oracle_subset.json"), "w"))
