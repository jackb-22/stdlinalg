#!/usr/bin/env python3
import json
import math
import sys
from statistics import median

rows = {}
# Arguments are JSON files, optionally as label=file to rename that file's cblas_* baselines
for arg in sys.argv[1:]:
    label, _, path = arg.rpartition("=")
    with open(path) as f:
        for b in json.load(f)["benchmarks"]:
            run = b["run_name"].replace("cblas", label, 1) if label else b["run_name"]
            if b["run_type"] == "aggregate":
                if b["aggregate_name"] == "BigO":
                    rows.setdefault(run, {})["fit"] = b["big_o"].strip("()")
                continue
            name, n = run.rsplit("/", 1)
            rows.setdefault(name, {}).setdefault("runs", {}).setdefault(int(n), []).append(b)


# Least-squares slope of log(time) against log(n) over the largest half of the sizes,
# past the caches the smallest sizes fit in: 1 is linear, 2 quadratic, 3 cubic.
def slope(runs):
    pts = sorted((n, median(b["cpu_time"] for b in bs)) for n, bs in runs.items())
    pts = pts[len(pts) // 2 :]
    xs = [math.log(n) for n, _ in pts]
    ys = [math.log(t) for _, t in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def rate(bs):
    if "FLOP/s" in bs[0]:
        return f'{median(b["FLOP/s"] for b in bs) / 1e9:.2f} GFLOP/s'
    if "bytes_per_second" in bs[0]:
        return f'{median(b["bytes_per_second"] for b in bs) / 2**30:.1f} GiB/s'
    return f'{median(b["cpu_time"] for b in bs):.1f} {bs[0]["time_unit"]}'


print("| Benchmark | Best fit | Slope | Largest n | Rate | Residual / ε |")
print("| --- | --- | --- | --- | --- | --- |")
for name, r in rows.items():
    n = max(r["runs"])
    bs = r["runs"][n]
    res = f'{median(b["residual/eps"] for b in bs):.2f}' if "residual/eps" in bs[0] else ""
    print(f'| `{name}` | O({r["fit"]}) | {slope(r["runs"]):.2f} | {n} | {rate(bs)} | {res} |')
