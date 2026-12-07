#!/usr/bin/env python3
import json
import sys

rows = {}
for path in sys.argv[1:]:
    for b in json.load(open(path))["benchmarks"]:
        name = b["run_name"] if b["run_type"] == "aggregate" else b["run_name"].rsplit("/", 1)[0]
        r = rows.setdefault(name, {})
        if b.get("aggregate_name") == "BigO":
            r["fit"] = b["big_o"]
        elif b.get("aggregate_name") == "RMS":
            r["rms"] = b["rms"]
        elif b["run_type"] == "iteration":
            r["last"] = b


def rate(b):
    if "FLOP/s" in b:
        return f'{b["FLOP/s"] / 1e9:.2f} GFLOP/s'
    if "bytes_per_second" in b:
        return f'{b["bytes_per_second"] / 2**30:.1f} GiB/s'
    return f'{b["cpu_time"]:.1f} {b["time_unit"]}'


print("| Benchmark | Fit | RMS | Largest n | Rate | Residual / ε |")
print("| --- | --- | --- | --- | --- | --- |")
for name, r in rows.items():
    b = r["last"]
    res = f'{b["residual/eps"]:.2f}' if "residual/eps" in b else ""
    n = b["name"].rsplit("/", 1)[1]
    print(f'| `{name}` | O({r["fit"].strip("()")}) | {r["rms"]:.0%} | {n} | {rate(b)} | {res} |')
