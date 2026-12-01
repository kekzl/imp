#!/usr/bin/env python3
# Achieved DRAM bandwidth per decode GEMV kernel and grid from an `ncu --csv --page raw` dump
# (decode_gemv_bw_ncu.sh): calls, mean us, mean MB read, GB/s and % of the RTX 5090's 1792 GB/s.
# Lines that are not CSV rows (imp-cli's own output) are skipped.
import csv
import sys
from collections import defaultdict

PEAK = 1792.0
lines = [ln for ln in open(sys.argv[1], errors="replace") if ln.startswith('"')]
rows = list(csv.reader(lines))
head = next(i for i, r in enumerate(rows) if "Kernel Name" in r)
cols = rows[head]
K, G, T, B = (cols.index(c) for c in ("Kernel Name", "launch__grid_size", "gpu__time_duration.sum",
                                      "dram__bytes_op_read.sum"))
groups = defaultdict(lambda: [0, 0.0, 0.0])
for r in rows[head + 1:]:
    if len(r) != len(cols) or not r[T].replace(".", "").replace(",", "").isdigit():
        continue  # the units row
    g = groups[(r[K].split("(")[0].split("<")[0], int(r[G].replace(",", "")))]
    g[0] += 1
    g[1] += float(r[T].replace(",", ""))
    g[2] += float(r[B].replace(",", ""))
tot = defaultdict(lambda: [0, 0.0, 0.0])
print("kernel grid calls mean_us mean_MB GB/s pct")
for (name, grid), (n, ns, b) in sorted(groups.items()):
    print(f"{name} {grid} {n} {ns / n / 1e3:.2f} {b / n / 1e6:.2f} {b / ns:.0f} {100 * b / ns / PEAK:.1f}")
    t = tot[name]
    t[0] += n
    t[1] += ns
    t[2] += b
for name, (n, ns, b) in tot.items():
    print(f"{name} all {n} calls, {ns / 1e3:.1f} us, {b / 1e6:.1f} MB, {b / ns:.0f} GB/s, {100 * b / ns / PEAK:.1f} %")
