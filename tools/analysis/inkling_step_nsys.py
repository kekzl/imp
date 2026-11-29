#!/usr/bin/env python3
"""inkling_step_nsys.py - where an Inkling batched decode step spends its time outside the forward.

Reads an nsys SQLite export of an imp-server run with 2 concurrent streams, captured with
`-t cuda --cuda-graph-trace=node` (add `--gpuctxsw=true` for the foreign-context column).
A step runs from one launch of the 2-row peer graph (InklingForward::run_peers) to the next.
Per step: the graph's GPU span, the GPU work outside it by name (LM head, sampler, copies),
the idle rest, the host window from the sampler's cudaEventSynchronize to the next graph
launch, and how much of each idle gap >= 50 us another process's GPU context held.

Usage:
  inkling_step_nsys.py profile.sqlite [--graph ID]

Without --graph the most launched graph of 1084 kernels is taken (Inkling-2-Mini 2-row step).
Capture (myOS host, nsys of imp:toolchain's nsight-compute install; graceful `docker stop`):
  nsys profile -t cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --gpuctxsw=true \
      -o /out/run imp-server --model /models/Inkling-2-Mini
"""

import argparse
import bisect
import collections
import sqlite3

STEP_GAP_NS = 30e6  # a period above this is a gap between requests, not a step


def pct(v, qs=(0.1, 0.5, 0.9, 0.99)):
    s = sorted(v)
    return " ".join(f"p{int(q * 100)} {s[int(len(s) * q)] / 1e3:.1f}" for q in qs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--graph", type=int, default=None)
    a = ap.parse_args()
    db = sqlite3.connect(a.db)
    names = dict(db.execute("select id, value from StringIds"))
    api = sorted(
        (s, e, names[n], c)
        for s, e, n, c in db.execute("select start, end, nameId, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME")
    )
    kern = db.execute("select start, end, correlationId, shortName, graphId from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    by_corr = collections.defaultdict(list)
    for k in kern:
        by_corr[k[2]].append(k)
    # (first kernel start, last kernel end, kernels, graphId, launch api start)
    graphs = []
    for s, _, n, c in api:
        ks = by_corr.get(c) if n.startswith("cudaGraphLaunch") else None
        if ks:
            graphs.append((min(k[0] for k in ks), max(k[1] for k in ks), len(ks), ks[0][4], s))
    kinds = collections.Counter((g[3], g[2]) for g in graphs)
    gid = a.graph
    if gid is None:
        cands = [(n, g) for (g, k), n in kinds.items() if k == 1084]
        gid = max(cands)[1] if cands else kinds.most_common(1)[0][0][0]
    peer = sorted(g for g in graphs if g[3] == gid)
    graph_corr = {c for c, ks in by_corr.items() if ks[0][4]}
    other = [(k[0], k[1], names[k[3]]) for k in kern if k[2] not in graph_corr]
    other += [
        (s, e, f"memcpy {b}B kind{k} src{sk}")
        for s, e, b, k, sk in db.execute("select start, end, bytes, copyKind, srcKind from CUPTI_ACTIVITY_KIND_MEMCPY")
    ]
    other.sort()
    ost = [o[0] for o in other]
    syncs = [(s, e) for s, e, n, _ in api if n.startswith("cudaEventSynchronize")]
    sst = [s for s, _ in syncs]
    per_name = collections.defaultdict(lambda: [0, 0])
    periods, spans, busy, win = [], [], [], []
    for g, h in zip(peer, peer[1:]):
        if h[0] - g[0] > STEP_GAP_NS:
            continue
        periods.append(h[0] - g[0])
        spans.append(g[1] - g[0])
        j, union, cur = bisect.bisect_left(ost, g[0]), 0, g[1]
        while j < len(other) and other[j][0] < h[0]:
            s, e, n = other[j]
            per_name[n][0] += 1
            per_name[n][1] += e - s
            lo, hi = max(s, cur), min(e, h[0])
            if hi > lo:
                union, cur = union + hi - lo, hi
            j += 1
        busy.append(union)
        j = bisect.bisect_left(sst, h[4]) - 1
        if j >= 0 and syncs[j][0] >= g[4]:
            win.append(h[4] - syncs[j][1])
    n = len(periods)
    if not n:
        print(f"graph {gid}: no steps")
        return
    m = lambda v: sum(v) / len(v) / 1e3  # noqa: E731
    print(f"graph {gid}: {n} steps, period {m(periods):.1f} us = graph span {m(spans):.1f} + other GPU "
          f"{m(busy):.1f} + idle {m(periods) - m(spans) - m(busy):.1f}")
    print(f"period us: {pct(periods)}; graph span us: {pct(spans)}")
    if win:
        print(f"host window sampler sync -> graph launch us: {pct(win)}")
    print("GPU work outside the graph per step (count, us):")
    for name, (c, t) in sorted(per_name.items(), key=lambda x: -x[1][1])[:12]:
        print(f"  {c / n:5.2f} x {t / n / 1e3:8.1f} us  {name[:80]}")
    has_ctx = db.execute(
        "select count(*) from sqlite_master where name = 'GPU_CONTEXT_SWITCH_EVENTS'").fetchone()[0]
    if not has_ctx:
        return
    # contextId 0 = a process nsys does not trace (desktop compositor, other GPU clients).
    iv, st = [], None
    for t, tag in db.execute(
            "select timestamp, tag from GPU_CONTEXT_SWITCH_EVENTS where contextId = 0 order by timestamp"):
        if tag == 8:  # RESTORE_START
            st = t
        elif tag == 7 and st is not None:  # SAVE_END
            iv.append((st, t))
            st = None
    ivs = [x[0] for x in iv]

    def foreign(lo, hi):
        tot, i = 0, max(bisect.bisect_left(ivs, lo) - 1, 0)
        while i < len(iv) and iv[i][0] < hi:
            tot += max(0, min(hi, iv[i][1]) - max(lo, iv[i][0]))
            i += 1
        return tot

    ops = sorted([(k[0], k[1]) for k in kern] + [(o[0], o[1]) for o in other if o[2].startswith("memcpy")])
    lo, hi = peer[0][0], peer[-1][1]
    gaps, cur = [], None
    for s, e in ops:
        if s < lo or s > hi:
            continue
        if cur is not None and 50e3 <= s - cur < STEP_GAP_NS:
            gaps.append((cur, s))
        cur = e if cur is None else max(cur, e)
    tot = sum(e - s for s, e in gaps)
    fo = sum(foreign(s, e) for s, e in gaps)
    print(f"idle gaps >= 50 us: {len(gaps)}, {tot / n / 1e3:.1f} us per step, a foreign context held "
          f"{fo / max(tot, 1) * 100:.1f} %; foreign residency {foreign(lo, hi) / (hi - lo) * 100:.2f} % "
          f"of {(hi - lo) / 1e6:.0f} ms in {len(iv)} intervals")


if __name__ == "__main__":
    main()
