#!/usr/bin/env python3
"""Per-request cached-token comparison between two teleagi reports.

Aligns on request id and reports:
  - overall + per-50-segment hit rate over common ids only
  - per-request cached differences (both hit, one hit, equal)
  - top differences
Usage: python3 cmp_per_req.py <reportA> <reportB> [nameA] [nameB]
"""
import re
import sys


def parse(path):
    rows = {}
    for ln in open(path, encoding="utf-8", errors="replace"):
        if not ln.startswith("| "):
            continue
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) < 12 or not c[0].isdigit():
            continue
        m = re.search(r"\((\d+)\)", c[7])
        cached = int(m.group(1)) if m else 0
        try:
            prompt = int(c[4])
            out = int(c[5])
        except ValueError:
            continue
        rows[int(c[0])] = (prompt, cached, out)
    return rows


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def main():
    fa, fb = sys.argv[1], sys.argv[2]
    la = sys.argv[3] if len(sys.argv) > 3 else "A"
    lb = sys.argv[4] if len(sys.argv) > 4 else "B"
    A, B = parse(fa), parse(fb)
    common = sorted(set(A) & set(B))
    print(f"=== common ids: {len(common)} (max id {max(common) if common else 0}) ===")
    pa = sum(A[i][0] for i in common)
    ca = sum(A[i][1] for i in common)
    pb = sum(B[i][0] for i in common)
    cb = sum(B[i][1] for i in common)
    print(f"{la}: prompt={pa:,} cached={ca:,} rate={pct(ca, pa):.2f}%")
    print(f"{lb}: prompt={pb:,} cached={cb:,} rate={pct(cb, pb):.2f}%")

    segs = sorted({(i - 1) // 50 for i in common})
    print("\nsegment (common ids only):")
    for s in segs:
        ids = [i for i in common if (i - 1) // 50 == s]
        pa = sum(A[i][0] for i in ids)
        ca = sum(A[i][1] for i in ids)
        pb = sum(B[i][0] for i in ids)
        cb = sum(B[i][1] for i in ids)
        print(
            f" {s*50+1:3d}-{s*50+50:3d} n={len(ids):3d} {la}={pct(ca, pa):5.1f}% ({ca:,})  "
            f"{lb}={pct(cb, pb):5.1f}% ({cb:,})"
        )

    both = [i for i in common if A[i][1] > 0 and B[i][1] > 0]
    onlya = [i for i in common if A[i][1] > 0 and B[i][1] == 0]
    onlyb = [i for i in common if A[i][1] == 0 and B[i][1] > 0]
    print(f"\nper-request: both>0 {len(both)}; only {la} {len(onlya)}; only {lb} {len(onlyb)}")

    diffs = []
    for i in both:
        if A[i][1] != B[i][1]:
            diffs.append((i, A[i][0], A[i][1], B[i][1]))
    lower = [d for d in diffs if d[3] < d[2]]
    higher = [d for d in diffs if d[3] > d[2]]
    print(f"both-hit with different cached: {len(diffs)}; {lb}<{la}: {len(lower)}; {lb}>{la}: {len(higher)}")

    lower.sort(key=lambda x: x[2] - x[3], reverse=True)
    print(f"\ntop 15 where {lb}<{la}:  id   prompt   {la}   {lb}   ratio")
    for i, p, a, b in lower[:15]:
        print(f"  {i:3d} {p:7d} {a:8d} {b:8d}  {b/a:.2f}")
    higher.sort(key=lambda x: x[3] - x[2], reverse=True)
    print(f"\ntop 15 where {lb}>{la}:  id   prompt   {la}   {lb}")
    for i, p, a, b in higher[:15]:
        print(f"  {i:3d} {p:7d} {a:8d} {b:8d}")
    if onlya:
        print(f"\nonly {la} hit ({len(onlya)}): {onlya[:40]}")
    if onlyb:
        print(f"\nonly {lb} hit ({len(onlyb)}): {onlyb[:40]}")


if __name__ == "__main__":
    main()
