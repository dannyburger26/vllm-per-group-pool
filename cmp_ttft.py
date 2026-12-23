#!/usr/bin/env python3
"""TTFT comparison between two teleagi reports, aligned by request id.

Report table columns: id | TTFT(s) | ... | prompt | output | ... | hit(cached)

Usage: python3 cmp_ttft.py <reportA> <nameA> <reportB> <nameB>
"""
import re
import sys

HIT = re.compile(r"\u2713 \((\d+)\)")


def load(path):
    rows = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        if not line.startswith("| "):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) < 12 or not c[0].isdigit():
            continue
        m = HIT.search(c[7])
        try:
            rows[int(c[0])] = (float(c[1]), int(c[4]), int(m.group(1)) if m else 0)
        except ValueError:
            continue
    return rows


def pct(vals, q):
    if not vals:
        return float("nan")
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def stat(vals):
    return f"n={len(vals):3d} mean={sum(vals)/len(vals):6.1f}s p50={pct(vals,0.5):6.1f}s p90={pct(vals,0.9):6.1f}s"


def show(name, rows):
    ids = sorted(rows)
    ttft = [rows[i][0] for i in ids]
    long_hit = [rows[i][0] for i in ids if rows[i][2] > 4096]
    no_hit = [rows[i][0] for i in ids if rows[i][2] <= 4096]
    print(f"=== {name} ===")
    print(f"  all        : {stat(ttft)}")
    if long_hit:
        print(f"  long-hit   : {stat(long_hit)}")
    if no_hit:
        print(f"  no-long-hit: {stat(no_hit)}")
    if long_hit and no_hit:
        print(f"  hit vs miss mean diff: {sum(long_hit)/len(long_hit) - sum(no_hit)/len(no_hit):+.1f}s")


def main():
    args = sys.argv[1:]
    if len(args) != 4:
        print(__doc__)
        return 1
    A = load(args[0])
    B = load(args[2])
    show(args[1], A)
    show(args[3], B)
    common = sorted(set(A) & set(B))
    diffs = [A[i][0] - B[i][0] for i in common]
    print(f"\n=== aligned {args[1]} - {args[3]} (common {len(common)}) ===")
    print(f"  mean TTFT diff: {sum(diffs)/len(diffs):+.1f}s   median: {pct(diffs,0.5):+.1f}s")
    for label, sel in (
        (f"{args[1]}长命中 {args[3]}不命中", [i for i in common if A[i][2] > 4096 and B[i][2] <= 4096]),
        (f"{args[1]}不命中 {args[3]}长命中", [i for i in common if A[i][2] <= 4096 and B[i][2] > 4096]),
    ):
        if sel:
            ta = sum(A[i][0] for i in sel) / len(sel)
            tb = sum(B[i][0] for i in sel) / len(sel)
            print(f"  {label} (n={len(sel)}): {args[1]} TTFT={ta:.1f}s  {args[3]} TTFT={tb:.1f}s  diff={ta-tb:+.1f}s")


if __name__ == "__main__":
    raise SystemExit(main())
