#!/usr/bin/env python3
"""Compare prefix-cache hits between two replay reports, request by request.

    python3 cmp_hits.py <report_a.md> <label_a> <report_b.md> <label_b>

Both reports must come from the same dataset, same order, same concurrency --
otherwise the per-request diff is meaningless.
"""

from __future__ import annotations

import re
import sys

HIT = re.compile(r"\u2713 \((\d+)\)")


def load(path: str) -> dict[int, tuple[int, int, float]]:
    """request id -> (prompt tokens, cached tokens, ttft seconds)."""
    rows: dict[int, tuple[int, int, float]] = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith("| "):
                continue
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) < 12 or not c[0].isdigit():
                continue
            m = HIT.match(c[7])
            try:
                rows[int(c[0])] = (int(c[4]), int(m.group(1)) if m else 0, float(c[1]))
            except ValueError:
                continue
    return rows


def summarize(name: str, rows: dict[int, tuple[int, int, float]]) -> None:
    ids = sorted(rows)
    P = sum(rows[i][0] for i in ids)
    C = sum(rows[i][1] for i in ids)
    hits = [i for i in ids if rows[i][1] > 0]
    longs = [i for i in ids if rows[i][1] > 4096]
    print(f"=== {name}  n={len(ids)} ===")
    print(f"  prompt={P:,}  cached={C:,}  命中率={C / P * 100:.2f}%")
    print(f"  有命中={len(hits)}  长命中(>4096)={len(longs)}  每次命中平均={C // max(len(hits), 1)}")
    for a in range(0, max(ids) + 1, 50):
        seg = [i for i in ids if a < i <= a + 50]
        if not seg:
            continue
        sp = sum(rows[i][0] for i in seg)
        sc = sum(rows[i][1] for i in seg)
        nl = sum(1 for i in seg if rows[i][1] > 4096)
        print(
            f"    {a + 1:>3}-{a + 50:<3} n={len(seg):>2} 命中={sc / sp * 100:5.1f}% "
            f"长命中={nl:>2} 平均prompt={sp // len(seg):>7,}"
        )
    if longs:
        print(f"  长命中请求号: {longs[:30]}")
    print()


def main() -> int:
    if len(sys.argv) < 5:
        print(__doc__)
        return 1
    a, la, b, lb = sys.argv[1:5]
    ra, rb = load(a), load(b)
    if not ra or not rb:
        print("某个报告没解析到行，检查路径")
        return 1
    summarize(la, ra)
    summarize(lb, rb)

    common = sorted(set(ra) & set(rb))
    only_b = [i for i in common if ra[i][1] <= 4096 and rb[i][1] > 4096]
    only_a = [i for i in common if ra[i][1] > 4096 and rb[i][1] <= 4096]
    both = [i for i in common if ra[i][1] > 4096 and rb[i][1] > 4096]
    print(f"=== 逐请求对比（共同 {len(common)} 条）===")
    print(f"  两边都长命中: {len(both)}")
    print(f"  只有 {lb} 长命中: {len(only_b)}  {only_b[:25]}")
    print(f"  只有 {la} 长命中: {len(only_a)}  {only_a[:25]}")
    if only_b:
        avg_p = sum(ra[i][0] for i in only_b) // len(only_b)
        avg_b = sum(rb[i][1] for i in only_b) // len(only_b)
        print(f"  这些请求: 平均 prompt={avg_p:,}  {lb} 平均命中={avg_b:,}")
    print()
    print("=== TTFT 对比（长命中 vs 无命中）===")
    for name, rows in ((la, ra), (lb, rb)):
        lt = [rows[i][2] for i in rows if rows[i][1] > 4096]
        nt = [rows[i][2] for i in rows if rows[i][1] <= 4096]
        if lt and nt:
            print(
                f"  {name}: 长命中 TTFT 均值={sum(lt) / len(lt):.1f}s (n={len(lt)})  "
                f"无长命中={sum(nt) / len(nt):.1f}s (n={len(nt)})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
