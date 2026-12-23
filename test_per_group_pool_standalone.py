#!/usr/bin/env python3
"""Standalone checks for the per-group pool algorithm.

No vLLM import: this reimplements the pure logic the patch adds (pool id
assignment, the memory split, the region geometry, the concurrency formula)
and checks it against the TeleChat3-285B + DSpark numbers measured on the
2P2D A3 deployment. It runs anywhere, including the container.

    python3 test_per_group_pool_standalone.py
"""

from __future__ import annotations

# --- measured on the deployment -------------------------------------------
# main group : FullAttention, DCP16 -> 2048 logical tokens per block id
# draft group: SlidingWindow, no DCP -> 128 tokens per block id
MAIN_IDS = 33                       # ceil(66000 / 2048)
DRAFT_IDS = 42                      # amortized DFlash tail reservation
POOL_BLOCKS = 2758                  # measured num_gpu_blocks
AVAILABLE = int(33.4 * 1024**3)     # per card at gpu_memory_utilization 0.95
BYTES_PER_ID = AVAILABLE / POOL_BLOCKS   # measured: 12.40 MiB per block id
DRAFT_PAGE_SHARE = 0.03             # 5-layer SWA draft vs 45-layer MLA target


# --------------------------------------------------------------------------
# mirrors of the patched logic
# --------------------------------------------------------------------------
def block_pool_ids(groups: list[tuple[bool]], pool_list: list[int] | None):
    """`KVCacheConfig.block_pool_ids`. groups = [(host_resident,)]."""
    if pool_list is None:
        return tuple(int(host) for host, in groups)
    ids, next_device, next_host = [], 0, len(pool_list)
    for (host,) in groups:
        if host:
            ids.append(next_host)
            next_host += 1
        else:
            assert next_device < len(pool_list), "more device groups than pools"
            ids.append(next_device)
            next_device += 1
    return tuple(ids)


def pool_num_blocks(pool_id: int, num_blocks: int, pool_list: list[int] | None,
                    host_blocks: int | None = None) -> int:
    """`KVCacheConfig.pool_num_blocks`."""
    if pool_list is not None and pool_id < len(pool_list):
        return pool_list[pool_id]
    if pool_id == 0:
        return num_blocks
    assert host_blocks is not None
    return host_blocks


def plan_pool_num_blocks(demand: list[int], page: list[int], available: int):
    """`plan_pool_num_blocks`, the memory split."""
    if len(demand) <= 1:
        return None
    per_concurrency = sum(d * p for d, p in zip(demand, page))
    if per_concurrency <= 0:
        return None
    concurrency = available // per_concurrency
    if concurrency <= 0:
        return None
    counts = [max(1, int(concurrency * d)) for d in demand]

    used = sum(c * p for c, p in zip(counts, page))
    leftover = available - used
    if leftover > 0:
        extra = leftover // per_concurrency
        if extra > 0:
            counts = [c + int(extra * d) for c, d in zip(counts, demand)]
            used = sum(c * p for c, p in zip(counts, page))
            leftover = available - used
        while leftover > 0:
            tightest = min(range(len(counts)), key=lambda i: counts[i] / demand[i])
            if leftover < page[tightest]:
                break
            counts[tightest] += 1
            leftover -= page[tightest]
        smallest = min(range(len(page)), key=lambda i: page[i] or float("inf"))
        if page[smallest] > 0 and leftover >= page[smallest]:
            counts[smallest] += int(leftover // page[smallest])
    return counts


def regions(pool_ids: list[int], group_bytes: list[int], group_blocks: list[int]):
    """Disjoint per-pool regions inside one backing allocation."""
    pool_region: dict[int, int] = {}
    for pid, b, n in zip(pool_ids, group_bytes, group_blocks):
        pool_region[pid] = pool_region.get(pid, 0) + b * n
    size = sum(pool_region.values())
    pool_offset, acc = {}, 0
    for pid in sorted(pool_region):
        pool_offset[pid] = acc
        acc += pool_region[pid]
    running: dict[int, int] = {}
    offsets = []
    for pid, b, n in zip(pool_ids, group_bytes, group_blocks):
        offsets.append(pool_offset[pid] + running.get(pid, 0))
        running[pid] = running.get(pid, 0) + b * n
    return offsets, size, pool_region


def concurrency(num_blocks: int, demand: list[int], pool_list: list[int] | None,
                pool_ids: tuple[int, ...]) -> float:
    """`get_max_concurrency_for_kv_cache_config`."""
    if pool_list is None:
        return num_blocks / sum(demand)
    return min(
        pool_num_blocks(pid, num_blocks, pool_list) / d
        for pid, d in zip(pool_ids, demand)
    )


# --------------------------------------------------------------------------
def main() -> int:
    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        print(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
        if not cond:
            failures.append(name)

    demand = [MAIN_IDS, DRAFT_IDS]
    page = [
        int(BYTES_PER_ID * (1 - DRAFT_PAGE_SHARE)),
        int(BYTES_PER_ID * DRAFT_PAGE_SHARE),
    ]
    device_groups = [(False,), (False,)]

    # ---- pool id assignment ------------------------------------------------
    print("== pool id assignment ==")
    check("legacy: all device groups share pool 0",
          block_pool_ids(device_groups, None) == (0, 0))
    check("private: device groups take pools 0,1",
          block_pool_ids(device_groups, [100, 200]) == (0, 1))
    check("private: host groups follow the device pools",
          block_pool_ids([(False,), (True,)], [100]) == (0, 1))
    check("legacy: host group keeps pool 1",
          block_pool_ids([(False,), (True,)], None) == (0, 1))

    # ---- pool sizes --------------------------------------------------------
    print("\n== pool sizes ==")
    check("legacy: pool 0 is num_blocks",
          pool_num_blocks(0, POOL_BLOCKS, None) == POOL_BLOCKS)
    check("private: pool i is list[i]",
          pool_num_blocks(1, POOL_BLOCKS, [2700, 3500]) == 3500)
    check("private: falls back past the list",
          pool_num_blocks(5, POOL_BLOCKS, [2700], host_blocks=99) == 99)

    # ---- the split ---------------------------------------------------------
    print("\n== memory split ==")
    counts = plan_pool_num_blocks(demand, page, AVAILABLE)
    shared = concurrency(POOL_BLOCKS, demand, None, (0, 0))
    per_group = concurrency(POOL_BLOCKS, demand, counts, (0, 1))
    print(f"  bytes per block id: {BYTES_PER_ID / 1024**2:.2f} MiB "
          f"(main {page[0] / 1024**2:.2f} + draft {page[1] / 1024**2:.2f})")
    print(f"  pools: main={counts[0]}  draft={counts[1]}")
    print(f"  concurrency: shared {shared:.1f} -> private {per_group:.1f} "
          f"({per_group / shared:.2f}x)")

    check("split returns one pool per device group", len(counts) == 2)
    check("private beats shared by >2x", per_group > shared * 2.0,
          f"{per_group / shared:.2f}x")
    proportional = int(AVAILABLE // sum(d * p for d, p in zip(demand, page)))
    check("slack distribution does not lower the binding pool",
          per_group >= proportional, f"{per_group:.1f} >= {proportional}")
    check("no pool is starved",
          min(c / d for c, d in zip(counts, demand)) >= proportional,
          f"main={counts[0] / MAIN_IDS:.1f} draft={counts[1] / DRAFT_IDS:.1f}")

    # ---- geometry ----------------------------------------------------------
    print("\n== region geometry ==")
    offsets, size, pool_region = regions([0, 1], page, counts)
    check("regions fit in available memory", size <= AVAILABLE,
          f"{size / 1024**3:.2f} of {AVAILABLE / 1024**3:.2f} GiB")
    check("regions do not overlap",
          offsets[0] + page[0] * counts[0] <= offsets[1],
          f"main ends at {offsets[1] / 1024**3:.2f} GiB")
    check("no tail waste", AVAILABLE - size < min(page),
          f"{(AVAILABLE - size) / 1024**2:.2f} MiB unused")
    check("one region per pool", len(pool_region) == 2)
    check("pools have different sizes",
          pool_region[0] != pool_region[1],
          f"main {pool_region[0] / 1024**3:.2f} GiB / "
          f"draft {pool_region[1] / 1024**3:.2f} GiB")

    # ---- shared pool waste -------------------------------------------------
    print("\n== shared pool waste ==")
    main_used = shared * MAIN_IDS
    check("shared pool wastes the main array",
          main_used / POOL_BLOCKS < 0.5,
          f"main array {main_used / POOL_BLOCKS * 100:.0f}% used")
    check("private pool fills the main array",
          counts[0] / (shared * MAIN_IDS) > 2.0,
          f"{counts[0] / (shared * MAIN_IDS):.2f}x more main blocks")

    # ---- prefix cache headroom --------------------------------------------
    print("\n== prefix cache headroom (max_num_seqs=32) ==")
    in_flight = 32
    shared_reqs = (POOL_BLOCKS - in_flight * sum(demand)) / sum(demand)
    private_reqs = min(
        (c - in_flight * d) / d for c, d in zip(counts, demand)
    )
    print(f"  shared : {shared_reqs:.1f} requests of prefix cache")
    print(f"  private: {private_reqs:.1f} requests of prefix cache")
    check("private leaves more room for the prefix cache",
          private_reqs > 5 * shared_reqs,
          f"{private_reqs / shared_reqs:.1f}x")

    # ---- sensitivity -------------------------------------------------------
    print("\n== sensitivity to the assumed draft page share ==")
    for share in (0.01, 0.03, 0.05, 0.10):
        p = [int(BYTES_PER_ID * (1 - share)), int(BYTES_PER_ID * share)]
        c = plan_pool_num_blocks(demand, p, AVAILABLE)
        got = concurrency(POOL_BLOCKS, demand, c, (0, 1))
        print(f"  draft share {share:>4.0%} -> {got:5.1f} concurrent "
              f"({got / shared:.2f}x)")
        check(f"draft share {share:.0%} still beats shared by >2x",
              got > shared * 2.0)

    # ---- edge cases --------------------------------------------------------
    print("\n== edge cases ==")
    check("single device group -> no split",
          plan_pool_num_blocks([MAIN_IDS], [page[0]], AVAILABLE) is None)
    check("no memory -> no split",
          plan_pool_num_blocks(demand, page, 0) is None)
    check("zero page size -> no split",
          plan_pool_num_blocks(demand, [0, 0], AVAILABLE) is None)
    tiny = plan_pool_num_blocks(demand, page, page[0] * 2)
    check("memory below one concurrency unit -> safe fallback to shared pool",
          tiny is None, f"got {tiny}")
    one_unit = sum(d * p for d, p in zip(demand, page))
    exact = plan_pool_num_blocks(demand, page, one_unit)
    check("exactly one concurrency unit -> one request per pool",
          exact == demand, f"{exact}")
    check("counts never exceed available memory",
          sum(c * p for c, p in zip(counts, page)) <= AVAILABLE)

    # ---- a smaller draft window -------------------------------------------
    print("\n== draft window 4096 -> 2048 (26 ids) ==")
    ids_2k = [MAIN_IDS, 26]
    c2 = plan_pool_num_blocks(ids_2k, page, AVAILABLE)
    shared_2k = concurrency(POOL_BLOCKS, ids_2k, None, (0, 0))
    priv_2k = concurrency(POOL_BLOCKS, ids_2k, c2, (0, 1))
    print(f"  shared {shared_2k:.1f} -> private {priv_2k:.1f}")
    check("private still wins with a smaller draft window", priv_2k > shared_2k)

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
