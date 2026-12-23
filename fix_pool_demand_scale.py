#!/usr/bin/env python3
"""Optional env knob to bias the per-group pool split toward the main group.

`plan_pool_num_blocks` allocates memory proportionally to each group's
per-request block demand so every pool sustains the same concurrency. For
DSpark this gives [2459, 7863] blocks: the draft pool has far more blocks than
`max_num_seqs=32` in-flight requests need, while the main pool's prefix cache
headroom is only ~45 requests. Scaling down the non-main groups' demand
(env `VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE`, default 1.0) shifts memory to
the main pool's cache.
"""

from __future__ import annotations

import sys

TARGET = "/vllm-workspace/vllm/vllm/v1/core/kv_cache_utils.py"

ANCHOR = """    if target_prompt_len is None:
        demand = [
            g.max_allocated_blocks_per_request(vllm_config) for g in device_groups
        ]
    else:
        demand = [
            _blocks_per_request_at(g, target_prompt_len, vllm_config)
            for g in device_groups
        ]
"""

INSERT = """    try:
        _demand_scale = float(
            os.environ.get("VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE", "1") or "1"
        )
    except ValueError:
        _demand_scale = 1.0
    if _demand_scale != 1.0 and len(demand) > 1:
        demand = [demand[0]] + [d * _demand_scale for d in demand[1:]]
"""

MARKER = "VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE"


def main() -> int:
    src = open(TARGET).read()
    if MARKER in src:
        print("already")
        return 0
    n = src.count(ANCHOR)
    if n != 1:
        print(f"ANCHOR-NOT-FOUND ({n})")
        return 1
    src = src.replace(ANCHOR, ANCHOR + INSERT, 1)
    open(TARGET, "w").write(src)
    print("demand-scale knob applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
