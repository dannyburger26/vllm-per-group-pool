#!/usr/bin/env python3
"""Log the main group's cache-hit scan geometry and pool occupancy.

Answers whether a short hit comes from hash granularity or from eviction:

    HITDIAG hash_bs= bs= align= fine= maxlen= scanned= hit_blocks= hit_len= pool= free=

`hash_bs` is the pool's hash granularity (gcd of the group block sizes, so 128
for a DSpark target+draft pair and 2048 for a single-group MTP), `bs` the
group block size after DCP sharding. A short hit with a large `free` means the
prefix blocks were evicted or never cached, not that the pool is full.

Uses `print` on purpose: this module has no module-level `logger`.
"""

from __future__ import annotations

import sys

TARGET = "/vllm-workspace/vllm/vllm/v1/core/single_type_kv_cache_manager.py"

OLD = """        hit_length = len(computed_blocks[0]) * block_size

        # Phase 2 (fine-grained only): extend into the first non-full block by"""

NEW = """        hit_length = len(computed_blocks[0]) * block_size
        print(
            "HITDIAG hash_bs=%d bs=%d align=%d fine=%s maxlen=%d hit_blocks=%d "
            "hit_len=%d pool=%d free=%d"
            % (
                block_pool.hash_block_size,
                block_size,
                alignment_tokens,
                fine_grained,
                max_length,
                len(computed_blocks[0]),
                hit_length,
                block_pool.num_gpu_blocks,
                block_pool.free_block_queue.num_free_blocks,
            ),
            flush=True,
        )

        # Phase 2 (fine-grained only): extend into the first non-full block by"""


def main() -> int:
    src = open(TARGET).read()
    if "HITDIAG" in src:
        print("already")
        return 0
    n = src.count(OLD)
    if n != 1:
        print(f"ANCHOR-NOT-FOUND (出现 {n} 次)")
        return 1
    open(TARGET, "w").write(src.replace(OLD, NEW, 1))
    print("hitdiag applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
