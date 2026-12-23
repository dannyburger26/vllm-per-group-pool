#!/usr/bin/env python3
"""Log each KV group's own cache-hit length during the fixed-point reconcile.

Answers "is the main model's hit capped, or is the draft group holding it
back?" without running a full replay: one probe request prints both groups'
`new_hit` plus the pool's free-block count.
"""

from __future__ import annotations

import sys

TARGET = "/vllm-workspace/vllm/vllm/v1/core/kv_cache_coordinator.py"

OLD = """                for group_id, blocks in zip(group_ids, hit_blocks):
                    hit_blocks_by_group[group_id] = blocks"""

NEW = """                for group_id, blocks in zip(group_ids, hit_blocks):
                    hit_blocks_by_group[group_id] = blocks
                _bp = self.single_type_managers[first_group_id].block_pool
                logger.info(
                    "GROUPHIT cls=%s bs=%d max_len=%d new_hit=%d pool=%d free=%d",
                    manager_cls.__name__, block_size, curr_hit_length,
                    _new_hit_length, _bp.num_gpu_blocks,
                    _bp.free_block_queue.num_free_blocks,
                )"""


def main() -> int:
    src = open(TARGET).read()
    if "GROUPHIT" in src:
        print("already")
        return 0
    if src.count(OLD) != 1:
        print(f"ANCHOR-NOT-FOUND (出现 {src.count(OLD)} 次)")
        return 1
    open(TARGET, "w").write(src.replace(OLD, NEW, 1))
    print("hitlog applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
