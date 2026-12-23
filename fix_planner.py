#!/usr/bin/env python3
"""Size private pools for the real working set, not the max_model_len worst case.

`plan_pool_num_blocks` derives each group's per-request block count from
`max_allocated_blocks_per_request`, which uses `max_model_len` (262144 here).
For a DCP-sharded target that is ~4x the real 66k prompts, so the target's
demand is over-counted and the narrow group (the SWA drafter, whose reservation
is fixed) gets starved: its pool ends up too small for `max_num_seqs` in-flight
requests, which causes preemption and leaves no room for the prefix cache.

This patch lets the caller pass the working-set prompt length, and computes the
demand locally instead of changing the three `max_allocated_blocks_per_request`
overrides (which also back the runtime admission gate).

Enable with `VLLM_PER_GROUP_KV_POOLS_PROMPT_LEN=<tokens>`; unset keeps the
max_model_len behaviour.
"""

from __future__ import annotations

import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/vllm-workspace"
UTILS = os.path.join(ROOT, "vllm/vllm/v1/core/kv_cache_utils.py")
PLANNING = os.path.join(ROOT, "vllm/vllm/v1/core/kv_cache_planning.py")

EDITS: list[tuple[str, str, str, str]] = [
    # 0) cdiv is used by the helper but not imported in this module
    (
        UTILS,
        "import-cdiv",
        """from vllm.utils.hashing import xxhash, xxhash_cbor""",
        """from vllm.utils.hashing import xxhash, xxhash_cbor
from vllm.utils.math_utils import cdiv""",
    ),
    # 1) the helper, right before the planner
    (
        UTILS,
        "helper",
        """def plan_pool_num_blocks(""",
        '''def _blocks_per_request_at(group, prompt_len: int, vllm_config) -> int:
    """`max_allocated_blocks_per_request` evaluated at `prompt_len`.

    Mirrors `SingleTypeKVCacheManager.max_allocated_blocks_per_request`, but
    takes the length explicitly so pool sizing can target the real working set
    instead of the `max_model_len` worst case. Kept local to the planner so the
    three manager overrides -- which also back the runtime admission gate --
    stay untouched.
    """
    blocks = group.manager_cls.max_admission_blocks(
        group.manager_config,
        group.block_size,
        max_in_flight_tokens=vllm_config.max_in_flight_tokens,
        max_model_len=prompt_len,
    )
    if blocks is not None:
        return blocks
    dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
    if group.dcp_sharded and dcp_world_size > 1:
        prompt_len = cdiv(prompt_len, dcp_world_size)
    return cdiv(prompt_len, group.block_size)


def plan_pool_num_blocks(''',
    ),
    # 2) planner signature
    (
        UTILS,
        "signature",
        """def plan_pool_num_blocks(
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
    available_memory: int,
) -> list[int] | None:""",
        """def plan_pool_num_blocks(
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
    available_memory: int,
    target_prompt_len: int | None = None,
) -> list[int] | None:""",
    ),
    # 3) demand at the target length
    (
        UTILS,
        "demand",
        """    demand = [g.max_allocated_blocks_per_request(vllm_config) for g in device_groups]""",
        """    if target_prompt_len is None:
        demand = [
            g.max_allocated_blocks_per_request(vllm_config) for g in device_groups
        ]
    else:
        demand = [
            _blocks_per_request_at(g, target_prompt_len, vllm_config)
            for g in device_groups
        ]""",
    ),
    # 4) wire: read the env var, pass it, and log the in-flight / cache split
    (
        PLANNING,
        "wire",
        """            pool_num_blocks_list = plan_pool_num_blocks(
                probe, vllm_config, stage_memory[0]
            )""",
        """            _target_len = (
                int(os.environ.get("VLLM_PER_GROUP_KV_POOLS_PROMPT_LEN", "0")) or None
            )
            pool_num_blocks_list = plan_pool_num_blocks(
                probe, vllm_config, stage_memory[0], _target_len
            )""",
    ),
    (
        PLANNING,
        "log",
        """                logger.info(
                    "Per-group KV pools enabled: %s blocks per pool, "
                    "%.1f concurrent requests",
                    pool_num_blocks_list,
                    min(
                        nb / g.max_allocated_blocks_per_request(vllm_config)
                        for g, nb in zip(
                            probe.kv_cache_groups, pool_num_blocks_list
                        )
                    ),
                )""",
        """                _max_seqs = vllm_config.scheduler_config.max_num_seqs
                _concurrency = min(
                    nb / d
                    for d, nb in zip(
                        [
                            (
                                _blocks_per_request_at(g, _target_len, vllm_config)
                                if _target_len is not None
                                else g.max_allocated_blocks_per_request(vllm_config)
                            )
                            for g in probe.kv_cache_groups
                        ],
                        pool_num_blocks_list,
                    )
                )
                logger.info(
                    "Per-group KV pools enabled: %s blocks per pool, "
                    "%.1f concurrent (prompt_len=%s, max_num_seqs=%d -> "
                    "%.1f requests of cache headroom)",
                    pool_num_blocks_list,
                    _concurrency,
                    _target_len or "max_model_len",
                    _max_seqs,
                    _concurrency - _max_seqs,
                )""",
    ),
]


def main() -> int:
    failed = []
    cache: dict[str, str] = {}
    for path, tag, old, new in EDITS:
        if path not in cache:
            cache[path] = open(path).read()
        n = cache[path].count(old)
        if n != 1:
            print(f"[{tag}] 出现 {n} 次（应为 1）")
            failed.append(tag)
            continue
        cache[path] = cache[path].replace(old, new, 1)
        print(f"[{tag}] applied")
    if failed:
        print(f"\n未应用: {failed}（文件未写入）")
        return 1
    for path, src in cache.items():
        open(path, "w").write(src)
    print("\nall planner edits applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
