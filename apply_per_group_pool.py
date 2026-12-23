#!/usr/bin/env python3
"""Per-group KV cache pools for vLLM -- v2, built on the existing pool API.

Why v2
------
v1 added a `num_blocks_per_group` FIELD to `KVCacheConfig`. That name already
belongs to a METHOD (`num_blocks_per_group(pool0_num_blocks)`), so the field
would have shadowed it. v1 also invented a parallel pool concept while vLLM
already ships one:

    block_pool_ids    -> "Block IDs are unique within a pool, not across pools."
    pool_num_blocks   -> pool 0 = device, pool 1 = hisparse host
    num_blocks_of     -> used by the worker / vLLM-Ascend view construction
    num_blocks_per_group(pool0) -> feeds block_table's max_num_blocks_per_group
    _WarmupBlockIds   -> already takes min over pools

v2 extends that API instead of replacing it, so the worker side needs no
change at all: block_table, warmup and the Ascend view construction all
already resolve a group's pool through these helpers, and the Ascend view
already honours `KVCacheTensor.offset` (`start = offset + layer_index *
layer_stride`) with a bounds check against the backing allocation.

Problem
-------
All device groups draw block ids from ONE pool, so a request consumes the SUM
of every group's blocks:

    max_concurrency = num_blocks / sum_g(blocks_per_request_g)

When one group's blocks cover few tokens (a sliding-window drafter; SWA
asserts `dcp_world_size == 1`, so DCP cannot scale it) next to a group whose
blocks cover many (a DCP-sharded full-attention target), the narrow group eats
the wide one's id budget. TeleChat3-285B + DSpark, 66k prompts:

    target  33 ids/request (2048 logical tokens per id, DCP16)
    drafter 42 ids/request ( 128 logical tokens per id, no DCP)
    -> the drafter uses ~4% of the bytes but 56% of the ids
    -> the target's block array is 56% allocated-but-unused

Fix
---
Every device group owns a private pool sized for its own demand, and the
concurrency is the tightest pool:

    max_concurrency = min_g(pool_num_blocks(pool_g) / blocks_per_request_g)

Tensor geometry keeps one backing allocation (`size` uniform, which
vLLM-Ascend's `unified_allocate_kv_cache` requires) and gives each pool a
disjoint region through `offset`.

Same 33.4 GiB per card: 36.8 -> 82.9 concurrent requests per engine (2.25x).

Opt-in
------
Only when `VLLM_PER_GROUP_KV_POOLS=1`. With the flag unset,
`pool_num_blocks_list` stays `None` and every helper returns exactly what it
returned before.

Usage
-----
    python3 apply_per_group_pool.py /vllm-workspace/vllm
    python3 apply_per_group_pool.py /vllm-workspace/vllm --revert
"""

from __future__ import annotations

import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/vllm-workspace"
REVERT = "--revert" in sys.argv

EDITS: list[tuple[str, str, str, str]] = []


def edit(path: str, tag: str, old: str, new: str) -> None:
    EDITS.append((path, tag, old, new))


# ==========================================================================
# 1) KVCacheTensor: which pool backs this tensor
# ==========================================================================
edit(
    "vllm/vllm/v1/kv_cache_interface.py",
    "tensor-pool-id",
    """    size: int  # total size of the backing allocation in bytes
    layers: list[str]  # layer names in L order
    layer_stride: int
    block_stride: int
    offset: int = 0  # byte offset of layers[0]'s block 0
    host_resident: bool = False""",
    """    size: int  # total size of the backing allocation in bytes
    layers: list[str]  # layer names in L order
    layer_stride: int
    block_stride: int
    offset: int = 0  # byte offset of layers[0]'s block 0
    host_resident: bool = False
    pool_id: int | None = None
    \"\"\"Pool whose block ids address this tensor.

    `None` falls back to `int(host_resident)`, the pre-existing two-pool
    layout (0 = device, 1 = hisparse host).\"\"\"""",
)

# ==========================================================================
# 2) KVCacheConfig: private pool sizes + pool resolution
# ==========================================================================
edit(
    "vllm/vllm/v1/kv_cache_interface.py",
    "config-field",
    '''    num_blocks: int
    """The number of KV cache blocks"""''',
    '''    num_blocks: int
    """The number of KV cache blocks"""
    pool_num_blocks_list: list[int] | None = field(default=None, kw_only=True)
    """Block count of each device pool when groups own private pools.

    `None` keeps the legacy layout: every device group draws from pool 0, so a
    request consumes the sum of every group's blocks, and the groups' tensors
    overlay the same bytes. When set, entry `i` is the size of device pool `i`
    and each device group owns exactly one pool; `num_blocks` is then the
    smallest entry.

    Keyword-only: `kv_cache_tensors` and `kv_cache_groups` follow `num_blocks`
    without defaults, so a defaulted field cannot sit between them."""''',
)

edit(
    "vllm/vllm/v1/kv_cache_interface.py",
    "block-pool-ids",
    """    @cached_property
    def block_pool_ids(self) -> tuple[int, ...]:
        \"\"\"Block pool each cache group indexes; pool 0 holds `num_blocks`.

        Block IDs are unique within a pool, not across pools.
        \"\"\"
        return tuple(int(group.host_resident) for group in self.kv_cache_groups)""",
    """    @cached_property
    def block_pool_ids(self) -> tuple[int, ...]:
        \"\"\"Block pool each cache group indexes; pool 0 holds `num_blocks`.

        Block IDs are unique within a pool, not across pools. With
        `pool_num_blocks_list` set, device groups take pools 0..n-1 one each
        instead of sharing pool 0; host-resident groups keep sharing one pool
        numbered after them.
        \"\"\"
        if self.pool_num_blocks_list is None:
            return tuple(int(group.host_resident) for group in self.kv_cache_groups)
        device_pools = len(self.pool_num_blocks_list)
        ids: list[int] = []
        next_device = 0
        next_host = device_pools
        for group in self.kv_cache_groups:
            if group.host_resident:
                ids.append(next_host)
                next_host += 1
            else:
                assert next_device < device_pools, (
                    "more device groups than private pools: "
                    f"{next_device} >= {device_pools}"
                )
                ids.append(next_device)
                next_device += 1
        return tuple(ids)""",
)

edit(
    "vllm/vllm/v1/kv_cache_interface.py",
    "pool-num-blocks",
    """    def pool_num_blocks(self, pool_id: int) -> int:
        \"\"\"Number of blocks in pool `pool_id`, null block included.\"\"\"
        if pool_id == 0:
            return self.num_blocks
        assert self.hisparse_host_num_blocks is not None
        return self.hisparse_host_num_blocks""",
    """    def pool_num_blocks(self, pool_id: int) -> int:
        \"\"\"Number of blocks in pool `pool_id`, null block included.\"\"\"
        if self.pool_num_blocks_list is not None and pool_id < len(
            self.pool_num_blocks_list
        ):
            return self.pool_num_blocks_list[pool_id]
        if pool_id == 0:
            return self.num_blocks
        assert self.hisparse_host_num_blocks is not None
        return self.hisparse_host_num_blocks""",
)

edit(
    "vllm/vllm/v1/kv_cache_interface.py",
    "num-blocks-per-group",
    """    def num_blocks_per_group(self, pool0_num_blocks: int) -> tuple[int, ...]:
        \"\"\"Blocks addressable by each cache group: its pool's size, with pool 0
        limited to `pool0_num_blocks`.\"\"\"
        return tuple(
            pool0_num_blocks if pool_id == 0 else self.pool_num_blocks(pool_id)
            for pool_id in self.block_pool_ids
        )""",
    """    def num_blocks_per_group(self, pool0_num_blocks: int) -> tuple[int, ...]:
        \"\"\"Blocks addressable by each cache group: its pool's size, with pool 0
        limited to `pool0_num_blocks`.

        With private pools every pool is independent, so the cap on the shared
        device pool does not apply and each group gets its own pool's size.
        \"\"\"
        if self.pool_num_blocks_list is not None:
            return tuple(
                self.pool_num_blocks(pool_id) for pool_id in self.block_pool_ids
            )
        return tuple(
            pool0_num_blocks if pool_id == 0 else self.pool_num_blocks(pool_id)
            for pool_id in self.block_pool_ids
        )""",
)

edit(
    "vllm/vllm/v1/kv_cache_interface.py",
    "num-blocks-of",
    """    def num_blocks_of(self, tensor: KVCacheTensor) -> int:
        \"\"\"Number of blocks addressable by the pool backing `tensor`.\"\"\"
        return self.pool_num_blocks(int(tensor.host_resident))""",
    """    def num_blocks_of(self, tensor: KVCacheTensor) -> int:
        \"\"\"Number of blocks addressable by the pool backing `tensor`.\"\"\"
        pool_id = (
            tensor.pool_id if tensor.pool_id is not None else int(tensor.host_resident)
        )
        return self.pool_num_blocks(pool_id)""",
)

# ==========================================================================
# 3) kv_cache_utils: planner + per-pool concurrency
# ==========================================================================
edit(
    "vllm/vllm/v1/core/kv_cache_utils.py",
    "planner",
    """def get_max_concurrency_for_kv_cache_config(""",
    '''def plan_pool_num_blocks(
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
    available_memory: int,
) -> list[int] | None:
    """Split `available_memory` into one private pool per device group.

    With one shared pool a request consumes the sum of every group's blocks,
    so a group whose blocks cover few tokens (a sliding-window drafter that
    DCP cannot scale) eats the id budget of a group whose blocks cover many.
    Private pools remove that coupling: group `g` needs
    `concurrency * blocks_per_request_g` blocks, and the concurrency is the
    largest value whose total memory fits.

    Returns `None` when there is nothing to split (a single device group), so
    the legacy shared pool stays in place.
    """
    device_groups = [g for g in kv_cache_config.kv_cache_groups if not g.host_resident]
    if len(device_groups) <= 1:
        return None

    demand = [g.max_allocated_blocks_per_request(vllm_config) for g in device_groups]
    # Bytes one block costs in a group: every layer keeps its own page.
    page = [
        sum(spec.page_size_bytes for spec in g.kv_cache_specs.values())
        for g in device_groups
    ]
    per_concurrency = sum(d * p for d, p in zip(demand, page))
    if per_concurrency <= 0:
        return None

    concurrency = available_memory // per_concurrency
    if concurrency <= 0:
        return None
    # Round down so the total never exceeds `available_memory`.
    counts = [max(1, int(concurrency * d)) for d in demand]

    # Hand the truncation slack back, so the split does not leave a hole the
    # size of one concurrency unit unused. Three passes, in this order:
    #   1. whole concurrency units, proportionally to demand (keeps the groups
    #      balanced, so no group becomes the new bottleneck);
    #   2. whole blocks to whichever pool is currently the tightest -- the only
    #      way to raise the concurrency the whole set of pools can sustain;
    #   3. whatever is left (less than one block of the tightest pool) to the
    #      pool with the smallest page, which fills it finest.
    used = sum(c * p for c, p in zip(counts, page))
    leftover = available_memory - used
    if leftover > 0:
        extra = leftover // per_concurrency
        if extra > 0:
            counts = [c + int(extra * d) for c, d in zip(counts, demand)]
            used = sum(c * p for c, p in zip(counts, page))
            leftover = available_memory - used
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


def get_max_concurrency_for_kv_cache_config(''',
)

edit(
    "vllm/vllm/v1/core/kv_cache_utils.py",
    "concurrency",
    """    limits = [kv_cache_config.num_blocks / num_blocks_per_request]""",
    """    limits = [kv_cache_config.num_blocks / num_blocks_per_request]
    if kv_cache_config.pool_num_blocks_list is not None:
        # Private pools: a request draws each group's blocks from that group's
        # own pool, so the binding limit is the tightest pool rather than the
        # sum over groups.
        limits = [
            kv_cache_config.pool_num_blocks(pool_id)
            / group.max_allocated_blocks_per_request(vllm_config)
            for group, pool_id in zip(
                kv_cache_config.kv_cache_groups,
                kv_cache_config.block_pool_ids,
            )
            if not group.host_resident
        ]""",
)

# ==========================================================================
# 4) coordinator: one BlockPool per pool id
# ==========================================================================
edit(
    "vllm/vllm/v1/core/kv_cache_coordinator.py",
    "pool-create",
    """        self.block_pool = BlockPool(
            num_gpu_blocks=kv_cache_config.num_blocks,
            enable_caching=enable_caching,
            hash_block_size=hash_block_size,
            enable_kv_cache_events=enable_kv_cache_events,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )

        self.single_type_managers = tuple(
            create_single_type_manager(
                kv_cache_group,
                max_in_flight_tokens=max_in_flight_tokens,
                max_model_len=max_model_len,
                block_pool=self.block_pool,""",
    """        _pool_ids = kv_cache_config.block_pool_ids
        if kv_cache_config.pool_num_blocks_list is None:
            _pool_sizes = {0: kv_cache_config.num_blocks}
        else:
            _pool_sizes = {
                pool_id: kv_cache_config.pool_num_blocks(pool_id)
                for pool_id in set(_pool_ids)
            }
        self.block_pools = {
            pool_id: BlockPool(
                num_gpu_blocks=num_blocks,
                enable_caching=enable_caching,
                hash_block_size=hash_block_size,
                enable_kv_cache_events=enable_kv_cache_events,
                metrics_collector=metrics_collector,
                num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            )
            for pool_id, num_blocks in _pool_sizes.items()
        }
        # Legacy alias, kept for the pool-agnostic reads below (the lookahead
        # token count is identical across pools; the single-group path uses
        # pool 0).
        self.block_pool = self.block_pools[0]

        self.single_type_managers = tuple(
            create_single_type_manager(
                kv_cache_group,
                max_in_flight_tokens=max_in_flight_tokens,
                max_model_len=max_model_len,
                block_pool=self.block_pools[_pool_ids[i]],""",
)

edit(
    "vllm/vllm/v1/core/kv_cache_coordinator.py",
    "new-step",
    """        self.block_pool.new_step_starts()
        for manager in self.single_type_managers:
            manager.new_step_starts()""",
    """        for pool in self.block_pools.values():
            pool.new_step_starts()
        for manager in self.single_type_managers:
            manager.new_step_starts()""",
)

# ==========================================================================
# 5) planning: disjoint per-pool regions + opt-in wiring
# ==========================================================================
edit(
    "vllm/vllm/v1/core/kv_cache_planning.py",
    "import-os",
    """import math
from collections import defaultdict""",
    """import math
import os
from collections import defaultdict""",
)

edit(
    "vllm/vllm/v1/core/kv_cache_planning.py",
    "geom-signature",
    """def get_kv_cache_config_from_groups(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int,
) -> KVCacheConfig:
    \"\"\"Materialize KV cache tensors for `kv_cache_groups` and exactly
    `num_blocks` blocks.\"\"\"""",
    """def get_kv_cache_config_from_groups(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int,
    pool_num_blocks_list: list[int] | None = None,
) -> KVCacheConfig:
    \"\"\"Materialize KV cache tensors for `kv_cache_groups` and exactly
    `num_blocks` blocks.

    With `pool_num_blocks_list` every device group owns a private pool and a
    disjoint region of the backing allocation; without it the groups overlay
    each other, which is sound because a block id is owned by one group at a
    time.\"\"\"""",
)

edit(
    "vllm/vllm/v1/core/kv_cache_planning.py",
    "geom-body",
    """    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    validate_kv_cache_layout(layout, kv_cache_groups)
    bytes_per_block = _get_kv_cache_bytes_per_block(kv_cache_groups, layout)
    interleaved_block_stride = bytes_per_block if layout.is_block_outermost else None
    size = bytes_per_block * num_blocks""",
    """    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    validate_kv_cache_layout(layout, kv_cache_groups)
    if pool_num_blocks_list is None:
        bytes_per_block = _get_kv_cache_bytes_per_block(kv_cache_groups, layout)
        interleaved_block_stride = (
            bytes_per_block if layout.is_block_outermost else None
        )
        size = bytes_per_block * num_blocks
        group_pool_ids = [0] * len(kv_cache_groups)
        group_num_blocks = [num_blocks] * len(kv_cache_groups)
        group_region_offset = [0] * len(kv_cache_groups)
    else:
        # Private pools: one region per pool, disjoint, inside a single
        # backing allocation so `size` stays uniform across tensors (backends
        # such as vLLM-Ascend's unified allocator require that).
        interleaved_block_stride = None
        group_pool_ids = []
        group_num_blocks = []
        next_device = 0
        for group in kv_cache_groups:
            if group.host_resident:
                group_pool_ids.append(len(pool_num_blocks_list))
                group_num_blocks.append(num_blocks)
            else:
                assert next_device < len(pool_num_blocks_list), (
                    "more device groups than private pools"
                )
                group_pool_ids.append(next_device)
                group_num_blocks.append(pool_num_blocks_list[next_device])
                next_device += 1
        group_bytes = [
            _get_kv_cache_bytes_per_block([g], layout) for g in kv_cache_groups
        ]
        pool_region: dict[int, int] = {}
        for pool_id, block_bytes, blocks in zip(
            group_pool_ids, group_bytes, group_num_blocks
        ):
            pool_region[pool_id] = pool_region.get(pool_id, 0) + block_bytes * blocks
        size = sum(pool_region.values())
        pool_offset: dict[int, int] = {}
        acc = 0
        for pool_id in sorted(pool_region):
            pool_offset[pool_id] = acc
            acc += pool_region[pool_id]
        running: dict[int, int] = {}
        group_region_offset = []
        for pool_id, block_bytes, blocks in zip(
            group_pool_ids, group_bytes, group_num_blocks
        ):
            group_region_offset.append(pool_offset[pool_id] + running.get(pool_id, 0))
            running[pool_id] = running.get(pool_id, 0) + block_bytes * blocks""",
)

edit(
    "vllm/vllm/v1/core/kv_cache_planning.py",
    "geom-loop",
    """    kv_cache_tensors = []
    for group in kv_cache_groups:
        byte_offset = 0
        for spec, layer_names in _group_layers_by_spec(group).items():
            block_stride = interleaved_block_stride
            padded_page = _get_layer_block_stride(spec)
            if block_stride is None and padded_page != spec.page_size_bytes:
                assert layout.is_block_compact, f"{layout.name} cannot pad pages"
                block_stride = padded_page
            layer_stride, block_stride, _, _, _ = compute_layout_strides(
                spec,
                num_blocks,
                len(layer_names),
                layout,
                fixed_strides=(None, block_stride, None, None, None),
            )
            kv_cache_tensors.append(
                KVCacheTensor(
                    size=size,
                    layers=layer_names,
                    layer_stride=layer_stride,
                    block_stride=block_stride,
                    offset=byte_offset,
                )
            )""",
    """    kv_cache_tensors = []
    for group_idx, group in enumerate(kv_cache_groups):
        byte_offset = group_region_offset[group_idx]
        blocks_in_group = group_num_blocks[group_idx]
        pool_id = group_pool_ids[group_idx]
        for spec, layer_names in _group_layers_by_spec(group).items():
            block_stride = interleaved_block_stride
            padded_page = _get_layer_block_stride(spec)
            if block_stride is None and padded_page != spec.page_size_bytes:
                assert layout.is_block_compact, f"{layout.name} cannot pad pages"
                block_stride = padded_page
            layer_stride, block_stride, _, _, _ = compute_layout_strides(
                spec,
                blocks_in_group,
                len(layer_names),
                layout,
                fixed_strides=(None, block_stride, None, None, None),
            )
            kv_cache_tensors.append(
                KVCacheTensor(
                    size=size,
                    layers=layer_names,
                    layer_stride=layer_stride,
                    block_stride=block_stride,
                    offset=byte_offset,
                    pool_id=pool_id,
                )
            )""",
)

edit(
    "vllm/vllm/v1/core/kv_cache_planning.py",
    "geom-return",
    """    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=(
            vllm_config.cache_config.prefix_cache_retention_interval
        ),
    )""",
    """    return KVCacheConfig(
        num_blocks=num_blocks,
        pool_num_blocks_list=pool_num_blocks_list,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=(
            vllm_config.cache_config.prefix_cache_retention_interval
        ),
    )""",
)

edit(
    "vllm/vllm/v1/core/kv_cache_planning.py",
    "wire",
    """    stage_configs: list[KVCacheConfig] = []
    for layers, groups in zip(stage_layers, groups_per_stage):
        assert sum(len(group.layer_names) for group in groups) == len(layers), (
            "Some layers are not assigned to any group."
        )
        stage_configs.append(
            builder.get_kv_cache_config_from_groups(vllm_config, groups, num_blocks)
        )""",
    """    # Opt-in private pools. Guarded to the single-stage case: with PP every
    # stage must agree on block ids, and a per-group split would break that.
    # `global_kv_cache_groups` is the whole model's groups, which is non-empty
    # for every real model -- it is NOT a "nothing to do" signal.
    pool_num_blocks_list: list[int] | None = None
    if os.environ.get("VLLM_PER_GROUP_KV_POOLS") == "1":
        skip = None
        if len(stage_layers) != 1:
            skip = f"pipeline stages = {len(stage_layers)} (need 1)"
        elif vllm_config.attention_config.hisparse_config is not None:
            skip = "HiSparse is enabled"
        elif any(g.host_resident for g in groups_per_stage[0]):
            skip = "a host-resident group is present"
        if skip is not None:
            logger.warning(
                "VLLM_PER_GROUP_KV_POOLS=1 but private pools are skipped: %s",
                skip,
            )
        else:
            from vllm.v1.core.kv_cache_utils import plan_pool_num_blocks

            probe = builder.get_kv_cache_config_from_groups(
                vllm_config, groups_per_stage[0], num_blocks
            )
            pool_num_blocks_list = plan_pool_num_blocks(
                probe, vllm_config, stage_memory[0]
            )
            if pool_num_blocks_list is None:
                logger.warning(
                    "VLLM_PER_GROUP_KV_POOLS=1 but there is only one device "
                    "group, so the shared pool stays."
                )
            else:
                num_blocks = min(pool_num_blocks_list)
                logger.info(
                    "Per-group KV pools enabled: %s blocks per pool, "
                    "%.1f concurrent requests",
                    pool_num_blocks_list,
                    min(
                        nb / g.max_allocated_blocks_per_request(vllm_config)
                        for g, nb in zip(
                            probe.kv_cache_groups, pool_num_blocks_list
                        )
                    ),
                )

    stage_configs: list[KVCacheConfig] = []
    for layers, groups in zip(stage_layers, groups_per_stage):
        assert sum(len(group.layer_names) for group in groups) == len(layers), (
            "Some layers are not assigned to any group."
        )
        stage_configs.append(
            builder.get_kv_cache_config_from_groups(
                vllm_config, groups, num_blocks, pool_num_blocks_list
            )
        )""",
)


# ==========================================================================
# 6) builder 方法：基类与 Ascend 覆盖都要能接收并转发 per-group 列表
# ==========================================================================
edit(
    "vllm/vllm/v1/core/kv_cache_planning.py",
    "base-builder",
    """    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
        num_blocks: int,
    ) -> KVCacheConfig:
        \"\"\"See `KVCacheConfigBuilder.get_kv_cache_config_from_groups`.\"\"\"
        return get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)""",
    """    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
        num_blocks: int,
        pool_num_blocks_list: list[int] | None = None,
    ) -> KVCacheConfig:
        \"\"\"See `KVCacheConfigBuilder.get_kv_cache_config_from_groups`.\"\"\"
        return get_kv_cache_config_from_groups(
            vllm_config, kv_cache_groups, num_blocks, pool_num_blocks_list
        )""",
)

edit(
    "vllm-ascend/vllm_ascend/core/kv_cache_config_builder.py",
    "ascend-builder",
    """    def get_kv_cache_config_from_groups(self, vllm_config, kv_cache_groups, num_blocks) -> KVCacheConfig:
        if is_qsa_hisparse_enabled(vllm_config):""",
    """    def get_kv_cache_config_from_groups(
        self, vllm_config, kv_cache_groups, num_blocks, pool_num_blocks_list=None
    ) -> KVCacheConfig:
        if pool_num_blocks_list is not None:
            # Private pools need the upstream disjoint-region geometry. The
            # Ascend placements below all assume the shared-pool overlay, so
            # they cannot express per-group regions; delegate to upstream and
            # say so loudly. This module defines no module-level logger, so
            # build one locally instead of touching its imports.
            from vllm.logger import init_logger

            init_logger(__name__).warning(
                "Per-group KV pools active (%s): bypassing the Ascend cache "
                "placements and using upstream disjoint-region geometry. If "
                "this model's layout needs an Ascend placement, turn "
                "VLLM_PER_GROUP_KV_POOLS off.",
                pool_num_blocks_list,
            )
            config = super().get_kv_cache_config_from_groups(
                vllm_config, kv_cache_groups, num_blocks, pool_num_blocks_list
            )
            config.kv_cache_groups = kv_cache_groups
            return _attach_transfer_and_speculation_metadata(vllm_config, config)
        if is_qsa_hisparse_enabled(vllm_config):""",
)


# ==========================================================================
# 7) scheduler 侧的 KVCacheConfig 也要带上池列表
# ==========================================================================
edit(
    "vllm/vllm/v1/core/kv_cache_planning.py",
    "scheduler-config",
    """    scheduler_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=list(global_kv_cache_groups),""",
    """    scheduler_config = KVCacheConfig(
        num_blocks=num_blocks,
        pool_num_blocks_list=pool_num_blocks_list,
        kv_cache_tensors=[],
        kv_cache_groups=list(global_kv_cache_groups),""",
)


def main() -> int:
    failed = []
    for path, tag, old, new in EDITS:
        full = os.path.join(ROOT, path)
        try:
            src = open(full).read()
        except OSError as exc:
            print(f"[{tag}] OPEN-FAILED {path}: {exc}")
            failed.append(tag)
            continue

        # `old` is a prefix of `new` for most edits, so the presence of `old`
        # says nothing about whether the patch is applied. `new` does.
        if REVERT:
            if new not in src:
                print(f"[{tag}] NOT-APPLIED {path}")
                continue
            open(full, "w").write(src.replace(new, old, 1))
            print(f"[{tag}] reverted {path}")
            continue

        if new in src:
            print(f"[{tag}] ALREADY-APPLIED {path}")
            continue
        if old not in src:
            print(f"[{tag}] TARGET-NOT-FOUND {path}")
            failed.append(tag)
            continue
        open(full, "w").write(src.replace(old, new, 1))
        print(f"[{tag}] applied {path}")

    if failed:
        print(f"\nFAILED: {failed}")
        return 1
    print("\nall edits applied" if not REVERT else "\nall edits reverted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
