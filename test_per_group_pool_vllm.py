"""vLLM-level checks for the per-group KV cache pool patch.

Needs a working vLLM import (Python 3.10+, torch), so it runs in the
container rather than on a laptop:

    cd /vllm-workspace/vllm
    python3 -m pytest /path/to/test_per_group_pool_vllm.py -v

The pure-algorithm checks, including the deployment numbers, live in
`test_per_group_pool_standalone.py`, which needs no vLLM. The fixtures here
use a plain `SlidingWindowManager` drafter, so its demand is the un-amortized
SWA reservation; that is enough to exercise the pool logic, which does not
care which manager a group uses.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.core import kv_cache_planning
from vllm.v1.core.kv_cache_utils import (
    get_max_concurrency_for_kv_cache_config,
    plan_pool_num_blocks,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayout,
    KVCacheTensor,
    MLAAttentionSpec,
)
from vllm.utils.math_utils import cdiv

# --- deployment numbers ----------------------------------------------------
POOL_BLOCKS = 2758     # measured num_gpu_blocks
AVAILABLE = int(33.4 * 1024**3)
MAX_MODEL_LEN = 262144
DCP = 16
BLOCK_SIZE = 128
SLIDING_WINDOW = 4096
MAX_IN_FLIGHT_TOKENS = 32768   # max_concurrent_batches(1) * max_num_batched_tokens

MAIN_IDS = cdiv(cdiv(MAX_MODEL_LEN, DCP), BLOCK_SIZE)      # 128
DRAFT_IDS = cdiv(MAX_MODEL_LEN, BLOCK_SIZE)                # 2048


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------
def _vllm_config(dcp: int = DCP, max_model_len: int = MAX_MODEL_LEN):
    """Minimal stand-in for VllmConfig, as the planning tests do.

    `max_in_flight_tokens` is a real `VllmConfig` property
    (`max_concurrent_batches * scheduler_config.max_num_batched_tokens`); the
    SWA manager reads it in `max_allocated_blocks_per_request`, so the stand-in
    must carry it or every demand-dependent test dies with an AttributeError.
    """
    return SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(
            max_model_len=max_model_len,
            hf_text_config=SimpleNamespace(),
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=16,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=dcp,
            world_size=16,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=32, max_num_batched_tokens=MAX_IN_FLIGHT_TOKENS
        ),
        max_in_flight_tokens=MAX_IN_FLIGHT_TOKENS,
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=None,
            kv_cache_layout=KVCacheLayout.BLHNC.name,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
        ),
        speculative_config=None,
    )


def _spec(dcp_sharded: bool) -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        dcp_sharded=dcp_sharded,
    )


def _main_group() -> KVCacheGroup:
    """DCP-sharded full attention: 2048 logical tokens per block id."""
    layer = FullAttentionManager.layer_config(_spec(dcp_sharded=True))
    return KVCacheGroup.from_layers(
        {f"model.layers.{i}.self_attn": layer for i in range(45)}
    )


def _draft_group() -> KVCacheGroup:
    """SWA drafter: no DCP, 128 tokens per block id."""
    layer = SlidingWindowManager.layer_config(
        _spec(dcp_sharded=False), sliding_window=SLIDING_WINDOW
    )
    return KVCacheGroup.from_layers(
        {f"draft.layers.{i}.self_attn": layer for i in range(5)}
    )


def _groups() -> list[KVCacheGroup]:
    return [_main_group(), _draft_group()]


def _config(groups=None, num_blocks=POOL_BLOCKS, pool_list=None) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=num_blocks,
        pool_num_blocks_list=pool_list,
        kv_cache_tensors=[],
        kv_cache_groups=groups if groups is not None else _groups(),
    )


class TestDataclassOrdering:
    """`pool_num_blocks_list` must be keyword-only.

    `kv_cache_tensors` and `kv_cache_groups` follow `num_blocks` without
    defaults, so a defaulted field cannot sit between them. v1 shipped exactly
    that and the module failed to import with
    `TypeError: non-default argument 'kv_cache_tensors' follows default argument`.
    """

    def test_field_is_keyword_only(self):
        import dataclasses

        fields = {f.name: f for f in dataclasses.fields(KVCacheConfig)}
        assert fields["pool_num_blocks_list"].kw_only is True

    def test_positional_construction_still_works(self):
        cfg = KVCacheConfig(POOL_BLOCKS, [], _groups())
        assert cfg.num_blocks == POOL_BLOCKS
        assert cfg.kv_cache_tensors == []
        assert cfg.pool_num_blocks_list is None

    def test_keyword_construction_sets_the_field(self):
        cfg = KVCacheConfig(
            POOL_BLOCKS, [], _groups(), pool_num_blocks_list=[2700, 3500]
        )
        assert cfg.pool_num_blocks_list == [2700, 3500]


# ==========================================================================
# 1) the patch must not break the legacy path
# ==========================================================================
class TestLegacyUnchanged:
    """With `pool_num_blocks_list=None` every helper must behave exactly as
    before the patch. This is the regression guard for the opt-out default."""

    def test_field_defaults_to_none(self):
        assert (
            KVCacheConfig(
                num_blocks=POOL_BLOCKS, kv_cache_tensors=[], kv_cache_groups=[]
            ).pool_num_blocks_list
            is None
        )

    def test_tensor_pool_id_defaults_to_none(self):
        t = KVCacheTensor(size=1, layers=["l"], layer_stride=1, block_stride=1)
        assert t.pool_id is None

    def test_block_pool_ids_all_device_groups_share_pool_0(self):
        assert _config().block_pool_ids == (0, 0)

    def test_pool_num_blocks_pool0_is_num_blocks(self):
        assert _config().pool_num_blocks(0) == POOL_BLOCKS

    def test_num_blocks_per_group_honours_the_pool0_cap(self):
        assert _config().num_blocks_per_group(100) == (100, 100)

    def test_num_blocks_of_falls_back_to_host_resident(self):
        cfg = _config()
        device = KVCacheTensor(size=1, layers=["l"], layer_stride=1, block_stride=1)
        host = KVCacheTensor(
            size=1, layers=["l"], layer_stride=1, block_stride=1, host_resident=True
        )
        assert cfg.num_blocks_of(device) == POOL_BLOCKS
        cfg.hisparse_host_num_blocks = 999
        assert cfg.num_blocks_of(host) == 999

    def test_concurrency_is_the_sum_over_groups(self):
        cfg = _config()
        demand = [
            g.max_allocated_blocks_per_request(_vllm_config())
            for g in cfg.kv_cache_groups
        ]
        got = get_max_concurrency_for_kv_cache_config(_vllm_config(), cfg)
        assert got == pytest.approx(POOL_BLOCKS / sum(demand))

    def test_planner_returns_none_for_a_single_device_group(self):
        cfg = _config(groups=[_main_group()])
        assert plan_pool_num_blocks(cfg, _vllm_config(), AVAILABLE) is None

    def test_num_blocks_per_group_is_still_a_method(self):
        """v1 named the new FIELD `num_blocks_per_group`, which would have
        shadowed this method. v2 uses `pool_num_blocks_list`."""
        cfg = _config()
        assert callable(cfg.num_blocks_per_group)
        assert cfg.num_blocks_per_group(POOL_BLOCKS) == (POOL_BLOCKS, POOL_BLOCKS)

    def test_legacy_tensors_overlay_at_offset_zero(self):
        cfg = kv_cache_planning.get_kv_cache_config_from_groups(
            _vllm_config(), _groups(), POOL_BLOCKS
        )
        assert all(t.offset == 0 for t in cfg.kv_cache_tensors)
        assert cfg.pool_num_blocks_list is None


# ==========================================================================
# 2) private pools
# ==========================================================================
class TestPrivatePools:
    def test_device_groups_take_one_pool_each(self):
        cfg = _config(pool_list=[2700, 3500])
        assert cfg.block_pool_ids == (0, 1)

    def test_host_groups_follow_the_device_pools(self):
        draft = _draft_group()
        draft.host_resident = True
        cfg = _config(groups=[_main_group(), draft], pool_list=[2700])
        assert cfg.block_pool_ids == (0, 1)

    def test_pool_num_blocks_reads_the_list(self):
        cfg = _config(pool_list=[2700, 3500])
        assert cfg.pool_num_blocks(0) == 2700
        assert cfg.pool_num_blocks(1) == 3500

    def test_pool_num_blocks_falls_back_past_the_list(self):
        cfg = _config(pool_list=[2700])
        cfg.hisparse_host_num_blocks = 42
        assert cfg.pool_num_blocks(3) == 42

    def test_num_blocks_per_group_ignores_the_pool0_cap(self):
        cfg = _config(pool_list=[2700, 3500])
        assert cfg.num_blocks_per_group(100) == (2700, 3500)

    def test_num_blocks_of_uses_the_tensor_pool_id(self):
        cfg = _config(pool_list=[2700, 3500])
        t0 = KVCacheTensor(
            size=1, layers=["a"], layer_stride=1, block_stride=1, pool_id=0
        )
        t1 = KVCacheTensor(
            size=1, layers=["b"], layer_stride=1, block_stride=1, pool_id=1
        )
        assert cfg.num_blocks_of(t0) == 2700
        assert cfg.num_blocks_of(t1) == 3500

    def test_concurrency_is_the_tightest_pool(self):
        cfg = _config(pool_list=[2700, 3500])
        demand = [
            g.max_allocated_blocks_per_request(_vllm_config())
            for g in cfg.kv_cache_groups
        ]
        got = get_max_concurrency_for_kv_cache_config(_vllm_config(), cfg)
        assert got == pytest.approx(min(2700 / demand[0], 3500 / demand[1]))

    def test_concurrency_beats_the_shared_pool(self):
        shared = get_max_concurrency_for_kv_cache_config(_vllm_config(), _config())
        counts = plan_pool_num_blocks(_config(), _vllm_config(), AVAILABLE)
        private = get_max_concurrency_for_kv_cache_config(
            _vllm_config(), _config(pool_list=counts)
        )
        assert private > shared, f"{private:.1f} vs {shared:.1f}"


# ==========================================================================
# 3) the planner
# ==========================================================================
class TestPlanner:
    def test_one_pool_per_device_group(self):
        counts = plan_pool_num_blocks(_config(), _vllm_config(), AVAILABLE)
        assert counts is not None and len(counts) == 2

    def test_memory_is_not_oversubscribed(self):
        groups = _groups()
        counts = plan_pool_num_blocks(_config(groups), _vllm_config(), AVAILABLE)
        page = [
            sum(s.page_size_bytes for s in g.kv_cache_specs.values()) for g in groups
        ]
        assert sum(c * p for c, p in zip(counts, page)) <= AVAILABLE

    def test_no_pool_is_starved(self):
        groups = _groups()
        counts = plan_pool_num_blocks(_config(groups), _vllm_config(), AVAILABLE)
        demand = [g.max_allocated_blocks_per_request(_vllm_config()) for g in groups]
        assert min(c / d for c, d in zip(counts, demand)) >= 1.0

    def test_returns_none_without_memory(self):
        assert plan_pool_num_blocks(_config(), _vllm_config(), 0) is None

    def test_demand_follows_max_model_len_dcp_and_block_size(self):
        """Main: ceil(ceil(max_model_len / DCP) / block_size). Draft: the SWA
        window reservation, which must stay well under the full-length cost."""
        groups = _groups()
        demand = [g.max_allocated_blocks_per_request(_vllm_config()) for g in groups]
        assert demand[0] == MAIN_IDS, f"main demand {demand[0]}"
        assert 0 < demand[1] < DRAFT_IDS, (
            f"draft demand {demand[1]} should be the SWA window reservation, "
            f"well under the full-length {DRAFT_IDS}"
        )

    def test_dcp_changes_the_main_demand_only(self):
        groups = _groups()
        with_dcp = [g.max_allocated_blocks_per_request(_vllm_config()) for g in groups]
        without = [g.max_allocated_blocks_per_request(_vllm_config(dcp=1)) for g in groups]
        assert without[0] == DRAFT_IDS, f"main without DCP {without[0]}"
        assert without[0] > with_dcp[0]
        assert without[1] == with_dcp[1], "the draft group is not DCP-sharded"


# ==========================================================================
# 4) tensor geometry
# ==========================================================================
class TestGeometry:
    def _build(self, pool_list=None):
        return kv_cache_planning.get_kv_cache_config_from_groups(
            _vllm_config(), _groups(), POOL_BLOCKS, pool_list
        )

    def test_private_tensors_carry_their_pool_id(self):
        cfg = self._build([2700, 3500])
        assert {t.pool_id for t in cfg.kv_cache_tensors} == {0, 1}

    def test_size_stays_uniform(self):
        """vLLM-Ascend's unified allocator requires one backing size."""
        cfg = self._build([2700, 3500])
        assert len({t.size for t in cfg.kv_cache_tensors}) == 1

    def test_private_regions_do_not_overlap(self):
        cfg = self._build([2700, 3500])
        spans = sorted(
            (t.offset, t.offset + cfg.num_blocks_of(t) * t.block_stride)
            for t in cfg.kv_cache_tensors
        )
        for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
            assert a1 <= b0, f"region [{a0},{a1}) overlaps [{b0},{b1})"

    def test_regions_fit_the_backing_allocation(self):
        cfg = self._build([2700, 3500])
        size = cfg.kv_cache_tensors[0].size
        for t in cfg.kv_cache_tensors:
            end = t.offset + (cfg.num_blocks_of(t) - 1) * t.block_stride
            assert end < size, f"tensor at {t.offset} runs past {size}"

    def test_config_carries_the_pool_list(self):
        assert self._build([2700, 3500]).pool_num_blocks_list == [2700, 3500]

    def test_geometry_matches_the_planner_output(self):
        """The planner's counts must be what the tensors are laid out for."""
        counts = plan_pool_num_blocks(_config(), _vllm_config(), AVAILABLE)
        cfg = self._build(counts)
        assert cfg.pool_num_blocks_list == counts
        for t in cfg.kv_cache_tensors:
            assert cfg.num_blocks_of(t) == counts[t.pool_id]


# ==========================================================================
# 5) opt-in flag
# ==========================================================================
class TestOptIn:
    def test_wiring_is_gated_on_the_env_flag(self):
        src = open(kv_cache_planning.__file__).read()
        assert 'os.environ.get("VLLM_PER_GROUP_KV_POOLS") == "1"' in src

    def test_wiring_guards_pp_and_hisparse(self):
        src = open(kv_cache_planning.__file__).read()
        assert "len(stage_layers) == 1" in src
        assert "hisparse_config is None" in src
        assert "host_resident" in src
