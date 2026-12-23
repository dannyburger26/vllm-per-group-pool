# Per-group KV cache pools (v2)

给每个 KV cache group 独立的 block 池，把并发公式从「各 group 求和」改成「按 pool 取 min」。

**收益**：同样 33.4 GiB/卡下，并发 **36.8 → 82.9 请求/引擎（2.25×）**，2 引擎 74 → 166；留给 prefix cache 的空间从 4.8 个请求涨到 50.9 个（**10.6×**）。

## v1 → v2 修了两个真问题

| 问题 | v1 的做法 | v2 |
|---|---|---|
| **名字冲突** | 给 `KVCacheConfig` 加了字段 `num_blocks_per_group` —— 但这个类**已有同名方法** `num_blocks_per_group(pool0_num_blocks)`，dataclass 字段会 shadow 方法，worker 的 `block_table` 直接崩 | 字段改名 `pool_num_blocks_list` |
| **另起一套池概念** | 自己发明 per-group 池，没复用 vLLM 现有多池 API | 扩展 `block_pool_ids` / `pool_num_blocks` / `num_blocks_of`，**worker 侧零改动** |

## 为什么 v2 能做到 worker 零改动

现有多池设施的文档已经写明要的语义：

```python
@cached_property
def block_pool_ids(self) -> tuple[int, ...]:
    """Block pool each cache group indexes; pool 0 holds `num_blocks`.
    Block IDs are unique within a pool, not across pools."""
```

而 worker 侧**已经在按 group 解析池**：

| 位置 | 现状 |
|---|---|
| `block_table.py` | `max_num_blocks_per_group` 按 group 定尺寸 |
| `model_runner.py:2106` | `kv_cache_config.num_blocks_per_group(num_blocks)` |
| `warmup.py:_WarmupBlockIds` | `num_reqs_fitting` **已经是对各池取 min** |
| vLLM-Ascend `create_kv_cache_runtime_views` | `start = descriptor.offset + layer_index * descriptor.layer_stride`，并带越界检查 |

所以只要让 `block_pool_ids` 给每个 device group 一个池、`pool_num_blocks` 能查到对应大小、`KVCacheTensor` 带上 `pool_id`，**这四处自动就对了**。

## 问题

vLLM 的混合 KV cache：所有 device group 从**同一个 free list** 取 id，所以一个请求消耗的 id 数是各 group 之和：

```python
max_concurrency = num_blocks / sum_g(blocks_per_request_g)
```

TeleChat3-285B + DSpark 实测（66k prompt）：

| group | 每请求 id | 一个 id 覆盖 | 每 id 字节 |
|---|---|---|---|
| 主模型（FullAttention，DCP16） | 33 | 2048 逻辑 token | ~12.03 MiB |
| 草稿（SlidingWindow，**SWA 不支持 DCP**） | 42 | 128 token | ~0.37 MiB |
| 合计 | 75 | | **12.40 MiB** |

**草稿用 ~4% 的字节占了 56% 的 id 名额** → 主模型数组 56% 分配了但用不上 → 池被在飞请求占满 87%，留给 prefix cache 只剩 13%（约 4.8 个请求）→ 上一轮 KV 被逐出，长前缀命中罕见。

## 改动清单（vLLM core，4 文件 16 处）

| 文件 | tag | 改动 |
|---|---|---|
| `kv_cache_interface.py` | `tensor-pool-id` | `KVCacheTensor.pool_id: int \| None`（`None` 回退到 `int(host_resident)`，向后兼容） |
| | `config-field` | `KVCacheConfig.pool_num_blocks_list` |
| | `block-pool-ids` | device group 各占一个池；host group 排在后面 |
| | `pool-num-blocks` | 查列表，超出范围回退旧逻辑 |
| | `num-blocks-per-group` | 私有池时忽略 `pool0` 上限 |
| | `num-blocks-of` | 用 `tensor.pool_id` |
| `kv_cache_utils.py` | `planner` | `plan_pool_num_blocks()` |
| | `concurrency` | 按池取 min |
| `kv_cache_coordinator.py` | `pool-create` | 每个 pool id 一个 `BlockPool` |
| | `new-step` | 遍历所有池 |
| `kv_cache_planning.py` | `import-os` | 补 `import os` |
| | `geom-signature` | 增加 `pool_num_blocks_list` 参数 |
| | `geom-body` | 每池独立不重叠 region（不再 overlay） |
| | `geom-loop` | stride 按各池自己的 block 数；tensor 带 `pool_id` |
| | `geom-return` | 透传 `pool_num_blocks_list` |
| | `wire` | `VLLM_PER_GROUP_KV_POOLS=1` 启用（guard：单 stage、无 PP、无 HiSparse、无 host group） |

**关键几何决定**：`size` 保持统一（vLLM-Ascend 的 `unified_allocate_kv_cache` 断言 `len({t.size}) == 1`），每个池通过 `offset` 拿不重叠 region —— Ascend 侧不需要改。

## 测试

| 文件 | 依赖 | 项数 | 在哪跑 |
|---|---|---|---|
| `test_per_group_pool_standalone.py` | 无（纯 Python） | 30 | 本地 / 容器 |
| `test_per_group_pool_vllm.py` | vLLM + torch | 32 | 容器 |

```bash
# 本地（不需要 vLLM）
python3 test_per_group_pool_standalone.py

# 容器里
cd /vllm-workspace/vllm && python3 -m pytest /path/to/test_per_group_pool_vllm.py -v
```

standalone 覆盖：池 id 分配、池大小、内存划分、region 几何、共享池浪费、prefix cache 余量、草稿 page 占比敏感性（1%~10%）、边界（单 group / 无内存 / 零 page / 恰好一个并发单位）、草稿窗口 2048。

vLLM 层覆盖（5 组）：
- `TestLegacyUnchanged`（9 项）—— **回归护栏**：`pool_num_blocks_list=None` 时每个 helper 都必须与打补丁前一致，含 `num_blocks_per_group` 仍是可调用方法
- `TestPrivatePools`（8 项）—— 池 id / 池大小 / `num_blocks_of` / 并发取 min
- `TestPlanner`（6 项）—— 一池一 group、不超分、不饿死、demand 公式
- `TestGeometry`（6 项）—— `pool_id` 正确、`size` 统一、region 不重叠、不越界、与 planner 输出一致
- `TestOptIn`（2 项）—— 环境变量与 guard 存在

## 已验证 / 未验证

| 项 | 状态 |
|---|---|
| 16 处锚点唯一匹配 | ✅ |
| 应用后语法编译 | ✅ |
| 幂等（重复应用全部 ALREADY-APPLIED） | ✅ |
| 回滚后 4 文件字节一致 | ✅ |
| standalone 30 项 | ✅ 全过 |
| vLLM 层 32 项 | ⬜ **需在容器跑**（本地 Python 3.9 无 torch，vLLM 0.35 需 3.10+） |
| NPU 端到端 | ⬜ 未跑 |

## 风险

| 风险 | 说明 |
|---|---|
| **Ascend view 的 offset 语义** | `create_kv_cache_runtime_views` 已按 `offset` 切并带越界检查，但**私有池下 offset 首次非零** —— 上线前先在容器跑 `TestGeometry` + 一次真实启动确认 |
| **KV connector**（Mooncake / NIXL） | 按 `num_blocks` 传几何，未覆盖；P/D 分离场景需单独验证 |
| **未在 NPU 上验证** | 基于代码阅读 + 静态测试 |
| **prefix cache 跨池** | 各池独立 LRU，跨 group 的同一次命中不再共享 id；coordinator 已按 `manager.block_pool` 走，本 patch 未改这部分 |

## 完整最终补丁集（2026-12-23 现状，容器里生效的全部改动）

### 功能补丁（必须，按顺序）

| # | 补丁 / 脚本 | 目标 | 作用 |
|---|---|---|---|
| 1 | `apply_sfa_dcp_patch.py`（纯 Python，不依赖 git/patch，幂等；源件 `sfa-dcp-eager.patch`） | vllm-ascend 7 文件 | **SFA/DCP 图外融合**（`DSpark-SFA-DCP-eager.patch`）：DCP 地址元数据单 kernel + RoPE 直写。开关 `VLLM_ASCEND_FUSE_SFA_DCP_METADATA=1`（默认关）|
| 2 | `apply_per_group_pool.py` | vllm 4 文件 + vllm-ascend 2 文件 | per-group 私有池（核心） |
| 3 | `fix_connector.py` | `mooncake/base_worker.py` | 按每层池大小算几何（修 `num_tensor_blocks % num_blocks`） |
| 4 | `fix_planner.py` + `fix_planner_import.py` | `kv_cache_utils.py` / `kv_cache_planning.py` | `target_prompt_len` 定池 + `_blocks_per_request_at` import |
| 5 | `fix_register_all.py` + `fix_register_all_v3.py` | `mooncake/utils.py` | 注册整个 storage backing（单/多 storage） |
| 6 | `fix_pergroup_alloc_blocks.py` | `attn_utils.py` | `_allocate_kv_cache` / `_reshape_kv_cache_v2` 用组池块数（修 17 条空响应） |
| 7 | `fix_connector_block_scale.py` | `mooncake_connector.py` | `block_size_scale` 用组池块数当分母（修 `kernel_size(6)` 断言崩溃） |
| 8 | `fix_pool_demand_scale.py` | `kv_cache_utils.py` | `VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE` 调池配比 |

### 环境变量 / 启动参数

```bash
VLLM_PER_GROUP_KV_POOLS=1
VLLM_PER_GROUP_KV_POOLS_PROMPT_LEN=65536
VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE=0.5        # 0.5：主池 2459→2589；draft 池 7863→4140
VLLM_ASCEND_FUSE_SFA_DCP_METADATA=1             # SFA/DCP 融合开关（不开则行为如常）
--kv-cache-memory=36852786688                   # 34.32 GiB（替换 --gpu-memory-utilization 0.95）
```

### 诊断（非必须，出问题再打；不影响功能）

`diag_register.py` / `diag_register_print.py` / `diag_storage_register.py` / `diag_register_branch.py`（写 `/tmp/regdiag.log`）；`fix_register_hybrid.py` / `fix_register_hybrid_file.py`（实验，已弃：P 侧不走 `_hybrid` 分支）。

### 分析脚本（不改源码）

`cmp_hits.py` / `cmp_per_req.py`（按请求号对齐）/ `cmp_ttft.py`（TTFT 对照）。

## 应用

```bash
python3 apply_per_group_pool.py /vllm-workspace/vllm
python3 apply_per_group_pool.py /vllm-workspace/vllm --revert
```

SFA/DCP 应用（容器重建后）：`python3 /hpfs/huawei/yfb/dspark-eval-scripts/pgp/apply_sfa_dcp_patch.py`（默认根 `/vllm-workspace/vllm-ascend`；幂等，已打则打印 `already`）。本地已逐字节比对：7/7 文件与合并提交 `8872b9c5c` 一致；`sfa-dcp-eager.patch` 是 `patches/container-merged-20261222/vllm-ascend/0001-*.patch` 的副本。

## 启用

```bash
export VLLM_PER_GROUP_KV_POOLS=1
```

未设置时行为与上游字节一致。启动日志：

```
Per-group KV pools enabled: [2735, 3501] blocks per pool, 82.9 concurrent requests
```

## 相关

- [vLLM RFC #64401](https://github.com/vllm-project/vllm/issues/64401)「Large-page KV cache allocator」—— 上游等价方向。状态 draft，两个 PR 都没发，Mooncake connector 在 PR2。
- [PR #50169](https://github.com/vllm-project/vllm/pull/50169) commit 3 —— 摊销 in-flight（我们已 backport，102 → 42 id）
- 根因分析全文：`data-summary/dspark-draft-kv-blockid-根因分析.md`
