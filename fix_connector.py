#!/usr/bin/env python3
"""Make the Mooncake connector per-pool aware.

With private pools each layer's tensor is sized by its own pool, which can be
larger than the global `num_blocks` (the smallest pool). `base_worker.py`
derives geometry from the global value, so `_get_shared_page_metadata` bails
out (`num_tensor_blocks % self.num_blocks != 0`) and the connector falls back
to the per-component path -- a different metadata shape than the shared-pool
case, which the peer interprets differently.

This patch resolves the per-layer pool size from `kv_cache_config` and uses it
wherever the global value was assumed.
"""

from __future__ import annotations

import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/vllm-workspace"
TARGET = os.path.join(
    ROOT,
    "vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py",
)

EDITS: list[tuple[str, str, str]] = [
    # 1) build the layer -> pool size map next to the global num_blocks
    (
        "pool-map",
        "        self.num_blocks = self.kv_cache_config.num_blocks",
        """        self.num_blocks = self.kv_cache_config.num_blocks
        # Private pools: a layer's tensor is sized by its own pool, which can
        # exceed the global `num_blocks` (the smallest pool). Resolve it per
        # layer so the geometry below is not derived from the global minimum.
        self._layer_pool_blocks: dict[str, int] = {}
        for _tensor in self.kv_cache_config.kv_cache_tensors:
            _blocks = self.kv_cache_config.num_blocks_of(_tensor)
            for _layer in _tensor.layers:
                self._layer_pool_blocks[_layer] = _blocks""",
    ),
    # 2) _get_shared_page_metadata takes the pool size
    (
        "shared-page-sig",
        """    def _get_shared_page_metadata(
        self,
        caches: tuple[torch.Tensor, ...],
    ) -> tuple[int, int, int, tuple[int, ...], int] | None:""",
        """    def _get_shared_page_metadata(
        self,
        caches: tuple[torch.Tensor, ...],
        pool_blocks: int | None = None,
    ) -> tuple[int, int, int, tuple[int, ...], int] | None:""",
    ),
    # 3) ... and uses it instead of the global value
    (
        "shared-page-check",
        "        if num_tensor_blocks <= 0 or page_stride <= 0 or num_tensor_blocks % self.num_blocks:",
        """        _pool_blocks = pool_blocks if pool_blocks else self.num_blocks
        if num_tensor_blocks <= 0 or page_stride <= 0 or num_tensor_blocks % _pool_blocks:""",
    ),
    (
        "shared-page-scale",
        "            num_tensor_blocks // self.num_blocks,",
        "            num_tensor_blocks // _pool_blocks,",
    ),
    # 4) the call site passes the layer's pool size
    (
        "shared-page-call",
        """                shared_page_metadata = (
                    self._get_shared_page_metadata(caches)""",
        """                shared_page_metadata = (
                    self._get_shared_page_metadata(
                        caches, self._layer_pool_blocks.get(layer_name)
                    )""",
    ),
    # 5) the per-component fallback scale
    (
        "component-scale",
        "                        block_size_scales.append(tensor_num_blocks // self.num_blocks)",
        """                        _pool_blocks = self._layer_pool_blocks.get(
                            layer_name, self.num_blocks
                        )
                        block_size_scales.append(tensor_num_blocks // _pool_blocks)""",
    ),
]


def main() -> int:
    src = open(TARGET).read()
    failed = []
    for tag, old, new in EDITS:
        n = src.count(old)
        if n != 1:
            print(f"[{tag}] 出现 {n} 次（应为 1）")
            failed.append(tag)
            continue
        src = src.replace(old, new, 1)
        print(f"[{tag}] applied")
    if failed:
        print(f"\n未应用: {failed}（文件未写入）")
        return 1
    open(TARGET, "w").write(src)
    print("\nall connector edits applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
