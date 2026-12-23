#!/usr/bin/env python3
"""Per-group pools broke Mooncake's block_size_scale (kernel expansion factor).

`MooncakeAgentMetadataBuilder` computes per-layer

    block_size_scale = tensor_num_blocks // self.num_blocks

where `self.num_blocks = kv_cache_config.num_blocks`. With per-group private
pools `num_blocks` is the *smallest* pool while each group's tensor blocks are
its own pool size, so the ratio stops equalling the kernel expansion factor
(`kv_cache_spec.block_size // kernel_block_size`). For a group whose pool is
larger than the smallest one this yields e.g. 20 instead of 16, then

    kernel_size = block_size // block_size_scale        # 128 // 20 = 6
    assert remote_block_size % kernel_size == 0         # 128 % 6 != 0 -> boom

Fix: resolve each layer's own pool size (`num_blocks_of` via the layer's
`KVCacheTensor`) and use it as the divisor, restoring the true expansion
factor.
"""

from __future__ import annotations

TARGET = (
    "/vllm-workspace/vllm-ascend/vllm_ascend/distributed/kv_transfer/"
    "kv_p2p/mooncake_connector.py"
)
MARKER = "_layer_pool_blocks"

ANCHOR1 = '''        self.num_blocks = self.kv_cache_config.num_blocks
        logger.info("num_blocks: %s", self.num_blocks)
'''

INSERT1 = ANCHOR1 + '''        # Per-group private pools: `num_blocks` is only the smallest pool, so
        # `tensor_num_blocks // self.num_blocks` is not the kernel expansion
        # factor for larger pools. Resolve each layer's own pool size.
        _layer_pool_blocks: dict[str, int] = {}
        if getattr(self.kv_cache_config, "pool_num_blocks_list", None) is not None:
            try:
                from vllm_ascend.utils import get_kv_cache_tensor_layers
            except Exception:
                get_kv_cache_tensor_layers = None
            for _tensor in self.kv_cache_config.kv_cache_tensors:
                _nb = self.kv_cache_config.num_blocks_of(_tensor)
                _lns = (
                    get_kv_cache_tensor_layers(_tensor)
                    if get_kv_cache_tensor_layers is not None
                    else getattr(_tensor, "layers", [])
                )
                for _ln in _lns:
                    _layer_pool_blocks[_ln] = _nb
'''

ANCHOR2 = "                block_size_scale = tensor_num_blocks // self.num_blocks\n"
REPL2 = (
    "                _scale_div = _layer_pool_blocks.get(layer_name, self.num_blocks)\n"
    "                block_size_scale = (tensor_num_blocks // _scale_div) if _scale_div else 1\n"
)


def main() -> int:
    src = open(TARGET).read()
    if MARKER in src:
        print("already")
        return 0
    if src.count(ANCHOR1) != 1:
        print(f"ANCHOR1 count={src.count(ANCHOR1)}")
        return 1
    if src.count(ANCHOR2) != 1:
        print(f"ANCHOR2 count={src.count(ANCHOR2)}")
        return 1
    src = src.replace(ANCHOR1, INSERT1, 1)
    src = src.replace(ANCHOR2, REPL2, 1)
    open(TARGET, "w").write(src)
    print("connector block_size_scale fixed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
