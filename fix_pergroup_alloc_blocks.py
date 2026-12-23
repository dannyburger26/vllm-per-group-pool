
#!/usr/bin/env python3
"""Use each group's pool block count when allocating and reshaping KV tensors.

With per-group private pools the scheduler can allocate block ids up to each
pool's size (e.g. 2710 / 4241), but vLLM-Ascend sizes tensors from the global
`kv_cache_config.num_blocks` (2459). A block id >= 2459 computes a source
address past the tensor storage -> never registered with Mooncake/HIXL ->

    Server memory verification failed, memory is not registered

Fix both `_allocate_kv_cache` (sizes) and `_reshape_kv_cache_v2` (view shapes)
to use `kv_cache_config.num_blocks_of(descriptor)` per group.
"""

from __future__ import annotations

TARGET = "/vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/attn_utils.py"
MARKER = "pool_blocks = kv_cache_config.num_blocks_of(kv_cache_tensor)"
LOOP = "    for kv_cache_tensor in kv_cache_config.kv_cache_tensors:\n"
LAYER_LOOP = "    for group, selected_kernel_block_size in _runtime_cache_groups(attn_groups, kernel_block_sizes):\n"


def fix_allocate(src: str) -> tuple[str, int]:
    fi = src.find("def _allocate_kv_cache(")
    if fi < 0:
        raise SystemExit("FUNC-NOT-FOUND _allocate_kv_cache")
    fe = src.find("\ndef _get_cache_attention_groups(", fi)
    func = src[fi:fe]
    li = func.find(LOOP)
    if li < 0:
        raise SystemExit("LOOP-NOT-FOUND in _allocate_kv_cache")
    head = func[: li + len(LOOP)]
    tail = func[li + len(LOOP):]
    n = tail.count("kv_cache_config.num_blocks")
    if n == 0:
        raise SystemExit("NO-REFERENCES in _allocate_kv_cache")
    new_func = head + "        pool_blocks = kv_cache_config.num_blocks_of(kv_cache_tensor)\n" + tail.replace(
        "kv_cache_config.num_blocks", "pool_blocks"
    )
    return src[:fi] + new_func + src[fe:], n


def fix_reshape(src: str) -> tuple[str, int]:
    fi = src.find("def _reshape_kv_cache_v2(")
    if fi < 0:
        raise SystemExit("FUNC-NOT-FOUND _reshape_kv_cache_v2")
    fe = src.find("\n_BUILD_ATTN_METADATA_MODULE", fi)
    func = src[fi:fe]
    anchor = "    layer_kv_cache_spec = _get_layer_kv_cache_specs(kv_cache_config)\n"
    ai = func.find(anchor)
    if ai < 0:
        raise SystemExit("ANCHOR-NOT-FOUND layer_kv_cache_spec")
    # insert layer->pool block map after the specs line
    insert = (
        anchor
        + "    _layer_pool_blocks = {\n"
        + "        _ln: kv_cache_config.num_blocks_of(_d)\n"
        + "        for _d in kv_cache_config.kv_cache_tensors\n"
        + "        for _ln in get_kv_cache_tensor_layers(_d)\n"
        + "    }\n"
    )
    func = func[:ai] + insert + func[ai + len(anchor):]
    li = func.find(LAYER_LOOP)
    if li < 0:
        raise SystemExit("LAYER-LOOP-NOT-FOUND in _reshape_kv_cache_v2")
    head = func[: li + len(LAYER_LOOP)]
    tail = func[li + len(LAYER_LOOP):]
    n = tail.count("kv_cache_config.num_blocks")
    if n == 0:
        raise SystemExit("NO-REFERENCES in _reshape_kv_cache_v2 tail")
    tail = tail.replace(
        "kv_cache_config.num_blocks",
        "_layer_pool_blocks.get(layer_name, kv_cache_config.num_blocks)",
    )
    return src[:fi] + head + tail + src[fe:], n


def main() -> int:
    src = open(TARGET).read()
    if MARKER in src:
        print("already")
        return 0
    src, n1 = fix_allocate(src)
    src, n2 = fix_reshape(src)
    open(TARGET, "w").write(src)
    print(f"allocate replaced {n1}, reshape replaced {n2}; applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
