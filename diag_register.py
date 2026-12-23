#!/usr/bin/env python3
"""Diagnose why DSpark's draft KV is missing from Mooncake registration.

Prints, at WARNING level, the registration walk in
`collect_configured_register_regions`: how many tensor_configs exist, what
`kv_caches` keys are present, how many caches each config resolves, and how
many regions end up registered. P-side logs already show only 4 regions while
the failing `server_addr` sits past the last one, so this pinpoints whether
the draft tensor is absent from `kv_cache_tensors`, missing from `kv_caches`,
or filtered by `numel() == 0`.
"""

from __future__ import annotations

import sys

TARGET = "/vllm-workspace/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/utils.py"

EDITS = [
    (
        "head",
        """    for tensor_config in kv_cache_config.kv_cache_tensors:
        layer_names = get_kv_cache_tensor_layers(tensor_config)""",
        """    logger.warning(
        "REGDIAG tensor_configs=%d kv_caches=%d keys=%s",
        len(kv_cache_config.kv_cache_tensors),
        len(kv_caches),
        sorted(kv_caches.keys()),
    )
    for tensor_config in kv_cache_config.kv_cache_tensors:
        layer_names = get_kv_cache_tensor_layers(tensor_config)""",
    ),
    (
        "resolve",
        """        caches_by_storage: dict[int, list[torch.Tensor]] = {}""",
        """        logger.warning(
            "REGDIAG layers=%d cache_tensors=%d ptrs=%s",
            len(layer_names),
            len(cache_tensors),
            [(c.data_ptr(), c.numel()) for c in cache_tensors],
        )
        caches_by_storage: dict[int, list[torch.Tensor]] = {}""",
    ),
    (
        "tail",
        """    ptrs = [region[0] for region in ranges_by_storage.values()]""",
        """    logger.warning(
        "REGDIAG final regions=%d ranges=%s",
        len(ranges_by_storage),
        sorted(ranges_by_storage.items()),
    )
    ptrs = [region[0] for region in ranges_by_storage.values()]""",
    ),
]

MARKER = "REGDIAG"


def main() -> int:
    src = open(TARGET).read()
    if MARKER in src:
        print("already")
        return 0
    for tag, old, new in EDITS:
        n = src.count(old)
        if n != 1:
            print(f"[{tag}] ANCHOR ({n}) 未应用")
            return 1
        src = src.replace(old, new, 1)
        print(f"[{tag}] applied")
    open(TARGET, "w").write(src)
    print("diag applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
