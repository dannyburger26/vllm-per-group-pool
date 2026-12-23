#!/usr/bin/env python3
"""Register the full backing for every storage in the multi-storage branch.

`fix_register_all` made the single-storage branch register
`[storage_key, storage_end)`. The multi-storage branch still bounds its range
from `min(cache.data_ptr())`; with private pools a view sits at a non-zero
`offset`, so the min view pointer is past the backing base and the registered
range leaves the backing head uncovered. The peer then fails source-address
validation with

    Server memory verification failed, memory is not registered,
    server_addr=0x..., buf_len=49152

Register `[storage_key, storage_key + nbytes)` per storage instead.
"""

from __future__ import annotations

import sys

TARGET = (
    "/vllm-workspace/vllm-ascend/vllm_ascend/distributed/kv_transfer/"
    "kv_p2p/mooncake/utils.py"
)

OLD = """            for storage_key, storage_caches in caches_by_storage.items():
                register_start = min(cache.data_ptr() for cache in storage_caches)
                register_end = max(storage_key + _get_storage_nbytes(cache) for cache in storage_caches)
                if register_end <= register_start:
                    raise ValueError(f"Invalid KV cache storage range: start={register_start}, end={register_end}.")
                merge_storage_range(storage_key, register_start, register_end)"""

NEW = """            for storage_key, storage_caches in caches_by_storage.items():
                # Register the whole raw storage backing. With private pools a
                # view lives at a non-zero offset, so bounding from the min
                # view pointer can leave the backing head unregistered and
                # fail the peer's source-address validation ("Server memory
                # verification failed, memory is not registered").
                register_end = max(storage_key + _get_storage_nbytes(cache) for cache in storage_caches)
                if register_end <= storage_key:
                    raise ValueError(f"Invalid KV cache storage range: start={storage_key}, end={register_end}.")
                merge_storage_range(storage_key, storage_key, register_end)"""

MARKER = "Register the whole raw storage backing. With private pools a"


def main() -> int:
    src = open(TARGET).read()
    if MARKER in src:
        print("already")
        return 0
    n = src.count(OLD)
    if n != 1:
        print(f"ANCHOR-NOT-FOUND (出现 {n} 次)")
        return 1
    open(TARGET, "w").write(src.replace(OLD, NEW, 1))
    print("multi-storage register-all applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
