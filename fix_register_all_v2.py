#!/usr/bin/env python3
"""Downgrade the private-pool-gated register fix to an unconditional one.

An earlier `fix_register.py` gated the full-storage registration behind
`pool_num_blocks_list`, so the shared-pool DSpark case still registered only
the `tensor_config.size`-bounded sub-range and its draft-group blocks failed
the peer's local address validation ("Client memory verification failed,
memory is not registered"). Register the whole raw storage unconditionally.
"""

from __future__ import annotations

import sys

TARGET = (
    "/vllm-workspace/vllm-ascend/vllm_ascend/distributed/kv_transfer/"
    "kv_p2p/mooncake/utils.py"
)

OLD = """            if getattr(kv_cache_config, "pool_num_blocks_list", None) is not None:
                # Private pools: each tensor's `offset` puts its views in a
                # disjoint region of the shared backing, so `tensor_config.size`
                # (the whole backing) no longer bounds the views this tensor
                # owns, and a view can sit past `configured_end`. Register the
                # whole raw storage instead -- over-registering is harmless,
                # while a missed range fails the transfer with
                # "memory is not registered".
                merge_storage_range(storage_key, storage_key, storage_end)
            elif configured_end <= storage_end and views_fit_configured_range:
                merge_storage_range(
                    storage_key,
                    aligned_start,
                    configured_end,
                )
            else:
                # Cache types that allocate components independently do not
                # expose the standardized shared backing. Register the actual
                # allocation range instead.
                register_start = min(cache.data_ptr() for cache in storage_caches)
                if storage_end <= register_start:
                    raise ValueError(f"Invalid KV cache storage range: start={register_start}, end={storage_end}.")
                merge_storage_range(storage_key, register_start, storage_end)"""

NEW = """            # Register the full raw storage extent rather than the
            # `tensor_config.size`-bounded sub-range. A multi-group model
            # (DSpark target + draft) can place one group's blocks past
            # `configured_end`, failing the peer's local address validation
            # ("Client memory verification failed, memory is not registered").
            # Over-registering is harmless; a missed range fails the read.
            merge_storage_range(storage_key, storage_key, storage_end)"""

MARKER = "Register the full raw storage extent rather than the"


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
    print("register-all applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
