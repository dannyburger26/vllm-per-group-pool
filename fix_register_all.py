#!/usr/bin/env python3
"""Register the full raw KV storage extent, not the size-bounded sub-range.

`collect_configured_register_regions` registers only
`[aligned_start, aligned_start + tensor_config.size)` when every view of one
group fits inside it. That sub-range can be too small for a multi-group model:
the DSpark draft group's blocks live past the target group's `configured_end`,
so the peer's local address validation fails on the receive side with

    E19999: Client memory verification failed, memory is not registered,
            client_addr=0x..., buf_len=...

and the request surfaces as HTTP 200 with zero output tokens.

Registering `[storage_key, storage_end)` covers the whole raw backing; RDTE
over-registration is harmless while a missed range fails the read. The `else`
branch below already registers the full extent when views do not fit, so this
only widens the conservative sub-range path. Unlike `fix_register.py`, no
`pool_num_blocks_list` gate is required, so shared-pool DSpark is covered too.
"""

from __future__ import annotations

import sys

TARGET = (
    "/vllm-workspace/vllm-ascend/vllm_ascend/distributed/kv_transfer/"
    "kv_p2p/mooncake/utils.py"
)

OLD = """            if configured_end <= storage_end and views_fit_configured_range:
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
