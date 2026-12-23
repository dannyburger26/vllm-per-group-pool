#!/usr/bin/env python3
"""Register the whole KV backing storage when private pools are on.

`collect_configured_register_regions` bounds the registered RDMA range with
`configured_end = aligned_start + tensor_config.size`. That holds while every
group overlays the same bytes from offset 0, because the views a tensor owns
sit inside the configured span.

With private pools each tensor's `offset` places its views in a disjoint region
of the shared backing, so `tensor_config.size` (the whole backing) no longer
bounds what this tensor owns, and a view can land past `configured_end`. The
peer then fails with

    E19999: Server memory verification failed, memory is not registered

Registering the whole raw storage is conservative but never misses a range.
"""

from __future__ import annotations

import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/vllm-workspace"
TARGET = os.path.join(
    ROOT,
    "vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/utils.py",
)

OLD = """            if configured_end <= storage_end and views_fit_configured_range:
                merge_storage_range(
                    storage_key,
                    aligned_start,
                    configured_end,
                )"""

NEW = """            if getattr(kv_cache_config, "pool_num_blocks_list", None) is not None:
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
                )"""


def main() -> int:
    src = open(TARGET).read()
    n = src.count(OLD)
    if n != 1:
        print(f"锚点出现 {n} 次（应为 1），文件未写入")
        return 1
    open(TARGET, "w").write(src.replace(OLD, NEW, 1))
    print("register-region applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
