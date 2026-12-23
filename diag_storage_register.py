#!/usr/bin/env python3
"""Diagnose which tensors the P-side register path actually sees.

`mooncake_connector.py` (kv_producer) registers via
`collect_storage_merged_register_regions`, NOT
`collect_configured_register_regions`. Print the kv_caches keys and the merged
ranges so we can see whether the DSpark draft layers are present and whether
their region is produced.
"""

from __future__ import annotations

import sys

TARGET = "/vllm-workspace/vllm-ascend/vllm_ascend/distributed/kv_transfer/utils/utils.py"

EDITS = [
    (
        "head",
        """    for tensor in iter_kv_cache_tensors(kv_caches):""",
        """    print("STGDIAG kv_caches keys=%s" % (sorted(kv_caches.keys()),), flush=True)
    for tensor in iter_kv_cache_tensors(kv_caches):""",
    ),
    (
        "tail",
        """    for ranges in ranges_by_storage.values():""",
        """    print(
        "STGDIAG storages=%d ranges=%s"
        % (
            len(ranges_by_storage),
            {
                k: [(r.start, r.end) for r in v]
                for k, v in ranges_by_storage.items()
            },
        ),
        flush=True,
    )
    for ranges in ranges_by_storage.values():""",
    ),
]

MARKER = "STGDIAG"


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
    print("storage diag applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
