#!/usr/bin/env python3
"""Import `_blocks_per_request_at` where `kv_cache_planning.py` calls it.

`fix_planner.py` adds a call to `_blocks_per_request_at(...)` in
`kv_cache_planning.py`, but the helper is defined in `kv_cache_utils.py` and
the planning module only imports `plan_pool_num_blocks`. Without this import
the engine fails at startup with

    NameError: name '_blocks_per_request_at' is not defined

Idempotent: detects the already-fixed multi-line import.
"""

from __future__ import annotations

import sys

TARGET = "/vllm-workspace/vllm/vllm/v1/core/kv_cache_planning.py"

OLD = "            from vllm.v1.core.kv_cache_utils import plan_pool_num_blocks"

NEW = """            from vllm.v1.core.kv_cache_utils import (
                _blocks_per_request_at,
                plan_pool_num_blocks,
            )"""

MARKER = "_blocks_per_request_at,\n                plan_pool_num_blocks"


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
    print("import fixed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
