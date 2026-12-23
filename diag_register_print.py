#!/usr/bin/env python3
"""Convert the REGDIAG logger.warning calls to print() so they reach the log.

`from vllm.logger import logger` in mooncake/utils.py is not the per-module
logger that vLLM's logging config attaches to, so the WARNING lines never
reach the engine log file. print() goes to stdout, which the vLLM launcher
redirects into the same log file.
"""

from __future__ import annotations

import sys

TARGET = "/vllm-workspace/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/utils.py"

EDITS = [
    (
        "head",
        """    logger.warning(
        "REGDIAG tensor_configs=%d kv_caches=%d keys=%s",
        len(kv_cache_config.kv_cache_tensors),
        len(kv_caches),
        sorted(kv_caches.keys()),
    )""",
        """    print(
        "REGDIAG tensor_configs=%d kv_caches=%d keys=%s"
        % (
            len(kv_cache_config.kv_cache_tensors),
            len(kv_caches),
            sorted(kv_caches.keys()),
        ),
        flush=True,
    )""",
    ),
    (
        "resolve",
        """        logger.warning(
            "REGDIAG layers=%d cache_tensors=%d ptrs=%s",
            len(layer_names),
            len(cache_tensors),
            [(c.data_ptr(), c.numel()) for c in cache_tensors],
        )""",
        """        print(
            "REGDIAG layers=%d cache_tensors=%d ptrs=%s"
            % (
                len(layer_names),
                len(cache_tensors),
                [(c.data_ptr(), c.numel()) for c in cache_tensors],
            ),
            flush=True,
        )""",
    ),
    (
        "tail",
        """    logger.warning(
        "REGDIAG final regions=%d ranges=%s",
        len(ranges_by_storage),
        sorted(ranges_by_storage.items()),
    )""",
        """    print(
        "REGDIAG final regions=%d ranges=%s"
        % (len(ranges_by_storage), sorted(ranges_by_storage.items())),
        flush=True,
    )""",
    ),
]

MARKER = 'print(\n        "REGDIAG tensor_configs'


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
    print("print-version applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
