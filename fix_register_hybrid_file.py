#!/usr/bin/env python3
"""Write HYBDIAG to a file instead of print().

The worker subprocess's stdout does not reach the engine log, so the print()
added by `fix_register_hybrid.py` never showed up. Append to /tmp/hybdiag.log
instead: the file also proves whether `_get_registered_kv_tensor_buffers_hybrid`
runs at all (no file = the hybrid branch is not taken).
"""

from __future__ import annotations

import sys

TARGET = "/vllm-workspace/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py"

OLD = """            print(
                "HYBDIAG views=%d base=0x%x cfg_size=%d actual=%d tail_gap=%d addrs=%s"
                % (
                    len(shared_addrs),
                    base_addr,
                    kv_cache_tensor.size,
                    end_addr - base_addr,
                    (end_addr - base_addr) - kv_cache_tensor.size,
                    [hex(a) for a in shared_addrs],
                ),
                flush=True,
            )"""

NEW = """            with open("/tmp/hybdiag.log", "a") as _hf:
                _hf.write(
                    "HYBDIAG views=%d base=0x%x cfg_size=%d actual=%d tail_gap=%d addrs=%s\\n"
                    % (
                        len(shared_addrs),
                        base_addr,
                        kv_cache_tensor.size,
                        end_addr - base_addr,
                        (end_addr - base_addr) - kv_cache_tensor.size,
                        [hex(a) for a in shared_addrs],
                    )
                )"""

MARKER = 'open("/tmp/hybdiag.log", "a")'


def main() -> int:
    src = open(TARGET).read()
    if MARKER in src:
        print("already")
        return 0
    n = src.count(OLD)
    if n != 1:
        print(f"ANCHOR-NOT-FOUND ({n})")
        return 1
    open(TARGET, "w").write(src.replace(OLD, NEW, 1))
    print("file-version applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
