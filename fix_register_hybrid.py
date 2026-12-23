#!/usr/bin/env python3
"""Cover the real view span in the hybrid register branch.

`_get_registered_kv_tensor_buffers_hybrid` registers
`[min(view), min(view) + kv_cache_tensor.size)`. With per-group private pools
each group's views sit at a non-zero offset inside one backing, so the config
`size` can under-cover the real span and leave the tail unregistered; the peer
then fails source-address validation with

    Server memory verification failed, memory is not registered,
    server_addr=0x..., buf_len=49152

Register `[min(start), max(start + span))` instead and print the comparison, so
a single restart both diagnoses and fixes.
"""

from __future__ import annotations

import sys

TARGET = "/vllm-workspace/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py"

EDITS = [
    (
        "spans-decl",
        """            shared_addrs: list[int] = []
            for layer_name in get_kv_cache_tensor_layers(kv_cache_tensor):
                for single_kv_cache in self._as_kv_cache_tuple(kv_caches[layer_name]):
                    shared_addrs.append(single_kv_cache.data_ptr())""",
        """            shared_addrs: list[int] = []
            shared_spans: list[int] = []
            for layer_name in get_kv_cache_tensor_layers(kv_cache_tensor):
                for single_kv_cache in self._as_kv_cache_tuple(kv_caches[layer_name]):
                    shared_addrs.append(single_kv_cache.data_ptr())
                    _es = single_kv_cache.element_size()
                    shared_spans.append(
                        _es
                        + sum(
                            (s - 1) * st * _es
                            for s, st in zip(
                                single_kv_cache.shape, single_kv_cache.stride()
                            )
                        )
                    )""",
    ),
    (
        "register-real-span",
        """            if not shared_addrs:
                continue
            base_addr = min(shared_addrs)
            if base_addr % KV_CACHE_BUFFER_ALIGNMENT != 0:
                raise RuntimeError(f"Tensor start addr {base_addr} is not aligned to 2 MiB.")
            ptrs.append(base_addr)
            lengths.append(kv_cache_tensor.size)""",
        """            if not shared_addrs:
                continue
            _ends = [a + sp for a, sp in zip(shared_addrs, shared_spans)]
            base_addr = min(shared_addrs)
            end_addr = max(_ends)
            if base_addr % KV_CACHE_BUFFER_ALIGNMENT != 0:
                raise RuntimeError(f"Tensor start addr {base_addr} is not aligned to 2 MiB.")
            print(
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
            )
            ptrs.append(base_addr)
            # Per-group pools place a group's views at a non-zero offset inside
            # one backing, so `kv_cache_tensor.size` can under-cover the real
            # span and leave the tail unregistered.
            lengths.append(end_addr - base_addr)""",
    ),
]

MARKER = "HYBDIAG views="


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
    print("hybrid register fix applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
