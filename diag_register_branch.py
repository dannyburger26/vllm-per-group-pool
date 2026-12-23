#!/usr/bin/env python3
"""Log which registration branch is taken and what regions it registers.

Writes to /tmp/regdiag.log (worker stdout does not reach the engine log).
Covers both `_get_registered_kv_tensor_buffers` (the likely path) and the
branch selection itself, so a single restart identifies the real path and the
addresses it covers.
"""

from __future__ import annotations

import sys

TARGET = "/vllm-workspace/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py"

EDITS = [
    (
        "branch",
        """        if has_mamba_group or (self.use_hybrid and not vllm_version_is("0.34.0")):
            # Native group descriptors can put a layer view at an offset from
            # the aligned backing buffer, including hybrid groups without Mamba.
            ptrs, lengths = self._get_registered_kv_tensor_buffers(kv_caches)""",
        """        with open("/tmp/regdiag.log", "a") as _rf:
            _rf.write(
                "REGBRANCH use_hybrid=%s has_mamba=%s is_034=%s groups=%d tensors=%d\\n"
                % (
                    self.use_hybrid,
                    has_mamba_group,
                    vllm_version_is("0.34.0"),
                    len(self.kv_cache_config.kv_cache_groups),
                    len(self.kv_cache_config.kv_cache_tensors),
                )
            )
        if has_mamba_group or (self.use_hybrid and not vllm_version_is("0.34.0")):
            # Native group descriptors can put a layer view at an offset from
            # the aligned backing buffer, including hybrid groups without Mamba.
            with open("/tmp/regdiag.log", "a") as _rf:
                _rf.write("REGPATH chosen=_get_registered_kv_tensor_buffers\\n")
            ptrs, lengths = self._get_registered_kv_tensor_buffers(kv_caches)""",
    ),
    (
        "loop",
        """            if base_addr is None:
                # vLLM #51718 describes all layers in one KVCacheTensor backed
                # by a shared allocation. Ascend's hybrid KV-transfer layout""",
        """            with open("/tmp/regdiag.log", "a") as _rf:
                _rf.write(
                    "REGBUF size=%s base=%s layers=%d tensors=%s\\n"
                    % (
                        kv_cache_tensor.size,
                        hex(base_addr) if base_addr is not None else None,
                        len(get_kv_cache_tensor_layers(kv_cache_tensor)),
                        [
                            (
                                hex(t.data_ptr()),
                                hex(t.untyped_storage().data_ptr()),
                                t.untyped_storage().nbytes(),
                                t.nbytes,
                            )
                            for t in shared_tensors
                        ],
                    )
                )
            if base_addr is None:
                # vLLM #51718 describes all layers in one KVCacheTensor backed
                # by a shared allocation. Ascend's hybrid KV-transfer layout""",
    ),
    (
        "merged",
        """        return self._merge_overlapping_register_regions(ptrs, lengths)""",
        """        _merged = self._merge_overlapping_register_regions(ptrs, lengths)
        with open("/tmp/regdiag.log", "a") as _rf:
            _rf.write(
                "REGBUF_MERGED raw=%s merged=%s\\n"
                % (
                    [(hex(p), l) for p, l in zip(ptrs, lengths)],
                    [(hex(a), b) for a, b in zip(*_merged)],
                )
            )
        return _merged""",
    ),
]

MARKER = "REGBRANCH use_hybrid="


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
    print("branch diag applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
