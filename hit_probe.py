#!/usr/bin/env python3
"""Four-request probe: is the main model's prefix-cache hit capped?

    python3 hit_probe.py http://<pnode-master>:8000/v1/chat/completions

1. first send            -> expect 0 hit
2. same prompt again     -> expect ~full hit
3. same prefix, new tail -> expect ~full hit
4. same prefix, different middle -> expect ~prefix-only hit

A hit stuck near one block (2048) means the hit is capped by hash granularity
or alignment; a full hit means the mechanism works and a low replay hit rate
comes from eviction instead.
"""

from __future__ import annotations

import json
import sys
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1/chat/completions"


def ask(text: str, tag: str) -> None:
    body = json.dumps(
        {
            "model": "TeleChat3-285B",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 8,
            "temperature": 0,
        }
    ).encode()
    req = urllib.request.Request(
        URL, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        d = json.load(urllib.request.urlopen(req, timeout=600))
        u = d.get("usage", {})
        hit = u.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        print(f"{tag:32} prompt={u.get('prompt_tokens', 0):>7}  hit={hit:>7}")
    except Exception as exc:  # noqa: BLE001 - probe should never abort
        print(f"{tag:32} ERR {exc}")


def main() -> None:
    filler = "The quick brown fox jumps over the lazy dog. " * 6000
    base = "UNIQUE_PREFIX_ABC123. " + filler
    ask(base, "1. 首次发送（应 0 命中）")
    ask(base, "2. 同一 prompt 重发")
    ask(base + " EXTRA_TAIL_XYZ.", "3. 同前缀 + 新尾巴")
    half = len(filler) // 2
    ask(
        "UNIQUE_PREFIX_ABC123. " + filler[:half] + " DIFFERENT_MIDDLE. " + filler[half:],
        "4. 前缀同、中段不同",
    )


if __name__ == "__main__":
    main()
