#!/usr/bin/env python3
"""Send two consecutive turns of one session strictly one after another.

    python3 session_probe.py http://<ip>:8000/v1/chat/completions [dataset]

If the second turn hits close to the first turn's prompt length, the hit
mechanism is fine and a low replay hit rate comes from timing: at concurrency
the previous turn is still running, so its blocks are allocated rather than
cached. If the second turn only hits ~2048 tokens, the previous turn's blocks
were evicted, which is a capacity problem.

Runs serially, so it is unaffected by in-flight overlap. About 3-5 minutes.
"""

from __future__ import annotations

import json
import sys
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1/chat/completions"
DATASET = sys.argv[2] if len(sys.argv) > 2 else ""

CANDIDATES = [
    DATASET,
    "/hpfs/yfb/datasets/agent_telechat_79dw4_full.jsonl",
    "/hpfs/huawei/lzx/TA-dataset/100/79dw4_input_14-22round_150users_2300.txt",
]


def load_requests(path: str, limit: int = 200) -> list[dict]:
    """Return OpenAI-style request dicts, unwrapping a stringified `payload`."""
    out: list[dict] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            payload = obj.get("payload", obj)
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except json.JSONDecodeError:
                    continue
            if isinstance(payload, dict) and payload.get("messages"):
                out.append(payload)
            if len(out) >= limit:
                break
    return out


def shared_prefix(a: list, b: list) -> int:
    """How many leading messages `b` shares with `a`."""
    n = 0
    for x, y in zip(a, b):
        if x.get("role") != y.get("role") or x.get("content") != y.get("content"):
            break
        n += 1
    return n


def ask(req: dict, tag: str) -> None:
    body = {
        "model": req.get("model", "TeleChat3-285B"),
        "messages": req["messages"],
        "max_tokens": min(int(req.get("max_tokens", 2048) or 2048), 512),
        "temperature": 0,
    }
    if req.get("tools"):
        body["tools"] = req["tools"]
    if req.get("tool_choice"):
        body["tool_choice"] = req["tool_choice"]
    data = json.dumps(body).encode()
    http = urllib.request.Request(
        URL, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        d = json.load(urllib.request.urlopen(http, timeout=1800))
        u = d.get("usage", {})
        hit = u.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        pt = u.get("prompt_tokens", 0)
        pct = hit / pt * 100 if pt else 0.0
        print(f"{tag}  prompt={pt:>7}  hit={hit:>7}  ({pct:5.1f}%)")
    except Exception as exc:  # noqa: BLE001 - probe should never abort
        print(f"{tag}  ERR {exc}")


def main() -> int:
    reqs: list[dict] = []
    path = ""
    for cand in CANDIDATES:
        if cand and __import__("os").path.exists(cand):
            try:
                reqs = load_requests(cand)
            except OSError:
                continue
            if reqs:
                path = cand
                break
    if not reqs:
        print("没找到数据集，指定路径：python3 session_probe.py <url> <dataset>")
        return 1
    print(f"数据集: {path}  读到 {len(reqs)} 条")

    pair = None
    for i in range(len(reqs) - 1):
        n = shared_prefix(reqs[i]["messages"], reqs[i + 1]["messages"])
        if n >= 2 and n < len(reqs[i + 1]["messages"]):
            pair = (i, i + 1, n)
            break
    if pair is None:
        print("没找到同 session 的连续两轮（前缀至少共享 2 条 message）")
        return 1

    i, j, n = pair
    print(f"用第 {i+1} 和 {j+1} 条：第 {j+1} 条共享前 {n} 条 message "
          f"（共 {len(reqs[j]['messages'])} 条）")
    print("串行发送，等前一轮完全结束再发后一轮\n")

    ask(reqs[i], f"第1轮 (idx {i})")
    ask(reqs[j], f"第2轮 (idx {j})")

    print("\n判读：第2轮 hit 接近第1轮 prompt 长度 -> 机制正常，"
          "回放低命中率是并发下的时序重叠；")
    print("      第2轮 hit 只有 ~2048 -> 前一轮的 block 被逐出，是容量问题。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
