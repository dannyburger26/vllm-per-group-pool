#!/usr/bin/env python3
"""Apply sfa-dcp-eager.patch to the vllm-ascend tree without git/patch.

Pure-Python unified-diff applier for the SFA/DCP eager patch (7 files,
+303/-28). Idempotent: skips when the target already contains
`can_fuse_dcp_addresses`.

Usage:
    python3 apply_sfa_dcp_patch.py [ROOT]      # ROOT defaults to /vllm-workspace/vllm-ascend
"""
from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PATCH = os.path.join(HERE, "sfa-dcp-eager.patch")
ROOT = sys.argv[1] if len(sys.argv) > 1 else "/vllm-workspace/vllm-ascend"
MARKER = "can_fuse_dcp_addresses"


def parse_patch(text: str):
    """Yield (new_path, hunks) for each file section."""
    files = []
    cur = None
    hunk = None
    for ln in text.splitlines():
        if ln.startswith("diff --git "):
            cur = {"path": None, "hunks": [], "new": False}
            files.append(cur)
            hunk = None
        elif cur is not None and ln.startswith("--- "):
            if ln[4:].strip() == "/dev/null":
                cur["new"] = True
        elif cur is not None and ln.startswith("+++ "):
            p = ln[4:].strip()
            if p != "/dev/null":
                cur["path"] = p[2:] if p.startswith("b/") else p
        elif cur is not None and ln.startswith("@@ "):
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", ln)
            if not m:
                raise SystemExit(f"bad hunk header: {ln}")
            hunk = {
                "old_start": int(m.group(1)),
                "old_len": int(m.group(2) or "1"),
                "new_len": int(m.group(4) or "1"),
                "ops": [],
            }
            cur["hunks"].append(hunk)
        elif hunk is not None and ln[:1] in (" ", "+", "-"):
            hunk["ops"].append((ln[0], ln[1:]))
            _o = sum(1 for op, _ in hunk["ops"] if op in (" ", "-"))
            _n = sum(1 for op, _ in hunk["ops"] if op in (" ", "+"))
            if _o >= hunk["old_len"] and _n >= hunk["new_len"]:
                hunk = None
        elif ln.startswith("\\ No newline"):
            pass
    return files


def apply_hunks(lines, hunks):
    out = []
    pos = 0
    for h in hunks:
        start = max(0, h["old_start"] - 1)
        if start < pos:
            raise ValueError(f"overlapping hunks at {h['old_start']}")
        out.extend(lines[pos:start])
        i = start
        for op, txt in h["ops"]:
            if op == " ":
                if i >= len(lines) or lines[i] != txt:
                    raise ValueError(
                        f"context mismatch at line {i+1}: want {txt!r}, got {lines[i] if i < len(lines) else None!r}"
                    )
                out.append(lines[i])
                i += 1
            elif op == "-":
                if i >= len(lines) or lines[i] != txt:
                    raise ValueError(
                        f"delete mismatch at line {i+1}: want {txt!r}, got {lines[i] if i < len(lines) else None!r}"
                    )
                i += 1
            elif op == "+":
                out.append(txt)
        pos = i
    out.extend(lines[pos:])
    return out


def main() -> int:
    if not os.path.exists(PATCH):
        print(f"MISSING-PATCH {PATCH}")
        return 1
    files = parse_patch(open(PATCH, encoding="utf-8").read())
    files = [f for f in files if f["path"]]
    if len(files) != 7:
        print(f"PATCH-FILE-COUNT {len(files)} (expected 7)")
        return 1
    # idempotency: skip only when every target file already carries the first
    # non-empty line this patch adds to it
    all_done = True
    for f in files:
        full = os.path.join(ROOT, f["path"])
        if not os.path.exists(full):
            all_done = False
            break
        probe = None
        for h in f["hunks"]:
            for op, txt in h["ops"]:
                if op == "+" and txt.strip():
                    probe = txt
                    break
            if probe:
                break
        if probe is None:
            continue
        try:
            if probe not in open(full, encoding="utf-8").read():
                all_done = False
                break
        except OSError:
            all_done = False
            break
    if all_done:
        print("already")
        return 0
    done = 0
    for f in files:
        full = os.path.join(ROOT, f["path"])
        if f["new"]:
            s = "\n".join(apply_hunks([], f["hunks"]))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            open(full, "w", encoding="utf-8").write(s + "\n")
            done += 1
            continue
        if not os.path.exists(full):
            print(f"MISSING-TARGET {full}")
            return 1
        lines = open(full, encoding="utf-8").read().splitlines()
        new_lines = apply_hunks(lines, f["hunks"])
        open(full, "w", encoding="utf-8").write("\n".join(new_lines) + "\n")
        done += 1
    print(f"sfa-dcp patch applied ({done} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
