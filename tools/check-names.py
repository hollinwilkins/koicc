#!/usr/bin/env python3
"""Fails if a pre-M19 name (CWUA, cwua, cw_, CW_) is left in tracked code,
scripts or docs. The execution report, the research documents and the original abstract are history
and keep the old names, and the plan's M19 section describes the rename."""
import os, re, subprocess, sys

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
old = "cw" + "ua"  # split so this file doesn't match itself
bad = re.compile(rf"(?i:{old})|(?<![A-Za-z0-9])(?:cw_|CW_)|-DCW_")
skip = ("docs/research/", "docs/notes/abstract.md", "docs/planning/execution-report.md", "tools/__pycache__/")

files = subprocess.run(["git", "-C", root, "ls-files"], capture_output=True, text=True, check=True).stdout.split()
found = 0
for f in files:
    if f.startswith(skip):
        continue
    try:
        text = open(os.path.join(root, f), encoding="utf-8").read()
    except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
        continue
    if f == "docs/planning/plan.md":
        text = text.replace("formerly C/WebGPU Unified Architecture, " + old.upper(), "")
        a, b = text.find("### M19: Rename to Koi"), text.find("### M20: Device pointer type")
        if a >= 0 and b > a:
            text = text[:a] + "\n" * text[a:b].count("\n") + text[b:]
    for n, line in enumerate(text.splitlines(), 1):
        if bad.search(line):
            print(f"{f}:{n}: old name: {line.strip()[:120]}")
            found += 1
sys.exit(1 if found else 0)
