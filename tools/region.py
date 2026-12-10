"""Writes a generator's output into its region of koi.h, between the
BEGIN GENERATED <name> and END GENERATED <name> markers."""
import os

KOI_H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "koi.h")


def write_region(name, text):
    begin = f"/* ---- BEGIN GENERATED {name}: tools/gen-{name}.py writes this region; do not edit ---- */"
    end = f"/* ---- END GENERATED {name} ---- */"
    s = open(KOI_H).read()
    i, j = s.index(begin) + len(begin), s.index(end)
    s = s[:i] + "\n" + text.strip("\n") + "\n" + s[j:]
    with open(KOI_H, "w") as f:
        f.write(s)
