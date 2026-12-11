#!/usr/bin/env python3
"""Fails if a pre-M19 name (CWUA, cwua, cw_, CW_), or a WebGPU-specific name
from before M22 (koi_draw, koi_texture, ... now koiw_), is left in tracked code,
scripts or docs. The execution report, the research documents and the original abstract are history
and keep the old names, and the plan's M19 section describes the rename."""
import os, re, subprocess, sys

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
old = "cwua"
bad = re.compile(rf"(?i:{old})|(?<![A-Za-z0-9])(?:cw_|CW_)|-DCW_")
# Renamed to koiw_ in M22; a name may follow an escape such as \\n in test sources.
m22 = ("koi_context_create|koi_context_get_device|koi_get_buffer|koi_set_command_encoder|koi_get_command_encoder|koi_set_render_pass|koi_get_render_pass|koi_render_targets|koi_draw|koi_draw_prepare|koi_draw_depth_only|koi_draw_config|koi_color_attachment|koi_depth_stencil_attachment|koi_viewport|koi_scissor|koi_texture_clear|koi_clear_depth|koi_blend_alpha|koi_blend_additive|koi_blend_premultiplied|koi_texture|koi_texture_create|koi_texture_view|koi_texture_view_desc|koi_texture_destroy|koi_texture_desc|koi_texture_region|koi_texture_write|koi_texture_read|koi_sampler_create|koi_memcpy_to_texture|koi_memcpy_from_texture|koi_wgsl|koi_wgsl_file|koi_binding|KOI_COLOR_WRITE_NONE|KOI_MAX_COLOR_ATTACHMENTS")
bad_m22 = re.compile(rf"(?:(?<![A-Za-z0-9_])|(?<=\\[ntr]))(?:{m22})(?![A-Za-z0-9_])")
skip = ("docs/research/", "docs/notes/abstract.md", "docs/planning/execution-report.md", "tools/__pycache__/",
        "tools/check-names.py")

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
        if bad.search(line) or bad_m22.search(line):
            print(f"{f}:{n}: old name: {line.strip()[:120]}")
            found += 1
sys.exit(1 if found else 0)
