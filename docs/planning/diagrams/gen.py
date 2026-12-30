#!/usr/bin/env python3
"""Generates the plan's SVG diagrams. Run: python3 docs/planning/diagrams/gen.py"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "DejaVu Sans, Helvetica, Arial, sans-serif"
COL = {
    "tool": ("#e8f0fe", "#3b6fd8"),   # build-time tools
    "file": ("#f4f4f4", "#888888"),   # files / artifacts
    "rt": ("#e7f6ec", "#2e8b57"),     # runtime
    "ext": ("#fff4e0", "#d08a1a"),    # external (Dawn, browser, user)
    "ms": ("#eef0ff", "#5560c8"),     # milestone
    "later": ("#f6f6f6", "#9a9a9a"),
}


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []
        self.boxes = {}

    def box(self, key, x, y, w, h, lines, kind="tool", bold_first=True, dashed=False):
        fill, stroke = COL[kind]
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.6"{dash}/>')
        n = len(lines)
        lh = 17
        y0 = y + h / 2 - (n - 1) * lh / 2 + 5
        for i, t in enumerate(lines):
            weight = "bold" if (i == 0 and bold_first) else "normal"
            size = 14 if i == 0 else 12
            color = "#1d1d1d" if i == 0 else "#444"
            self.parts.append(
                f'<text x="{x + w / 2}" y="{y0 + i * lh}" font-family="{FONT}" font-size="{size}" '
                f'font-weight="{weight}" fill="{color}" text-anchor="middle">{esc(t)}</text>')
        self.boxes[key] = (x, y, w, h)

    def anchor(self, key, side):
        x, y, w, h = self.boxes[key]
        return {"l": (x, y + h / 2), "r": (x + w, y + h / 2), "t": (x + w / 2, y), "b": (x + w / 2, y + h)}[side]

    def arrow(self, a, sa, b, sb, label=None, via=None, dashed=False, lx=0, ly=-6):
        p1, p2 = self.anchor(a, sa), self.anchor(b, sb)
        pts = [p1] + (via or []) + [p2]
        d = "M " + " L ".join(f"{px} {py}" for px, py in pts)
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="#555" stroke-width="1.5" marker-end="url(#ah)"{dash}/>')
        if label:
            (ax, ay), (bx, by) = pts[-2], pts[-1]
            mx, my = (ax + bx) / 2 + lx, (ay + by) / 2 + ly
            self.parts.append(
                f'<text x="{mx}" y="{my}" font-family="{FONT}" font-size="11.5" fill="#333" text-anchor="middle">{esc(label)}</text>')

    def line(self, pts, label=None, dashed=False, lx=0, ly=-6):
        d = "M " + " L ".join(f"{px} {py}" for px, py in pts)
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="#555" stroke-width="1.5" marker-end="url(#ah)"{dash}/>')
        if label:
            (ax, ay), (bx, by) = pts[-2], pts[-1]
            self.parts.append(
                f'<text x="{(ax + bx) / 2 + lx}" y="{(ay + by) / 2 + ly}" font-family="{FONT}" font-size="11.5" fill="#333" text-anchor="middle">{esc(label)}</text>')

    def text(self, x, y, t, size=12, anchor="start", color="#444", bold=False):
        w = "bold" if bold else "normal"
        self.parts.append(
            f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{w}" fill="{color}" text-anchor="{anchor}">{esc(t)}</text>')

    def group(self, x, y, w, h, label):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="none" stroke="#b5b5b5" stroke-width="1.2" stroke-dasharray="4 4"/>')
        self.text(x + 10, y + 18, label, size=12, color="#666", bold=True)

    def save(self, name):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">\n'
               '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
               '<path d="M 0 0 L 10 5 L 0 10 z" fill="#555"/></marker></defs>\n'
               f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n' + "\n".join(self.parts) + "\n</svg>\n")
        with open(os.path.join(HERE, name), "w") as f:
            f.write(svg)


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------- 1. phases
ms = [("m1", "M1", "Toolchain"), ("m2", "M2", "Runtime core"), ("m3", "M3", "wasm parity"),
      ("m4", "M4", "Device language"), ("m5", "M5", "Pointers, bytes,", "atomics"),
      ("m6", "M6", "Math library"), ("m7", "M7", "Graphics"), ("m8", "M8", "Browser validation"),
      ("m9", "M9", "Fixes"), ("m10", "M10", "void * arena"), ("m11", "M11", "CPU runtime"),
      ("m12", "M12", "Device printf,", "assert"), ("m13", "M13", "Link-time checks"), ("m14", "M14", "Inline WGSL"),
      ("m15", "M15", "SIMD vectors"), ("m16", "M16", "Single header"),
      ("m17", "M17", "Raw WebGPU", "textures"), ("m18", "M18", "Thread encoders"),
      ("m19", "M19", "Rename to Koi"), ("m20", "M20", "Device pointer", "type"),
      ("m21", "M21", "macOS"), ("m22", "M22", "Native WebGPU", "features"),
      ("m23", "M23", "Vulkan backend"), ("m24", "M24", "Metal backend"),
      ("m25", "M25", "OpenGL ES 2.0", "backend"), ("m26", "M26", "Unified API"),
      ("m27", "M27", "Optional WebGPU"), ("m28", "M28", "Builds without", "koicc"),
      ("m29", "M29", "Runtime shader", "hooks"), ("m30", "M30", "OpenGL ES 3.0,", "WebGL 2"),
      ("m31", "M31", "Direct3D 12", "backend"), ("m32", "M32", "Direct3D 11", "backend"),
      ("m33", "M33", "Release + docs")]
s = Svg(980, 30 + (len(ms) + 3) // 4 * 120)  # one 120-pixel row per four milestones
for i, m in enumerate(ms):
    row, col = divmod(i, 4)
    x = 30 + col * 240
    y = 30 + row * 120
    s.box(m[0], x, y, 190, 70, [m[1]] + list(m[2:]), kind="ms")
for i in range(len(ms) - 1):
    if i % 4 == 3:  # wrap to the next row
        y = 30 + (i // 4) * 120 + 85
        s.arrow(ms[i][0], "b", ms[i + 1][0], "t", via=[(835, y), (125, y)])
    else:
        s.arrow(ms[i][0], "r", ms[i + 1][0], "l")
s.save("phases.svg")

# ---------------------------------------------------------------- 2. compile + link pipeline
s = Svg(1000, 420)
s.text(20, 24, "koicc -c foo.c -o foo.o", size=13, bold=True, color="#333")
s.box("src", 20, 160, 120, 60, ["foo.c", "+ koi.h"], kind="file")
s.box("dev", 200, 60, 230, 70, ["Device pass", "clang 21 + koi plugin"], kind="tool")
s.box("host", 200, 250, 230, 70, ["Host pass", "user's cc (gcc/clang/emcc)"], kind="tool")
s.box("stubc", 480, 60, 150, 70, ["foo.stub.c", "WGSL + stubs"], kind="file")
s.box("stubo", 680, 60, 130, 70, ["stub.o"], kind="file")
s.box("hosto", 680, 250, 130, 70, ["host.o"], kind="file")
s.box("merge", 850, 155, 140, 70, ["Merge", "cc -r → foo.o"], kind="tool")
s.box("diag", 200, 150, 230, 44, ["errors with C locations"], kind="file", bold_first=False)
s.arrow("src", "t", "dev", "l", via=[(80, 95)])
s.arrow("src", "b", "host", "l", via=[(80, 285)])
s.arrow("dev", "b", "diag", "t", dashed=True)
s.arrow("dev", "r", "stubc", "l")
s.arrow("stubc", "r", "stubo", "l", label="host cc")
s.arrow("host", "r", "hosto", "l")
s.arrow("stubo", "r", "merge", "t", via=[(920, 95)])
s.arrow("hosto", "r", "merge", "b", via=[(920, 285)])
s.text(20, 372, "Link:  koicc a.o b.o libx.a -o app   →   host C++ driver (c++ / em++)  +  runtime (from koi.h)  +  Dawn / emdawnwebgpu", size=13, color="#333")
s.text(20, 396, "No device-link step at build time: each object registers its WGSL fragments at startup (see Device linking).", size=12)
s.save("compile.svg")

# ---------------------------------------------------------------- 3. launch path
s = Svg(1000, 470)
s.box("macro", 20, 40, 200, 64, ["koi_launch(k, groups, …)", "macro in user code"], kind="tool", bold_first=False)
s.box("stub", 20, 160, 200, 64, ["__koi_stub_k(…)", "generated, typed like k"], kind="tool", bold_first=False)
s.group(270, 20, 480, 430, "runtime (koi.h, C11)")
s.box("resolve", 300, 50, 420, 50, ["Resolve pointers → (buffer, offset)"], kind="rt", bold_first=False)
s.box("alias", 300, 120, 420, 50, ["Group by buffer → alias pattern, check limits"], kind="rt", bold_first=False)
s.box("cache", 300, 190, 420, 50, ["Pipeline cache: (kernel, alias pattern)"], kind="rt", bold_first=False)
s.box("args", 300, 260, 200, 64, ["Argument block", "immediates / uniform"], kind="rt")
s.box("link", 520, 260, 200, 64, ["Device link", "first use only"], kind="rt")
s.box("enc", 300, 350, 420, 50, ["Bind group + encode dispatch + submit (no wait)"], kind="rt", bold_first=False)
s.box("dawn", 800, 260, 180, 64, ["Dawn / WebGPU", "create pipeline"], kind="ext")
s.box("queue", 800, 350, 180, 50, ["GPU queue"], kind="ext")
s.arrow("macro", "b", "stub", "t")
s.arrow("stub", "r", "resolve", "l", via=[(260, 192), (260, 75)])
s.arrow("resolve", "b", "alias", "t")
s.arrow("alias", "b", "cache", "t")
s.line([(400, 240), (400, 260)], label="hit", lx=16, ly=4)
s.line([(620, 240), (620, 260)], label="miss", lx=20, ly=4)
s.arrow("link", "l", "args", "r")
s.arrow("link", "r", "dawn", "l", dashed=True)
s.line([(400, 324), (400, 350)])
s.arrow("enc", "r", "queue", "l")
s.save("launch.svg")

# ---------------------------------------------------------------- 4. binding model / aliasing
s = Svg(1000, 330)
s.text(20, 26, "Host:  koi_launch(saxpy, groups, d, d + 16, 2.0f, n);     kernel: saxpy(float *y, const float *x, float a, int n)",
       size=13, color="#333", bold=True)
s.box("y", 20, 70, 170, 50, ["y = d", "buffer B, offset 0"], kind="file")
s.box("x", 20, 150, 170, 50, ["x = d + 16", "buffer B, offset 64 B"], kind="file")
s.box("sc", 20, 230, 170, 50, ["a = 2.0, n"], kind="file")
s.box("b0", 300, 100, 230, 70, ["binding 0", "whole buffer B, read_write"], kind="rt")
s.box("ab", 300, 220, 230, 70, ["argument block", "off_y=0, off_x=16 (from y, x)", "a, n"], kind="rt")
s.box("wgsl", 640, 90, 340, 200, ["WGSL prologue (per alias pattern)",
                                  "let y = &b0;",
                                  "let x = &b0;",
                                  "y[off_y + i] = a * x[off_x + i] + y[off_y + i];",
                                  "",
                                  "Separate bindings for one buffer would be a",
                                  "WebGPU validation error (writable aliasing)."], kind="ext")
s.arrow("y", "r", "b0", "l")
s.arrow("x", "r", "b0", "l")
s.arrow("sc", "r", "ab", "l")
s.arrow("b0", "r", "wgsl", "l")
s.arrow("ab", "r", "wgsl", "l")
s.save("binding.svg")

# ---------------------------------------------------------------- 5. device linking
s = Svg(1000, 360)
s.group(20, 20, 420, 320, "Objects (build time)")
s.box("a", 40, 60, 380, 110, ["kernels.o", "kernel saxpy: entry WGSL + deps", "fn f_twice_t2111 (static)",
                              "refs __koi_devfn_scale (link anchor)"], kind="file")
s.box("b", 40, 200, 380, 110, ["util.o (in libutil.a)", "fn f_scale, fn f_sq, struct S_Range_98c6",
                               "defines __koi_devfn_scale"], kind="file")
s.box("reg", 500, 60, 200, 80, ["Registry", "filled by constructors", "at program start"], kind="rt")
s.box("clos", 500, 200, 200, 80, ["Dependency closure", "from kernel's deps", "+ alias pattern"], kind="rt")
s.box("mod", 770, 130, 210, 80, ["WGSL module", "prelude + items", "+ entry point"], kind="ext")
s.arrow("a", "r", "reg", "l")
s.arrow("b", "r", "reg", "l")
s.arrow("reg", "b", "clos", "t", label="first launch", lx=44, ly=4)
s.arrow("clos", "r", "mod", "l")
s.text(500, 320, "Static libraries: link anchors make the linker pull util.o", size=12)
s.text(500, 338, "even when only device code calls into it.", size=12)
s.save("devlink.svg")

# ---------------------------------------------------------------- 6. blocking on wasm
s = Svg(1000, 300)
s.box("c", 20, 40, 230, 70, ["C: koi_memcpy(DtoH)", "copy → mapAsync → WaitAny"], kind="rt", bold_first=False)
s.box("w", 290, 40, 210, 70, ["emdawnwebgpu", "timed WaitAny"], kind="ext")
s.box("j", 540, 40, 190, 70, ["JSPI suspends", "the wasm stack"], kind="ext")
s.box("loop", 770, 40, 210, 70, ["Browser event loop", "keeps running"], kind="ext")
s.box("p", 540, 170, 190, 70, ["mapAsync promise", "resolves"], kind="ext")
s.box("r", 290, 170, 210, 70, ["wasm resumes", "memcpy, return"], kind="rt")
s.arrow("c", "r", "w", "l")
s.arrow("w", "r", "j", "l")
s.arrow("j", "r", "loop", "l")
s.arrow("loop", "b", "p", "r", via=[(875, 205)])
s.arrow("p", "l", "r", "r")
s.text(20, 280, "Asyncify does the same with a compile-time transform. Under JSPI, blocking only works below a promising entry point (main).",
       size=12)
s.save("wasm-sync.svg")
# ---------------------------------------------------------------- 7. draw path
s = Svg(1000, 580)
s.box("drawm", 20, 30, 300, 64, ["koiw_draw(pass, vs, fs, config,", "(vs args), (fs args))"], kind="tool", bold_first=False)
s.box("vstub", 20, 140, 300, 64, ["__koi_stub_vs(vs args)", "converted, typed like vs"], kind="tool", bold_first=False)
s.box("fstub", 20, 240, 300, 80, ["__koi_stub_fs(vout, fs args)", "vout: static __typeof__(vs(...))", "→ input type checked by C"],
      kind="tool", bold_first=False)
s.group(370, 20, 380, 520, "runtime (koi.h)")
s.box("rec", 400, 50, 320, 50, ["record each stage's arguments"], kind="rt", bold_first=False)
s.box("res", 400, 125, 320, 64, ["resolve per stage", "buffers · attributes · textures"], kind="rt")
s.box("mods", 400, 215, 320, 64, ["module cache per stage", "(shader, binding key)"], kind="rt")
s.box("pipe", 400, 305, 320, 80, ["render pipeline cache", "vs + fs modules, pass formats,", "config state (WebGPU structs)"], kind="rt")
s.box("enc", 400, 415, 320, 80, ["encode the draw", "groups 0-1 vs, 2-3 fs", "vertex / index buffers, draw"], kind="rt")
s.box("pass", 800, 415, 180, 80, ["render pass", "begun or wrapped"], kind="ext")
s.box("dawn", 800, 305, 180, 80, ["Dawn / WebGPU", "create pipeline"], kind="ext")
s.box("end", 20, 415, 300, 80, ["koi_render_pass_end", "submit (no wait)"], kind="tool")
s.arrow("drawm", "b", "vstub", "t")
s.arrow("vstub", "b", "fstub", "t")
s.arrow("vstub", "r", "rec", "l", via=[(350, 172), (350, 75)])
s.arrow("fstub", "r", "rec", "l", via=[(360, 280), (360, 75)])
s.arrow("rec", "b", "res", "t")
s.arrow("res", "b", "mods", "t")
s.arrow("mods", "b", "pipe", "t")
s.arrow("pipe", "b", "enc", "t")
s.arrow("pipe", "r", "dawn", "l", label="miss", dashed=True)
s.arrow("enc", "r", "pass", "l")
s.arrow("end", "r", "pass", "b", via=[(345, 455), (345, 558), (890, 558)])
s.save("draw.svg")
print("ok")

# ---------------------------------------------------------------- hook points (M29)
s = Svg(1000, 470)
s.group(10, 10, 300, 450, "build time (koicc)")
s.box("src", 30, 50, 260, 70, ["__hook__ function", "with a default body"], kind="file")
s.box("emit", 30, 170, 260, 90, ["koicc", "each backend's code with", "the default hook in a slot"], kind="tool")
s.box("tmpl", 30, 310, 260, 110, ["generated file", "WGSL · MSL · GLSL ES slots", "SPIR-V with hook helpers", "CPU: compiled C"], kind="file")
s.group(340, 10, 650, 450, "run time (koi.h with KOI_HOOKS)")
s.box("user", 500, 40, 330, 60, ["user's hook source", "koi_hook_create(point, source)"], kind="ext")
s.box("comp", 500, 135, 330, 80, ["hook compiler", "parse · check the signature, limits", "and whitelisted textures"], kind="rt")
s.box("text", 360, 260, 190, 70, ["WGSL · MSL · GLSL ES", "replace the slot's text"], kind="rt")
s.box("spv", 570, 260, 190, 70, ["Vulkan", "replace the function's body"], kind="rt")
s.box("bc", 780, 260, 190, 70, ["CPU", "bytecode, interpreted"], kind="rt")
s.box("cache", 360, 370, 610, 60, ["pipeline variant cache", "keyed by the hooks and their versions; uniforms never recompile"], kind="rt")
s.arrow("src", "b", "emit", "t")
s.arrow("emit", "b", "tmpl", "t")
s.arrow("user", "b", "comp", "t")
s.arrow("tmpl", "r", "comp", "l", via=[(325, 365), (325, 175)], dashed=True)
s.text(332, 245, "default code", size=11.5, color="#333")
for k, x in (("text", 455), ("spv", 665), ("bc", 875)):
    s.line([(665, 215), (665, 238), (x, 238), (x, 260)])
    s.line([(x, 330), (x, 370)])
s.save("hooks.svg")

# ---------------------------------------------------------------- OpenGL ES 3.0 backend (M30)
s = Svg(1000, 500)
s.group(10, 10, 300, 480, "build time (koicc)")
s.box("src", 30, 50, 260, 80, ["__vertex__, __fragment__", "and shared", "__host__ __device__ code"], kind="file")
s.box("emit", 30, 180, 260, 70, ["GLSL ES emitter", "1.00 mode · 3.00 mode"], kind="tool")
s.box("g2", 30, 300, 120, 70, ["gles20", "GLSL ES 1.00"], kind="file")
s.box("g3", 170, 300, 120, 70, ["gles30", "GLSL ES 3.00"], kind="file")
s.group(340, 10, 650, 480, "run time (koi.h)")
s.box("ctx", 500, 50, 330, 80, ["koigles30_ context", "kernels on the CPU", "draws with OpenGL ES 3.0"], kind="rt")
s.box("mem", 360, 190, 290, 80, ["host memory → GL", "buffers, uniforms,", "RGBA32UI word textures"], kind="rt")
s.box("drw", 680, 190, 290, 80, ["draws", "in/out · instancing", "several targets"], kind="rt")
s.box("egl", 360, 340, 140, 70, ["EGL + GLES 3.0", "Linux"], kind="ext")
s.box("web", 515, 340, 140, 70, ["WebGL 2", "Emscripten"], kind="ext")
s.box("angle", 670, 340, 140, 70, ["ANGLE", "macOS"], kind="ext")
s.box("host", 825, 340, 145, 70, ["host's GL 3.3", "loader"], kind="ext")
s.arrow("src", "b", "emit", "t")
s.arrow("emit", "b", "g2", "t")
s.arrow("emit", "b", "g3", "t")
s.arrow("g3", "r", "ctx", "l", via=[(320, 335), (320, 90)], dashed=True)
s.arrow("ctx", "b", "mem", "t")
s.arrow("ctx", "b", "drw", "t")
for k, x in (("egl", 430), ("web", 585), ("angle", 740), ("host", 897)):
    s.line([(665, 270), (665, 305), (x, 305), (x, 340)])
s.save("gles30.svg")

# ---------------------------------------------------------------- Direct3D 12 backend (M31)
s = Svg(1000, 520)
s.group(10, 10, 300, 500, "build time (koicc)")
s.box("src", 30, 45, 260, 75, ["device code", "__koid12_ and generic", "kernels and shaders"], kind="file")
s.box("emit", 30, 160, 260, 60, ["HLSL emitter", "device/hlsl.cpp"], kind="tool")
s.box("link", 30, 260, 260, 75, ["link step (devlink.cpp)", "assembles each kernel's HLSL"], kind="tool")
s.box("dxc", 30, 375, 260, 60, ["DXC (libdxcompiler)", "HLSL → DXIL"], kind="ext")
s.box("dxil", 30, 455, 260, 45, ["DXIL in the program"], kind="file")
s.group(340, 10, 650, 500, "run time (koi.h)")
s.box("ctx", 360, 45, 290, 80, ["koid12_ context", "one root signature", "pointers: heap index + offset"], kind="rt")
s.box("hook", 680, 45, 290, 80, ["hooks (KOI_HOOKS)", "DXC loaded at run time", "DXIL cached on disk"], kind="later", dashed=True)
s.box("api", 360, 200, 290, 70, ["Direct3D 12 API", "ID3D12Device, command lists"], kind="rt")
s.box("vkd", 360, 340, 290, 70, ["vkd3d-proton (Linux library)", "D3D12 on Vulkan"], kind="ext")
s.box("win", 680, 340, 290, 70, ["d3d12.dll on Windows", "a later milestone"], kind="later", dashed=True)
s.box("gpu", 360, 440, 290, 55, ["Vulkan: RTX 2080, lavapipe"], kind="ext")
s.arrow("src", "b", "emit", "t")
s.arrow("emit", "b", "link", "t")
s.arrow("link", "b", "dxc", "t")
s.arrow("dxc", "b", "dxil", "t")
s.arrow("dxil", "r", "ctx", "l", via=[(325, 477), (325, 85)], dashed=True)
s.arrow("hook", "l", "ctx", "r", dashed=True)
s.arrow("ctx", "b", "api", "t")
s.arrow("api", "b", "vkd", "t")
s.line([(505, 305), (825, 305), (825, 340)], dashed=True)
s.arrow("vkd", "b", "gpu", "t")
s.save("d3d12.svg")

# ---------------------------------------------------------------- Direct3D 11 backend (M32)
s = Svg(1000, 520)
s.group(10, 10, 300, 500, "build time (koicc)")
s.box("src", 30, 45, 260, 75, ["device code", "__koid11_ and generic", "kernels and shaders"], kind="file")
s.box("emit", 30, 160, 260, 60, ["HLSL emitter (SM 5.0)", "device/hlsl.cpp, d3d11 mode"], kind="tool")
s.box("link", 30, 260, 260, 75, ["link step (devlink.cpp)", "assembles each kernel's HLSL"], kind="tool")
s.box("fxc", 30, 375, 260, 60, ["D3DCompile", "vkd3d-utils / d3dcompiler_47"], kind="ext")
s.box("dxbc", 30, 455, 260, 45, ["DXBC in the program"], kind="file")
s.group(340, 10, 650, 500, "run time (koi.h)")
s.box("ctx", 360, 45, 290, 80, ["koid11_ context", "a binding per allocation", "the program's device and context"], kind="rt")
s.box("hook", 680, 45, 290, 80, ["hooks (KOI_HOOKS)", "D3DCompile at run time", "DXBC cached on disk"], kind="later", dashed=True)
s.box("api", 360, 200, 290, 70, ["Direct3D 11 API", "ID3D11Device, immediate context"], kind="rt")
s.box("dxvk", 360, 340, 290, 70, ["DXVK (Linux library)", "D3D11 on Vulkan"], kind="ext")
s.box("win", 680, 340, 290, 70, ["d3d11.dll on Windows", "a later milestone"], kind="later", dashed=True)
s.box("gpu", 360, 440, 290, 55, ["Vulkan: RTX 2080, lavapipe"], kind="ext")
s.arrow("src", "b", "emit", "t")
s.arrow("emit", "b", "link", "t")
s.arrow("link", "b", "fxc", "t")
s.arrow("fxc", "b", "dxbc", "t")
s.arrow("dxbc", "r", "ctx", "l", via=[(325, 477), (325, 85)], dashed=True)
s.arrow("hook", "l", "ctx", "r", dashed=True)
s.arrow("ctx", "b", "api", "t")
s.arrow("api", "b", "dxvk", "t")
s.line([(505, 305), (825, 305), (825, 340)], dashed=True)
s.arrow("dxvk", "b", "gpu", "t")
s.save("d3d11.svg")
