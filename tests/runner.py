#!/usr/bin/env python3
"""Koi test runner, called by CTest.

  runner.py run    --bin DIR --tint TINT --work DIR --program P [--toolchain T] [--adapter A]
                   [--args "ARGS"] [SRC]
      Runs program P, built by CMake (it checks its own results and exits
      non-zero on failure), and validates every WGSL module the runtime
      generated with tint. T: native, node-* (in node with Dawn's webgpu
      package) or web-* (with --browser chrome|firefox --browser-bin B: in
      that browser, headless on its WebGPU, through browser/harness.html).
      SRC is read for `// koi-test: expect-fail <text>`.
  runner.py run    --bin DIR --tint TINT --work DIR --plugin-clang CLANG --adapter A SRC
      Builds SRC, a whole program, with koicc using koi-device as a plugin
      of CLANG, then runs it as above.
  runner.py errors --bin DIR --include DIR --webgpu-include DIR SRC
      Runs the device pass in Clang's -verify mode: SRC carries
      // expected-error {{...}} comments.
  runner.py driver --bin DIR --work DIR
  runner.py linkcheck --bin DIR --work DIR [--emsdk DIR]
      Checks koicc's cc compatibility (dependency files, -E, -S, response
      files, multiple sources, exit codes).
  runner.py example --bin DIR --work DIR EXAMPLE_DIR
      Copies a example project and builds it with `make CC=koicc`, then runs it.
"""
import argparse
import hashlib, glob, http.server, json, os, platform, re, shlex, shutil, signal, subprocess, sys, threading, time


def sh(cmd, env=None, cwd=None, check=True, capture=False):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, env=env, cwd=cwd, text=True,
                       stdout=subprocess.PIPE if capture else None,
                       stderr=subprocess.STDOUT if capture else None)
    if capture and r.stdout:
        print(r.stdout, end="")
    if check and r.returncode != 0:
        sys.exit(f"FAILED (exit {r.returncode}): {' '.join(cmd)}")
    return r


def sh_all(cmds):
    """Runs the commands at once (each as sh, its output kept together) and
    fails if any fails, after they have all finished."""
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(cmds), os.cpu_count() or 4)) as pool:
        runs = [pool.submit(sh, c, check=False, capture=True) for c in cmds]
    for c, r in zip(cmds, runs):
        if r.result().returncode != 0:
            sys.exit(f"FAILED (exit {r.result().returncode}): {' '.join(c)}")


def fresh(path):
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


EXTRA_ENV = {}


def adapter_env(env, adapter):
    env.update(EXTRA_ENV)
    # koi_init's default is the native backend; the suites name theirs, and
    # those that don't are WebGPU's.
    env.setdefault("KOI_BACKEND", "webgpu")
    if adapter:
        env["KOI_ADAPTER"] = adapter
    if adapter == "cpu" and os.path.exists(LAVAPIPE_ICD):
        # What the runtime would choose itself, set up front: errors.c
        # replaces the drivers for a moment, after which the runtime can't.
        env.setdefault("VK_DRIVER_FILES", LAVAPIPE_ICD)
    env["KOI_DEBUG"] = "1"  # print the adapter in the log
    return env


LAVAPIPE_ICD = "/usr/share/vulkan/icd.d/lvp_icd.json"


def directives(src):
    """`// koi-test: <key> <value>` lines at the top of a test file:
    expect-fail <text>, ldflags <flags>."""
    d = {}
    with open(src) as f:
        for line in f:
            if not line.startswith("// koi-test:"):
                break
            key, _, val = line[len("// koi-test:"):].strip().partition(" ")
            d[key] = val
    return d


def run_program(cmd, env, expect_fail):
    if not expect_fail:
        sh(cmd, env=env)
        return
    r = sh(cmd, env=env, check=False, capture=True)
    if r.returncode == 0 or expect_fail not in r.stdout:
        sys.exit(f"FAILED: expected a failure mentioning '{expect_fail}' (exit {r.returncode})")


CHROME_FLAGS = [
    "--headless=new", "--no-first-run", "--no-default-browser-check",
    # WebGPU on Vulkan. Headless has no Vulkan surface for compositing, and
    # while the compositor fails over, requestAdapter returns null.
    "--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=vulkan", "--ignore-gpu-blocklist",
    "--disable-gpu-compositing",
    # Chrome's sandbox cannot start here: the SUID helper is not installed
    # root-owned and Ubuntu's AppArmor blocks unprivileged user namespaces.
    # It runs unsandboxed, so it may only reach the local test server.
    "--no-sandbox", "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
    # Without it, loading the profile waits about 25 seconds for a keyring.
    "--password-store=basic",
]
FIREFOX_PREFS = {
    "dom.webgpu.enabled": True,
    "gfx.webgpu.ignore-blocklist": True,
    "browser.shell.checkDefaultBrowser": False,
    "browser.aboutwelcome.enabled": False,
    "datareporting.policy.dataSubmissionEnabled": False,
    "toolkit.telemetry.reportingpolicy.firstRun": False,
    "app.update.disabledForTesting": True,
    "network.proxy.type": 0,
}


HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "browser", "harness.html")


def run_browser(browser, binary, site, config, work, timeout):
    """Serves SITE (the directory holding the program), the harness as
    /index.html and CONFIG as /config.json on 127.0.0.1, opens it in a fresh headless BROWSER
    profile and returns the JSON the page posts to /result."""
    pages = {"/index.html": (open(HARNESS, "rb").read(), "text/html"), "/config.json": (config, "application/json")}
    result = {}
    got = threading.Event()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kw):
            super().__init__(*args, directory=site, **kw)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def do_GET(self):
            if self.path in pages:
                body, ctype = pages[self.path]
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                super().do_GET()

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path == "/result" and not got.is_set():
                result.update(json.loads(body))
                got.set()
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/index.html"
    profile = fresh(os.path.join(work, "profile"))
    if browser == "chrome":
        cmd = [binary] + CHROME_FLAGS + ["--user-data-dir=" + profile, url]
    else:
        with open(os.path.join(profile, "user.js"), "w") as f:
            for k, v in FIREFOX_PREFS.items():
                f.write(f"user_pref({json.dumps(k)}, {json.dumps(v)});\n")
        cmd = [binary, "--headless", "--no-remote", "--profile", profile, url]
    print("+", " ".join(cmd), flush=True)
    log_path = os.path.join(work, browser + ".log")
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        ok = got.wait(timeout)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    server.shutdown()
    if not ok:
        print(open(log_path, errors="replace").read()[-4000:])
        sys.exit(f"FAILED: no result from {browser} within {timeout}s")
    return result


def build_plugin_program(a, out):
    env = dict(os.environ, KOI_PLUGIN_CLANG=a.plugin_clang)
    exe = os.path.join(out, "prog")
    sh([os.path.join(a.bin, "koicc"), "-std=c11", "-O2", "-Wall", "-Werror"] + a.src + ["-o", exe], env=env)
    return exe


def cmd_run(a):
    work = fresh(a.work)
    dump = fresh(os.path.join(work, "wgsl"))
    tc = a.toolchain
    exe = os.path.abspath(a.program) if a.program else build_plugin_program(a, fresh(os.path.join(work, "bin")))
    args = shlex.split(a.args)
    expect_fail = directives(a.src[0]).get("expect-fail") if a.src else None
    env = dict(os.environ)
    if tc.startswith("web-"):
        penv = dict({"KOI_BACKEND": "webgpu"}, **EXTRA_ENV)
        penv.update(KOI_DEBUG="1", KOI_DUMP_WGSL="/wgsl")
        config = json.dumps({"env": penv, "args": args, "program": os.path.basename(exe)}).encode()
        res = run_browser(a.browser, a.browser_bin, os.path.dirname(exe), config, work, a.timeout)
        print(res["output"])
        status = res["status"]
        if expect_fail:
            if status == 0 or expect_fail not in res["output"]:
                sys.exit(f"FAILED: expected a failure mentioning '{expect_fail}' (exit {status})")
        elif status != 0:
            sys.exit(f"FAILED (exit {status}) in {a.browser}")
        for name, text in res["wgsl"].items():
            with open(os.path.join(dump, name), "w") as f:
                f.write(text)
    elif tc.startswith("node-"):
        # Run in node with Dawn's `webgpu` package. The adapter is chosen by
        # node's Vulkan drivers, not KOI_ADAPTER.
        env = adapter_env(env, "")
        if a.adapter == "cpu":
            env["VK_DRIVER_FILES"] = LAVAPIPE_ICD
        env["KOI_DUMP_WGSL"] = dump
        env["KOI_NODE_MODULES"] = a.node_modules
        node = glob.glob(os.path.join(a.emsdk, "node", "*", "bin", "node"))[0]
        run_mjs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wasm", "run.mjs")
        # --single-threaded: with V8's worker threads, node sometimes hangs
        # in process.exit after a test program ends (its main thread waiting
        # on a worker), depending on which tests ran.
        run_program([node, "--experimental-wasm-jspi", "--single-threaded", run_mjs, exe] + args, env, expect_fail)
    else:
        env = adapter_env(env, a.adapter)
        env["KOI_DUMP_WGSL"] = dump
        run_program([exe] + args, env, expect_fail)
    mods = sorted(glob.glob(os.path.join(dump, "*.wgsl")))
    for m in mods:
        sh([a.tint, "--format", "wgsl", "-o", os.devnull, m])
    print(f"PASS ({len(mods)} WGSL modules validated)")


def cmd_errors(a):
    # A "// koi-backends: <list>" line selects the backends, as koicc's
    # --koi-backends would (strict: every listed backend must translate).
    m = re.search(r"^// koi-backends: (\S+)$", open(a.src).read(), re.M)
    backends = ["-koi-backends=" + m.group(1)] if m else []
    # The native headers koicc adds (Vulkan's, for the koiv_ types).
    vk = []
    cfg = os.path.join(a.bin, "koicc.cfg")
    if os.path.exists(cfg):
        for ln in open(cfg):
            if ln.startswith("extra_include="):
                for d in ln.split("=", 1)[1].split():
                    vk += ["-idirafter", d if os.path.isabs(d) else os.path.join(a.bin, d)]
    sh([os.path.join(a.bin, "koi-device"), "-w", "-ferror-limit=0", "-Xclang", "-verify", "-I", a.include,
        "-idirafter", a.webgpu_include] + vk + backends + ["-x", "c", a.src])
    print("PASS")


def cmd_driver(a):
    work = fresh(a.work)
    cc = os.path.join(a.bin, "koicc")
    src = os.path.join(work, "src")
    os.makedirs(src)

    def write(name, text):
        with open(os.path.join(src, name), "w") as f:
            f.write(text)

    write("k.h", "#include <koi.h>\n__compute__ koi_workgroup_size(1, 1, 1) void k(int *p);\n")
    write("k.c", '#include "k.h"\n__compute__ koi_workgroup_size(1, 1, 1) void k(int *p) { p[0] = 7; }\n')
    write("main.c", '#include "k.h"\n#include <stdio.h>\nint main(void) {\n'
          '  koi_dptr(int) d;\n  int h = 0;\n  if (koi_init(NULL, NULL)) return 2;\n'
          '  koi_malloc(&d, 4);\n  koi_launch(k, koi_dim3_make(1, 1, 1), d);\n'
          '  koi_memcpy(&h, d, 4);\n  printf("h=%d\\n", h);\n  return h != 7;\n}\n')
    write("bad.c", "#include <koi.h>\n__device__ double f(double x) { return x; }\n")

    # Dependency files land next to the real object and name it as target.
    obj = os.path.join(work, "out", "k.o")
    os.makedirs(os.path.dirname(obj))
    sh([cc, "-MD", "-MP", "-c", os.path.join(src, "k.c"), "-o", obj])
    dep = open(os.path.join(work, "out", "k.d")).read()
    assert dep.startswith(obj + ":"), dep
    assert "k.h" in dep, dep
    sh([cc, "-MMD", "-MF", os.path.join(work, "custom.d"), "-c", os.path.join(src, "k.c"), "-o", obj])
    assert os.path.exists(os.path.join(work, "custom.d"))

    # -E and -S go straight to the host compiler.
    r = sh([cc, "-E", os.path.join(src, "k.c")], capture=True)
    assert "koi_launch" not in r.stdout and "void k(int *p)" in r.stdout
    sh([cc, "-S", os.path.join(src, "k.c"), "-o", os.path.join(work, "k.s")])
    assert os.path.exists(os.path.join(work, "k.s"))

    # -c with several sources and no -o: objects in the current directory.
    objdir = fresh(os.path.join(work, "objs"))
    sh([cc, "-c", os.path.join(src, "k.c"), os.path.join(src, "main.c")], cwd=objdir)
    assert sorted(os.listdir(objdir)) == ["k.o", "main.o"], os.listdir(objdir)

    # Link from objects, compile-and-link from sources, response files.
    exe = os.path.join(work, "a1")
    sh([cc, os.path.join(objdir, "k.o"), os.path.join(objdir, "main.o"), "-o", exe])
    sh([exe], env=adapter_env(dict(os.environ), a.adapter))
    rsp = os.path.join(work, "args.rsp")
    with open(rsp, "w") as f:
        f.write(f'-O1 "{os.path.join(src, "k.c")}" {os.path.join(src, "main.c")} -o {os.path.join(work, "a2")}\n')
    sh([cc, "@" + rsp])
    sh([os.path.join(work, "a2")], env=adapter_env(dict(os.environ), a.adapter))

    # koiw_wgsl_file (M14): the .wgsl file is in the dependency file, so make
    # rebuilds the object when it changes; WGSL errors point into the file.
    wsrc = os.path.join(work, "wgsl")
    os.makedirs(os.path.join(wsrc, "shaders"))
    with open(os.path.join(wsrc, "w.c"), "w") as f:
        f.write('#include <koi.h>\nkoiw_wgsl_file("fill.wgsl") __compute__ koi_workgroup_size(1, 1, 1)\n'
                'void k_w(koiw_binding(0, 0) int *p);\n'
                'koiw_wgsl_file("bad.wgsl") __compute__ koi_workgroup_size(1, 1, 1)\n'
                'void k_bad(koiw_binding(0, 0) int *p);\n')
    with open(os.path.join(wsrc, "shaders", "fill.wgsl"), "w") as f:
        f.write("fn main() {\n  $p[0] = 7;\n}\n")
    bad = os.path.join(wsrc, "shaders", "bad.wgsl")
    with open(bad, "w") as f:
        f.write("// A type error on line 3.\nfn main() {\n  $p[0] = 1.5;\n}\n")
    r = sh([cc, "-I", os.path.join(wsrc, "shaders"), "-c", os.path.join(wsrc, "w.c"), "-o",
            os.path.join(wsrc, "w.o")], check=False, capture=True)
    assert r.returncode != 0 and "bad.wgsl:3:" in r.stdout, r.stdout
    with open(bad, "w") as f:
        f.write("fn main() {\n  $nope[0] = 1;\n}\n")
    r = sh([cc, "-I", os.path.join(wsrc, "shaders"), "-c", os.path.join(wsrc, "w.c"), "-o",
            os.path.join(wsrc, "w.o")], check=False, capture=True)
    assert r.returncode != 0 and "bad.wgsl:2:3: error: '$nope' does not name" in r.stdout, r.stdout
    with open(bad, "w") as f:
        f.write("fn main() {\n  $p[0] = 1;\n}\n")
    with open(os.path.join(wsrc, "Makefile"), "w") as f:
        f.write(f"w.o: w.c\n\t{cc} -Ishaders -MD -MP -c w.c -o w.o\n-include w.d\n")
    sh(["make", "-s"], cwd=wsrc)
    dep = open(os.path.join(wsrc, "w.d")).read()
    assert os.path.join(wsrc, "shaders", "fill.wgsl") in dep, dep
    assert sh(["make", "-q"], cwd=wsrc, check=False).returncode == 0, "w.o should be up to date"
    now = time.time()  # w.c and w.o older than an edited fill.wgsl
    for name, age in (("w.c", 30), ("w.o", 20), ("shaders/fill.wgsl", 10)):
        os.utime(os.path.join(wsrc, name), (now - age, now - age))
    assert sh(["make", "-q"], cwd=wsrc, check=False).returncode != 0, "editing fill.wgsl should rebuild w.o"
    sh(["make", "-s"], cwd=wsrc)
    assert sh(["make", "-q"], cwd=wsrc, check=False).returncode == 0

    # A device-pass error fails the compile and leaves no object behind.
    bad_obj = os.path.join(work, "bad.o")
    r = sh([cc, "-c", os.path.join(src, "bad.c"), "-o", bad_obj], check=False, capture=True)
    assert r.returncode != 0 and "'double' is not supported" in r.stdout, r.stdout
    assert not os.path.exists(bad_obj)
    print("PASS")


def cmd_linkcheck(a):
    """Checks across files at link time (M13), natively or with emcc (--emsdk)."""
    work = fresh(a.work)
    cc = os.path.join(a.bin, "koicc")
    env = dict(os.environ)
    ar = ["ar", "rcs"]
    ext = ""
    if a.emsdk:
        emc = os.path.join(a.emsdk, "upstream", "emscripten")
        env["KOI_HOSTCC"] = os.path.join(emc, "emcc")
        ar = [os.path.join(emc, "emar"), "rcs"]
        ext = ".js"

    def write(name, text):
        path = os.path.join(work, name)
        with open(path, "w") as f:
            f.write(text)
        return path

    def obj(name):
        o = os.path.join(work, name.replace(".c", ".o"))
        sh([cc, "-c", os.path.join(work, name), "-o", o], env=env)
        return o

    def link_fails(inputs, *expect):
        out = os.path.join(work, "prog" + ext)
        r = sh([cc] + inputs + ["-o", out], env=env, check=False, capture=True)
        assert r.returncode != 0, "the link should fail"
        for e in expect:
            assert e in r.stdout, f"missing {e!r} in the link output"
        assert not os.path.exists(out), "a failed check leaves no program"

    main = "int main(void) { return 0; }\n"
    # Recursion across files, also through an archive member.
    write("rec_a.c", "#include <koi.h>\n__device__ int g(int n);\n"
          "__device__ int f(int n) { return n <= 0 ? 0 : g(n - 1) + 1; }\n"
          "__compute__ koi_workgroup_size(1, 1, 1) void k(int *p) { p[0] = f(p[0]); }\n" + main)
    write("rec_b.c", "#include <koi.h>\n__device__ int f(int n);\n__device__ int g(int n) { return f(n) * 2; }\n")
    ra, rb = obj("rec_a.c"), obj("rec_b.c")
    link_fails([ra, rb], "recursion across files", "rec_a.c:3:", "rec_b.c:3:")
    lib = os.path.join(work, "librec.a")
    sh(ar + [lib, rb], env=env)
    link_fails([ra, lib], "recursion across files", "rec_a.c:3:", "rec_b.c:3:")
    # An unused archive member is not checked: g is defined, but nothing reaches it.
    write("ok_a.c", "#include <koi.h>\n__compute__ koi_workgroup_size(1, 1, 1) void k(int *p) { p[0] = 1; }\n" + main)
    sh([cc, obj("ok_a.c"), lib, "-o", os.path.join(work, "ok" + ext)], env=env)

    # The same (weak) device function defined differently in two files.
    write("w_a.c", "#include <koi.h>\n__device__ __attribute__((weak)) int pick(void) { return 1; }\n"
          "__compute__ koi_workgroup_size(1, 1, 1) void ka(int *p) { p[0] = pick(); }\n" + main)
    write("w_b.c", "#include <koi.h>\n__device__ __attribute__((weak)) int pick(void) { return 2; }\n"
          "__compute__ koi_workgroup_size(1, 1, 1) void kb(int *p) { p[0] = pick(); }\n")
    link_fails([obj("w_a.c"), obj("w_b.c")], "device function 'pick' is defined differently", "w_a.c:2:", "w_b.c:2:")

    # The link step (driver/devlink.cpp) reads every archive member: an
    # unused one defining an item differently changes nothing.
    write("u_lib.c", "#include <koi.h>\n__device__ __attribute__((weak)) int pick(void) { return 7; }\n"
          "__compute__ koi_workgroup_size(1, 1, 1) void ku(int *p) { p[0] = pick(); }\n")
    ulib = os.path.join(work, "libu.a")
    sh(ar + [ulib, obj("u_lib.c")], env=env)
    write("u_main.c", "#include <koi.h>\n#include <stdio.h>\n"
          "__device__ __attribute__((weak)) int pick(void) { return 1; }\n"
          "__compute__ koi_workgroup_size(1, 1, 1) void kp(int *p) { p[0] = pick(); }\n"
          "int main(void) {\n  koi_dptr(int) d;\n  int h = 0;\n"
          "  if (koi_init(NULL, NULL) || koi_malloc(&d, 4) || koi_launch(kp, koi_dim3_make(1, 1, 1), d) ||\n"
          "      koi_memcpy(&h, d, 4))\n    return printf(\"%s\\n\", koi_get_error_string()), 1;\n"
          "  printf(\"%d\\n\", h);\n  return 0;\n}\n")
    uprog = os.path.join(work, "u" + ext)
    sh([cc, obj("u_main.c"), ulib, "-o", uprog], env=env)
    if not a.emsdk:
        out = sh([uprog], env=env, capture=True).stdout
        assert out.strip().endswith("1"), f"u: {out!r}"

    # A device function no object defines.
    write("m_a.c", "#include <koi.h>\n__device__ int nowhere(int x);\n"
          "__compute__ koi_workgroup_size(1, 1, 1) void k(int *p) { p[0] = nowhere(p[0]); }\n" + main)
    link_fails([obj("m_a.c")], "device function 'nowhere' is called here", "m_a.c:3:", "m_a.c:2:")

    # Shaders from two files drawn together with different varyings.
    va = "typedef struct { koi_f32_4 pos __position__; koi_f32_2 uv; } VA;\n"
    write("v_vs.c", "#include <koi.h>\n" + va + "__vertex__ VA vs(void) {\n  VA o;\n"
          "  o.pos = koi_f32_4_make(0, 0, 0, 1);\n  o.uv = koi_f32_2_make(0, 0);\n  return o;\n}\n")
    # main sees a different VA from the one vs was compiled with: C cannot tell.
    write("v_main.c", "#include <koi.h>\n"
          "typedef struct { koi_f32_4 pos __position__; koi_f32_3 color; } VA;\n__vertex__ VA vs(void);\n"
          "\n__fragment__ koi_f32_4 fs(VA in) { return koi_f32_4_make(in.color.x, 0, 0, 1); }\n"
          "int main(void) {\n"
          "  return koiw_draw(vs, fs, koiw_draw_config(.vertex_count = 3), (), ()) == KOI_SUCCESS;\n}\n")
    link_fails([obj("v_vs.c"), obj("v_main.c")], "vertex shader 'vs' and fragment shader 'fs' are drawn together",
               "v_main.c:7:", "v_vs.c:3:", "v_main.c:5:")
    print("PASS")


def cmd_example(a):
    work = os.path.join(fresh(a.work), os.path.basename(a.example.rstrip("/")))
    shutil.copytree(a.example, work)
    sh(["make", "-j4", "CC=" + os.path.join(a.bin, "koicc")], cwd=work)
    sh(["make", "run"], cwd=work, env=adapter_env(dict(os.environ), a.adapter))
    print("PASS")


def cmd_hostgl(a):
    """M30: Koi in a program's own desktop OpenGL 3.3 core context
    (tests/hostgl/hostgl.c), on Mesa's EGL and llvmpipe."""
    work = fresh(a.work)
    exe = os.path.join(work, "hostgl")
    sh([os.path.join(a.bin, "koicc"), "--koi-backends=gles30,cpu", "-O1", "-Wall", "-Werror", a.src[0], "-ldl",
        "-o", exe])
    env = dict(os.environ)
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    mesa = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
    if os.path.exists(mesa):
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = mesa  # (glvnd: Mesa's EGL, not a GPU vendor's)
    r = sh([exe], env=env, capture=True)
    if "hostgl: ok" not in r.stdout:
        sys.exit("expected 'hostgl: ok'")
    print("PASS")


def cmd_words(a):
    """M30's done check: examples/basics/words.c (unsigned integers, bitwise
    operators, switch and a pointer of 32-bit words indexed per pixel),
    built with koicc's defaults, draws the same image on Vulkan, WebGPU and
    OpenGL ES 3.0, and the host's copy of the shader's function agrees with
    every pixel; built with gles20 named too, OpenGL ES 2.0 reports that it
    can't run it."""
    work = fresh(a.work)
    koicc = os.path.join(a.bin, "koicc")
    exe = os.path.join(work, "words")
    sh([koicc, "-O2", "-Wall", "-Werror", a.src[0], "-o", exe])
    hashes = {}
    for backend, name in [("vulkan", "Vulkan"), ("webgpu", "WebGPU"), ("gles30", "OpenGL ES 3.0")]:
        env = adapter_env(dict(os.environ), a.adapter)
        env["KOI_BACKEND"] = backend
        r = subprocess.run([exe], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        m = re.search(r"words: ok \((.*)\), hash ([0-9a-f]+)", r.stdout)
        print("KOI_BACKEND=%s: %s" % (backend, m.group(0) if m else r.stdout.strip()))
        if r.returncode != 0 or not m or m.group(1) != name:
            sys.exit("expected 'words: ok (%s)':\n%s" % (name, r.stdout))
        hashes[backend] = m.group(2)
    if len(set(hashes.values())) != 1:
        sys.exit("the backends' images differ: %s" % hashes)
    exe2 = os.path.join(work, "words-gles20")
    sh([koicc, "--koi-backends=default,gles20?", "-O2", "-Wall", a.src[0], "-o", exe2])  # (lenient: built, reported at run time)
    env = adapter_env(dict(os.environ), a.adapter)
    env["KOI_BACKEND"] = "gles20"
    r = subprocess.run([exe2], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print("KOI_BACKEND=gles20: %s" % r.stdout.strip().splitlines()[-1])
    if r.returncode != 0 or "words: skipped on OpenGL ES 2.0" not in r.stdout:
        sys.exit("expected OpenGL ES 2.0 to skip it:\n" + r.stdout)
    print("PASS")


def cmd_backends(a):
    """M26's done check: one program, built with koicc's defaults, runs on
    each backend by KOI_BACKEND alone (and on the native one without it); on
    the CPU runtime, which has no textures, it fails with the reason."""
    work = fresh(a.work)
    exe = os.path.join(work, "triangle")
    # --koi-backends (M31's done check): built for those too (Direct3D 12,
    # which isn't a default), and run on them as on the others
    extra = ["--koi-backends=" + a.koi_backends] if a.koi_backends else []
    sh([os.path.join(a.bin, "koicc")] + extra + ["-O2", "-Wall", "-Werror", a.src[0], "-o", exe])
    native = ("metal", "Metal") if platform.system() == "Darwin" else ("vulkan", "Vulkan")
    runs = [("webgpu", "WebGPU"), native, ("gles30", "OpenGL ES 3.0"), ("", native[1]), ("cpu", None)]
    if a.koi_backends and "d3d12" in a.koi_backends.split(","):
        runs.insert(2, ("d3d12", "Direct3D 12"))
    # (and M32's: Direct3D 11, likewise)
    if a.koi_backends and "d3d11" in a.koi_backends.split(","):
        runs.insert(2, ("d3d11", "Direct3D 11"))
    for backend, name in runs:
        env = adapter_env(dict(os.environ), a.adapter)
        if backend == "d3d12" and a.adapter == "cpu":
            env["KOI_D3D12_SHADER_MODEL"] = "6.6"  # (vkd3d-proton on lavapipe says 6.0: I31.1)
        if backend:
            env["KOI_BACKEND"] = backend
        else:
            del env["KOI_BACKEND"]
        r = subprocess.run([exe], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print("KOI_BACKEND=%s: %s" % (backend or "(unset)", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""))
        if name is None:
            if r.returncode == 0 or "KOI_ERROR_UNSUPPORTED" not in r.stdout:
                sys.exit("expected KOI_ERROR_UNSUPPORTED on the CPU runtime:\n" + r.stdout)
        elif r.returncode != 0 or ("triangle: ok (%s)" % name) not in r.stdout:
            sys.exit("expected 'triangle: ok (%s)':\n%s" % (name, r.stdout))
    print("PASS")


def cmd_nowebgpu(a):
    """M27: the basic examples built with --koi-backends lists that leave
    WebGPU out (koi.h with KOI_NO_WEBGPU, no Dawn linked). Each runs on the
    backend koi_init starts and prints ok; the triangle fails with the
    reason on a CPU-only build, which has no textures. With neither WebGPU
    nor Vulkan the program links no C++ library."""
    work = fresh(a.work)
    backends = a.koi_backends
    cxx = re.compile(r"\b(_ZSt|_ZNSt|_Znw|__gxx_personality|__cxa_throw)")  # (__cxa_finalize is libc's)
    for src in a.src:
        name = os.path.splitext(os.path.basename(src))[0]
        exe = os.path.join(work, name)
        sh([os.path.join(a.bin, "koicc"), "--koi-backends=" + backends, "-O2", "-Wall", "-Werror", src, "-o", exe])
        syms = subprocess.run(["nm", exe], text=True, stdout=subprocess.PIPE, check=True).stdout
        if re.search(r"\bwgpu[A-Z]", syms):
            sys.exit("%s links WebGPU:\n%s" % (name, "\n".join(l for l in syms.splitlines() if "wgpu" in l)[:2000]))
        if "vulkan" not in backends.split(",") and cxx.search(syms):
            sys.exit("%s links C++ without WebGPU or Vulkan" % name)
        env = adapter_env(dict(os.environ), a.adapter)
        del env["KOI_BACKEND"]  # the program's own default
        r = subprocess.run([exe], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = r.stdout.strip()
        print("%s: %s" % (name, out.splitlines()[-1] if out else ""))
        if name == "triangle" and backends == "cpu":
            if r.returncode == 0 or "KOI_ERROR_UNSUPPORTED" not in out:
                sys.exit("expected KOI_ERROR_UNSUPPORTED on the CPU runtime:\n" + out)
        elif r.returncode != 0 or (name + ": ") not in out or "ok" not in out.splitlines()[-1]:
            sys.exit("expected '%s: ... ok':\n%s" % (name, out))
    print("PASS")


def cmd_webgpulib(a):
    """--koi-webgpu-lib=none: koicc links no WebGPU library, so the program
    doesn't link without one, and links and runs on WebGPU with the one it
    names (--link, e.g. Dawn's library and what it needs)."""
    work = fresh(a.work)
    koicc = [os.path.join(a.bin, "koicc"), "--koi-webgpu-lib=none"]
    if a.koi_backends:
        koicc.append("--koi-backends=" + a.koi_backends)
    exe = os.path.join(work, "vecadd")
    r = subprocess.run(koicc + ["-O2", a.src[0], "-o", exe], text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.returncode == 0 or "wgpu" not in r.stdout:
        sys.exit("expected an undefined wgpu symbol without a WebGPU library:\n" + r.stdout[-2000:])
    sh(koicc + ["-O2", a.src[0], "-o", exe] + a.link)
    env = adapter_env(dict(os.environ), a.adapter)
    r = subprocess.run([exe], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "")
    if r.returncode != 0 or "ok" not in r.stdout:
        sys.exit("expected ok on WebGPU:\n" + r.stdout)
    print("PASS")


EMIT_LIB = {
    # A library of two files: a kernel calling a device function of the
    # other file, a struct passed by value and a plain char (asserted).
    "scale.c": """#include <koi.h>
#include "lib.h"
__device__ int offset(int x);
__device__ static int sgn(int x) { char c = (char)x; return c < 0 ? -1 : 1; }
__compute__ koi_workgroup_size(64, 1, 1) void lib_scale(float *out, const float *in, lib_params p) {
  unsigned i = koi_global_id.x;
  if (i < (unsigned)p.n) out[i] = in[i] * p.s + (float)offset(sgn((int)i));
}
""",
    "offset.c": """#include <koi.h>
__device__ int offset(int x) { return 2 * x; }
""",
    "lib.h": """typedef struct { float s; int n; } lib_params;
__compute__ void lib_scale(float *out, const float *in, lib_params p);
""",
    "main.c": """#include <koi.h>
#include <stdio.h>
#include "lib.h"
#define CHECK(x) do { if ((x) != KOI_SUCCESS) { printf("%s: %s\\n", #x, koi_get_error_string()); return 1; } } while (0)
int main(void) {
  enum { N = 100 };
  float h[N], o[N];
  for (int i = 0; i < N; ++i) h[i] = (float)i;
  koi_context *ctx;
  CHECK(koi_init(NULL, &ctx));
  koi_dptr(float) in;
  koi_dptr(float) out;
  CHECK(koi_malloc(&in, sizeof h));
  CHECK(koi_malloc(&out, sizeof o));
  CHECK(koi_memcpy(in, h, sizeof h));
  lib_params p = {2.0f, N};
  CHECK(koi_launch(lib_scale, koi_dim3_make(2, 1, 1), out, in, p));
  CHECK(koi_memcpy(o, out, sizeof o));
  for (int i = 0; i < N; ++i)
    if (o[i] != 2.0f * (float)i + 2.0f) { printf("wrong at %d\\n", i); return 1; }
  printf("emit: ok (%s)\\n", koi_backend_name(koi_context_get_backend(ctx)));
  return 0;
}
""",
    # Device structs holding pointers: generated on a 64-bit target, the
    # file doesn't compile for wasm32.
    "items.c": """#include <koi.h>
struct item { const float *p; int v; };
__compute__ koi_workgroup_size(64, 1, 1) void lib_vals(int *out, const struct item *items, int n) {
  int i = koi_global_id.x;
  if (i < n) out[i] = items[i].v;
}
""",
}


# A kernel and a vertex and fragment shader, for every backend's code.
EMIT_BACKENDS_SRC = r"""#include <koi.h>
__compute__ koi_workgroup_size(64, 1, 1)
void eb_twice(float *p) { p[koi_global_id.x] *= 2.0f; }
typedef struct { koi_f32_4 pos __position__; } EbV;
__vertex__ EbV eb_vs(void) { EbV o; o.pos = koi_f32_4_make(0.0f, 0.0f, 0.0f, 1.0f); return o; }
__fragment__ koi_f32_4 eb_fs(EbV in, koi_f32_4 c) { return c; }
"""


def cmd_emit_backends(a):
    """koicc --koi-emit writes every backend's code, on Linux and macOS
    alike: Vulkan's SPIR-V (glslang, which koicc links on both), Metal's
    MSL, WebGPU's WGSL and OpenGL ES 3.0's GLSL ES 3.00, each under its
    guard (and no GLSL ES 1.00: OpenGL ES 2.0 is opt-in, M30); and the files
    compile with the platform's C compiler. The files' hashes are printed, to
    compare one platform's with another's."""
    work = fresh(a.work)
    with open(os.path.join(work, "eb.c"), "w") as f:
        f.write(EMIT_BACKENDS_SRC)
    sh([os.path.join(a.bin, "koicc"), "--koi-emit=gen", "eb.c"], cwd=work)
    want = {
        "eb.koi.c": ["#ifdef KOI_VULKAN", "#ifdef KOI_METAL", "#ifdef KOI_GLES30", "#ifdef __KOI_BACKEND_CPU__",
                     "@vertex", "#version 300 es", "kernel void koi_main"],
        "koi-link.c": ["#ifdef KOI_VULKAN", "#ifdef KOI_METAL", "#ifdef KOI_WEBGPU", "0x07230203"],
    }
    for name, marks in want.items():
        path = os.path.join(work, "gen", name)
        text = open(path).read()
        missing = [m for m in marks if m not in text]
        if missing:
            sys.exit("%s lacks %s" % (name, ", ".join(missing)))
        if "#version 100" in text or "#ifdef KOI_GLES20" in text:
            sys.exit("%s has GLSL ES 1.00, which only programs naming gles20 get" % name)
        print("%s: sha256 %s" % (name, hashlib.sha256(text.encode()).hexdigest()))
    # SPIR-V for each of the three entry points, in Vulkan's section.
    link = open(os.path.join(work, "gen", "koi-link.c")).read()
    if link.count("0x07230203") != 3:
        sys.exit("koi-link.c: expected 3 SPIR-V modules, found %d" % link.count("0x07230203"))
    cc = os.environ.get("CC") or ("cc" if shutil.which("cc") else os.path.join(a.llvm, "bin", "clang"))
    inc = ["-I" + a.include] + (["-idirafter", a.vulkan_include] if a.vulkan_include else [])
    for name in want:
        sh([cc, "-std=c11", "-Wall", "-Werror", "-DKOI_NO_WEBGPU"] + inc +
           ["-c", os.path.join(work, "gen", name), "-o", os.path.join(work, name + ".o")])
    print("PASS")


def cmd_emit(a):
    """M28: koicc --koi-emit writes a library's generated files, which gcc
    and Clang build without koicc (the sources, the files and the runtime's
    koi.c) into a program that runs on Vulkan, OpenGL ES 3.0 and the CPU; and
    koicc links them too (with WebGPU). A generated file whose source changed
    is stale (koicc warns when it builds one), a set missing a device function
    is an error, and a file whose device code fixed 8-byte pointers doesn't
    compile for wasm32."""
    work = fresh(a.work)
    for name, text in EMIT_LIB.items():
        with open(os.path.join(work, name), "w") as f:
            f.write(text)
    koicc = os.path.join(a.bin, "koicc")
    p = lambda *n: [os.path.join(work, x) for x in n]
    gen = os.path.join(work, "gen")
    # (Sources are named as given, like __FILE__: relative here.)
    sh([koicc, "--koi-emit=gen", "scale.c", "offset.c", "items.c"], cwd=work)
    files = p("gen/scale.koi.c", "gen/offset.koi.c", "gen/items.koi.c", "gen/koi-link.c")
    for f in files:
        text = open(f).read()
        if "KOI-NOTE" in text or work in text:
            sys.exit("%s has koicc's note or an absolute path" % f)
    inc = ["-I" + a.include, "-idirafter", a.vulkan_include]
    rt = os.path.join(a.include, "runtime", "koi.c")
    clang = os.path.join(a.llvm, "bin", "clang")
    for cc in ["gcc", clang] if shutil.which("gcc") else [clang]:
        exe = os.path.join(work, "app-" + os.path.basename(cc))
        sh([cc, "-std=c11", "-O2", "-Wall", "-Werror", "-DKOI_NO_WEBGPU"] + inc + p("main.c", "scale.c", "offset.c",
           "items.c") + files + [rt, "-lpthread", "-ldl", "-lm", "-o", exe])
        for backend, name in [("vulkan", "Vulkan"), ("gles30", "OpenGL ES 3.0"), ("cpu", "CPU")]:
            env = adapter_env(dict(os.environ), a.adapter)
            env["KOI_BACKEND"] = backend
            r = subprocess.run([exe], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "")
            if r.returncode != 0 or ("emit: ok (%s)" % name) not in r.stdout:
                sys.exit("expected 'emit: ok (%s)':\n%s" % (name, r.stdout))
    # koicc links the generated files with sources the C compiler built.
    objs = []
    for src in ("scale.c", "offset.c", "items.c"):
        objs.append(os.path.join(work, src + ".o"))
        sh(["gcc" if shutil.which("gcc") else clang, "-std=c11", "-c"] + inc + p(src) + ["-o", objs[-1]])
    exe = os.path.join(work, "app-koicc")
    sh([koicc, "-O2"] + p("main.c") + objs + files + ["-o", exe])
    env = adapter_env(dict(os.environ), a.adapter)
    r = subprocess.run([exe], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.returncode != 0 or "emit: ok (WebGPU)" not in r.stdout:
        sys.exit("expected 'emit: ok (WebGPU)':\n" + r.stdout)
    # Stale files.
    with open(os.path.join(work, "offset.c"), "a") as f:
        f.write("/* changed */\n")
    for f, stale in [("gen/offset.koi.c", True), ("gen/koi-link.c", True), ("gen/scale.koi.c", False)]:
        r = sh([koicc, "-c"] + p(f) + ["-o", os.path.join(work, "x.o")], capture=True)
        if ("is stale" in r.stdout) != stale:
            sys.exit("%s: expected %s stale warning" % (f, "a" if stale else "no"))
    # A set without the file defining offset.
    r = sh([koicc, "--koi-emit=" + os.path.join(work, "gen2")] + p("scale.c"), check=False, capture=True)
    if r.returncode == 0 or "calls device function 'offset', which none of the files given together define" not in r.stdout:
        sys.exit("expected the missing device function to be an error")
    if a.emsdk:
        emcc = os.path.join(a.emsdk, "upstream", "emscripten", "emcc")
        sh([emcc, "-std=c11", "-I" + a.include, "--use-port=emdawnwebgpu", "-c"] + p("gen/scale.koi.c") +
           ["-o", os.path.join(work, "w.o")])
        r = sh([emcc, "-std=c11", "-I" + a.include, "--use-port=emdawnwebgpu", "-c"] + p("gen/items.koi.c") +
               ["-o", os.path.join(work, "w.o")], check=False, capture=True)
        if r.returncode == 0 or "generated for a target where pointers are 8 bytes" not in r.stdout:
            sys.exit("expected items.koi.c not to compile for wasm32")
    print("PASS")


# Two libraries for one runtime (M28): the same file name, generated in the
# same place, each with a hidden kernel 'apply' and a static device function
# 'step', and a printf on the same line with different text.
LIBS_SRC = """#include <stdio.h>
#include <koi.h>
__device__ static float step(float v) { return v OP; }
__compute__ koi_workgroup_size(64, 1, 1) void apply(float *p, int n) {
  int i = (int)koi_global_id.x;
  if (i < n) p[i] = step(p[i]);
  if (i == 0) printf("LIB: TEXT %d\\n", n);
}
__attribute__((visibility("default"))) int LIB_run(float *v, int n, koi_context **used) {
  koi_context *c;
  if (koi_init_shared(&c) != KOI_SUCCESS) return 1;
  koi_dptr(float) d;
  size_t bytes = (size_t)n * sizeof *v;
  int bad = koi_malloc(&d, bytes) || koi_memcpy(d, v, bytes) || koi_launch(apply, koi_dim3_make(1, 1, 1), d, n) ||
            koi_memcpy(v, d, bytes) || koi_free(d);
  *used = c;
  return bad;
}
"""

LIBS_MAIN = """#include <koi.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
int liba_run(float *v, int n, koi_context **used);
int libb_run(float *v, int n, koi_context **used);
static float vb[4] = {1, 2, 3, 4};
static koi_context *cb;
static int bad_b;
static void *run_b(void *arg) { (void)arg; bad_b = libb_run(vb, 4, &cb); return 0; }
int main(int argc, char **argv) {
  int own = argc > 1 && !strcmp(argv[1], "own");
  koi_context *ctx = NULL;
  if (own && koi_init(NULL, &ctx) != KOI_SUCCESS) { printf("koi_init: %s\\n", koi_get_error_string()); return 1; }
  float va[4] = {1, 2, 3, 4};
  koi_context *ca;
  if (liba_run(va, 4, &ca)) { printf("liba: %s\\n", koi_get_error_string()); return 1; }
  /* The program's context: libb on another thread finds it there too. */
  if (own) {
    pthread_t t;
    pthread_create(&t, 0, run_b, 0);
    pthread_join(t, 0);
  } else run_b(0);
  if (bad_b) { printf("libb failed\\n"); return 1; }
  for (int i = 0; i < 4; ++i)
    if (va[i] != (float)(i + 1) + 1.0f || vb[i] != (float)(i + 1) * 3.0f) {
      printf("wrong at %d: %g %g\\n", i, va[i], vb[i]);
      return 1;
    }
  if (own ? ca != ctx || cb != ctx || koi_get_context() != ctx : ca != cb || koi_get_context() != ca) {
    printf("libraries used other contexts\\n");
    return 1;
  }
  printf("libs: ok (%s)\\n", own ? "the program's context" : "a shared context");
  return 0;
}
"""


def cmd_libs(a):
    """M28: two libraries generated separately, from files of the same name
    in the same place with a hidden kernel of the same name, are shared
    libraries of one program with one runtime. They use the program's
    context (on its thread and another), or share one they make; their
    kernels and printf formats stay apart. A generated file doesn't build
    with a koi.h of another ABI, and a runtime of another ABI stops the
    program with the library named."""
    work = fresh(a.work)
    koicc = os.path.join(a.bin, "koicc")
    src = os.path.join(work, "src")
    os.makedirs(src)
    libs = {"liba": ("+ 1.0f", "plus one"), "libb": ("* 3.0f", "times three")}
    for lib, (op, text) in libs.items():
        code = LIBS_SRC.replace("OP", op).replace("TEXT", text).replace("LIB", lib)
        with open(os.path.join(src, "lib.c"), "w") as f:
            f.write(code)
        sh([koicc, "--koi-emit=" + lib, "lib.c"], cwd=src)
        with open(os.path.join(src, lib, "lib.c"), "w") as f:
            f.write(code)
    with open(os.path.join(work, "main.c"), "w") as f:
        f.write(LIBS_MAIN)
    cc = "gcc" if shutil.which("gcc") else os.path.join(a.llvm, "bin", "clang")
    inc = ["-I" + a.include, "-idirafter", a.vulkan_include]
    flags = ["-std=c11", "-O2", "-Wall", "-Werror", "-DKOI_NO_WEBGPU"]

    def build(tag, include):
        sos = []
        for lib in libs:
            d = os.path.join(src, lib)
            sos.append(os.path.join(work, tag, lib + ".so"))
            os.makedirs(os.path.dirname(sos[-1]), exist_ok=True)
            sh([cc] + flags + inc + ["-shared", "-fPIC", "-fvisibility=hidden", os.path.join(d, "lib.c"),
                os.path.join(d, "lib.koi.c"), os.path.join(d, "koi-link.c"), "-o", sos[-1]])
        exe = os.path.join(work, tag, "app")
        sh([cc] + flags + ["-I" + include, "-idirafter", a.vulkan_include, "-rdynamic",
            os.path.join(work, "main.c"), os.path.join(a.include, "runtime", "koi.c")] + sos +
           ["-Wl,-rpath," + os.path.dirname(exe), "-lpthread", "-ldl", "-lm", "-o", exe])
        return exe

    exe = build("ok", a.include)
    for backend in ("vulkan", "gles30", "cpu"):
        for mode in ("own", "shared"):
            env = adapter_env(dict(os.environ), a.adapter)
            env["KOI_BACKEND"] = backend
            r = subprocess.run([exe, mode], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            print("%s %s: %s" % (backend, mode, r.stdout.strip()))
            want = "libs: ok (%s)" % ("the program's context" if mode == "own" else "a shared context")
            if r.returncode != 0 or want not in r.stdout or "liba: plus one 4" not in r.stdout or \
                    "libb: times three 4" not in r.stdout:
                sys.exit("expected '%s' and both libraries' printf" % want)
    # Another ABI: a koi.h whose KOI__ABI_VERSION differs.
    other = os.path.join(work, "other")
    os.makedirs(other)
    with open(os.path.join(a.include, "koi.h")) as f:
        h = f.read()
    m = re.search(r"^#define KOI__ABI_VERSION (\d+)$", h, re.M)
    abi = int(m.group(1))
    with open(os.path.join(other, "koi.h"), "w") as f:
        f.write(h[:m.start()] + "#define KOI__ABI_VERSION %d" % (abi + 1) + h[m.end():])
    r = sh([cc] + flags + ["-I" + other, "-c", os.path.join(src, "liba", "lib.koi.c"), "-o",
                           os.path.join(work, "x.o")], check=False, capture=True)
    if r.returncode == 0 or "the Koi code of lib.c was generated for Koi's runtime ABI %d" % abi not in r.stdout:
        sys.exit("expected the generated file not to build with another ABI's koi.h")
    exe = build("abi", other)
    r = subprocess.run([exe, "own"], env=adapter_env(dict(os.environ), a.adapter), text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(r.stdout)
    if r.returncode == 0 or ("the Koi code of lib.c was built for runtime ABI %d, and this runtime is ABI %d"
                             % (abi, abi + 1)) not in r.stdout:
        sys.exit("expected a runtime of another ABI to stop the program")
    print("PASS")


# A Koi library shipped with its generated files (M28's done check): a
# CMake project whose library has a kernel and a draw, generated with
# koi_generate into the source tree.
SHIP_PROJECT = {
    "CMakeLists.txt": """cmake_minimum_required(VERSION 3.20)
project(ship C)
if(APPLE)
  enable_language(OBJC) # the runtime with Metal is koi.m
endif()
include(${KOI_CMAKE}/KoiGenerate.cmake)
add_library(shapes STATIC src/fill.c src/draw.c)
target_include_directories(shapes PUBLIC include)
koi_generate(shapes SOURCES src/fill.c src/draw.c OUTPUT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/gen)
add_executable(app app/main.c ${KOI_RUNTIME})
target_include_directories(app PRIVATE ${KOI_INCLUDE_DIR})
target_link_libraries(app shapes ${APP_LIBS})
""",
    "include/shapes.h": """#include <koi.h>
koi_result shapes_fill(koi_dptr(float) out, int n);
koi_result shapes_draw(koi_texture *target);
""",
    "src/params.h": "#define SCALE 3.0f\n",
    "src/fill.c": """#include "shapes.h"
#include "params.h"
__compute__ koi_workgroup_size(64, 1, 1) void shapes_fill_k(float *out, int n) {
  int i = (int)koi_global_id.x;
  if (i < n) out[i] = (float)i * SCALE;
}
koi_result shapes_fill(koi_dptr(float) out, int n) {
  return koi_launch(shapes_fill_k, koi_dim3_make((unsigned)(n + 63) / 64, 1, 1), out, n);
}
""",
    "src/draw.c": """#include "shapes.h"
typedef struct { koi_f32_4 pos __position__; } shapes_v;
__vertex__ shapes_v shapes_vs(void) {
  int i = (int)koi_vertex_index;
  float x = i == 1 ? 2.0f : 0.0f, y = i == 2 ? 2.0f : 0.0f;
  shapes_v o;
  o.pos = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, 0.5f, 1.0f);
  return o;
}
__fragment__ koi_f32_4 shapes_fs(shapes_v in) { return koi_f32_4_make(1.0f, 0.5f, 0.0f, 1.0f); }
koi_result shapes_draw(koi_texture *target) {
  return koi_draw(shapes_vs, shapes_fs, koi_draw_config(.color = {{target, .clear = 1}}, .vertex_count = 3), (), ());
}
""",
    "app/main.c": """#include <shapes.h>
#include <stdio.h>
#define CHECK(x) do { if ((x) != KOI_SUCCESS) { printf("%s: %s\\n", #x, koi_get_error_string()); return 1; } } while (0)
int main(void) {
  koi_context *c;
  CHECK(koi_init_shared(&c));
  enum { N = 100 };
  float h[N];
  koi_dptr(float) d;
  CHECK(koi_malloc(&d, sizeof h));
  CHECK(shapes_fill(d, N));
  CHECK(koi_memcpy(h, d, sizeof h));
  printf("fill: %g\\n", h[10]);
  if (koi_context_get_backend(c) != KOI_BACKEND_CPU) {
    koi_texture *t;
    unsigned char px[8 * 8 * 4];
    CHECK(koi_texture_create(koi_texture_desc(.width = 8, .height = 8), &t));
    CHECK(shapes_draw(t));
    CHECK(koi_texture_read(t, 0, 0, px, 0));
    printf("draw: %d %d %d %d\\n", px[0], px[1], px[2], px[3]);
    koi_texture_destroy(t);
  }
  printf("ship: ok (%s)\\n", koi_backend_name(koi_context_get_backend(c)));
  return 0;
}
""",
}


def cmd_ship(a):
    """M28's done check: a library's author builds it with CMake and
    koi_generate, which writes the generated files into the source tree and
    regenerates them when a source's header changes. A consumer builds that
    tree with gcc and the system's Clang, without koicc, Koi's LLVM or
    glslang, and it runs on WebGPU, Vulkan, OpenGL ES 3.0 and the CPU."""
    work = fresh(a.work)
    proj = os.path.join(work, "proj")
    for name, text in SHIP_PROJECT.items():
        os.makedirs(os.path.dirname(os.path.join(proj, name)), exist_ok=True)
        with open(os.path.join(proj, name), "w") as f:
            f.write(text)
    src_root = a.include  # the Koi source tree: koi.h, runtime/, cmake/
    webgpu = bool(a.webgpu_include)
    cflags = "-idirafter %s" % a.vulkan_include + (" -idirafter %s" % a.webgpu_include if webgpu else " -DKOI_NO_WEBGPU")
    libs = ";".join(a.link + ["pthread", "dl", "m"])
    backends = (["webgpu"] if webgpu else []) + ["vulkan", "gles30", "cpu"]

    def configure(src, build, cc, koicc):
        sh(["cmake", "-S", src, "-B", build, "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_COMPILER=" + cc,
            "-DCMAKE_C_FLAGS=" + cflags, "-DKOI_CMAKE=" + os.path.join(src_root, "cmake"),
            "-DKOI_RUNTIME=" + os.path.join(src_root, "runtime", "koi.c"), "-DKOI_INCLUDE_DIR=" + src_root,
            "-DKOI_KOICC=" + koicc, "-DAPP_LIBS=" + libs])

    def build(b):
        return sh(["cmake", "--build", b, "--parallel"], capture=True).stdout

    def run_all(b, fill):
        for backend in backends:
            env = adapter_env(dict(os.environ), a.adapter)
            env["KOI_BACKEND"] = backend
            r = subprocess.run([os.path.join(b, "app")], env=env, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT)
            print("%s: %s" % (backend, " | ".join(r.stdout.strip().splitlines())))
            if r.returncode != 0 or "ship: ok" not in r.stdout or "fill: %s\n" % fill not in r.stdout or \
                    (backend != "cpu" and "draw: 255 128 0 255" not in r.stdout):
                sys.exit("expected the library to run on %s" % backend)

    # The author: koicc writes proj/gen.
    author = os.path.join(work, "author")
    configure(proj, author, "gcc" if shutil.which("gcc") else "cc", os.path.join(a.bin, "koicc"))
    out = build(author)
    if "Generating the Koi code of shapes" not in out:
        sys.exit("expected koi_generate to run koicc")
    for g in ("fill.koi.c", "draw.koi.c", "koi-link.c"):
        if not os.path.exists(os.path.join(proj, "gen", g)):
            sys.exit("expected gen/" + g)
    run_all(author, "30")
    if "Generating" in build(author):
        sys.exit("expected nothing to regenerate")
    with open(os.path.join(proj, "src", "params.h"), "w") as f:
        f.write("#define SCALE 5.0f\n")
    if "Generating the Koi code of shapes" not in build(author):
        sys.exit("expected a changed header to regenerate the files")
    run_all(author, "50")
    # Consumers: the tree as shipped, without koicc.
    shipped = os.path.join(work, "shipped")
    shutil.copytree(proj, shipped)
    clangs = sorted(glob.glob("/usr/bin/clang-[0-9]*"), key=lambda p: int(re.sub(r"\D", "", p) or 0))
    system_clang = shutil.which("clang") or (clangs[-1] if clangs else "")
    compilers = [c for c in [shutil.which("gcc"), system_clang] if c]
    if not compilers:
        sys.exit("no gcc or system clang")
    for cc in compilers:
        b = os.path.join(work, "consumer-" + os.path.basename(cc))
        configure(shipped, b, cc, "")
        if "Generating" in build(b):
            sys.exit("expected the consumer build to use the shipped files")
        run_all(b, "50")
    print("PASS")


SIMD_VARIANTS = {  # name -> (expected KOI_SIMD, compiler, flags)
    "sse2": ("sse2", "clang", []),
    "sse41": ("sse4.1", "clang", ["-msse4.1", "-mssse3"]),
    "avx2": ("sse4.1+f16c", "clang", ["-march=x86-64-v3"]),
    "gcc": ("sse2", "gcc", []),
    "gcc-v3": ("sse4.1+f16c", "gcc", ["-march=x86-64-v3"]),
    "neon": ("neon+neon", "aarch64", []),
    "neon-fp16": ("neon+neon-fp16", "aarch64", ["-march=armv8.2-a+fp16"]),
    "wasm": ("simd128", "emcc", ["-msimd128"]),
}


def cmd_header(a):
    """koi.h as a single header (M16): user code compiles cleanly under strict
    flags, the implementation compiles without warnings in strict C11 with no
    feature macros (M28: any compiler builds the runtime), natively with Clang
    and gcc for every set of backends and for wasm, and including the header
    twice with KOI_IMPLEMENTATION defines everything once."""
    work = fresh(a.work)
    user = os.path.join(work, "user.c")
    with open(user, "w") as f:
        f.write("#include <koi.h>\n#include <koi.h>\n"
                "int main(void) { koi_f32_4 v = koi_f32_4_splat(1.0f); return (int)koi_f32_4_dot(v, v) - 4; }\n")
    twice = os.path.join(work, "twice.c")
    with open(twice, "w") as f:
        f.write("#define KOI_IMPLEMENTATION\n#include <koi.h>\n#include <koi.h>\n")
    inc = ["-I" + a.include, "-idirafter", a.webgpu_include]
    impl = ["-DKOI_IMPLEMENTATION", "-O2", "-Wall", "-Wextra", "-Werror", "-x", "c", "-c", "/dev/null", "-include",
            os.path.join(a.include, "koi.h")]
    # The GPU backends a build can leave out (koicc's KOI_NO_<NAME>), each
    # set's unused helpers included.
    sets = [[], ["-DKOI_NO_WEBGPU"], ["-DKOI_NO_GLES20"],
            ["-DKOI_NO_WEBGPU", "-DKOI_NO_GLES20"], ["-DKOI_NO_WEBGPU", "-DKOI_NO_CPU"]]
    sets += [["-DKOI_NO_VULKAN"], ["-DKOI_NO_WEBGPU", "-DKOI_NO_VULKAN"],
             ["-DKOI_NO_WEBGPU", "-DKOI_NO_VULKAN", "-DKOI_NO_GLES20"]] if platform.system() != "Darwin" else \
            [["-DKOI_NO_METAL"], ["-DKOI_NO_WEBGPU", "-DKOI_NO_METAL", "-DKOI_NO_GLES20"]]
    clang = os.path.join(a.llvm, "bin", "clang")
    # On macOS the implementation is Objective-C (Metal), as koicc builds it;
    # there gcc is Apple's clang, so only the pinned one is run.
    mac = platform.system() == "Darwin"
    lang = ["-x", "objective-c"] if mac else []
    native_impl = [x if x != "c" else ("objective-c" if mac else "c") for x in impl]
    compilers = [clang] + (["gcc"] if shutil.which("gcc") and not mac else [])
    # Every compile at once, each to its own object (about 30 compiles of
    # the whole runtime: one after another, they were the suite's longest
    # test).
    cmds = []
    def out(name):
        return ["-o", os.path.join(work, "%d-%s" % (len(cmds), name))]
    for cc in compilers:
        for std in ("-std=c11", "-std=gnu17"):
            cmds.append([cc, std, "-Wall", "-Wextra", "-Werror"] + inc + ["-c", user] + out("u.o"))
        for std in ("-std=c11", "-std=gnu17"):
            cmds.append([cc, std] + inc + native_impl + out("impl.o"))
        for s in sets:
            cmds.append([cc, "-std=c11"] + s + inc + native_impl + out("impl.o"))
        cmds.append([cc, "-std=c11", "-Werror"] + inc + lang + ["-c", twice] + out("twice.o"))
        # The installed runtime file, as a build without koicc compiles it.
        rt = os.path.join(a.include, "runtime", "koi.m" if mac else "koi.c")
        cmds.append([cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-I" + a.include] + inc + ["-c", rt] + out("rt.o"))
    if a.emsdk:
        emcc = os.path.join(a.emsdk, "upstream", "emscripten", "emcc")
        for s in ([], ["-DKOI_NO_WEBGPU"]):
            cmds.append([emcc, "-std=c11", "--use-port=emdawnwebgpu", "-I" + a.include] + s + impl +
                        out("impl-wasm.o"))
    sh_all(cmds)
    print("PASS")


def cmd_simd(a):
    """koi.h's vector math with SIMD against plain C, bit for bit (M15):
    tests/simd built for one variant (--variant), run natively, under qemu or
    in node. --include is the directory holding koi.h (the source tree)."""
    expect, cc_kind, flags = SIMD_VARIANTS[a.variant]
    work = fresh(a.work)
    src = os.path.join(a.include, "tests", "simd")
    # WebGPU headers for ops.c (koi.h): Dawn's, or emdawnwebgpu's under Emscripten
    webgpu = ["--use-port=emdawnwebgpu"] if cc_kind == "emcc" else ["-idirafter", a.webgpu_include]
    flags = ["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-fwrapv",
             "-I" + a.include] + flags
    link = ["-lm"]
    run = []
    exe = os.path.join(work, "simd")
    if cc_kind == "clang":
        cc = [os.path.join(a.llvm, "bin", "clang")]
    elif cc_kind == "gcc":
        cc = ["gcc"]
    elif cc_kind == "aarch64" and platform.machine() in ("arm64", "aarch64"):
        cc = [os.path.join(a.llvm, "bin", "clang")]  # natively
        if not any(f.startswith("-march") for f in flags):
            flags = flags + ["-march=armv8-a"]  # Apple Silicon's default CPU has FP16
    elif cc_kind == "aarch64":
        r = os.path.join(a.arm64, "root")
        lib, gcc = os.path.join(r, "usr", "aarch64-linux-gnu", "lib"), os.path.join(r, "usr", "lib", "gcc-cross",
                                                                                 "aarch64-linux-gnu", "current")
        cc = [os.path.join(a.llvm, "bin", "clang"), "--target=aarch64-linux-gnu", "--sysroot=" + r,
              "-isystem", os.path.join(r, "usr", "aarch64-linux-gnu", "include")]
        link = ["-B" + lib, "-L" + lib, "-B" + gcc, "-L" + gcc, "-fuse-ld=lld", "-static", "-lm"]
        run = [os.path.join(r, "usr", "bin", "qemu-aarch64")]
    else:
        emc = os.path.join(a.emsdk, "upstream", "emscripten")
        cc = [os.path.join(emc, "emcc")]
        link = ["-sALLOW_MEMORY_GROWTH"]
        exe += ".js"
        run = [glob.glob(os.path.join(a.emsdk, "node", "*", "bin", "node"))[0]]
    objs = []
    for name, extra in (("simd_ops", []), ("scalar_ops", ["-DKOI_NO_SIMD"])):
        o = os.path.join(work, name + ".o")
        sh(cc + flags + webgpu + extra + ["-DOPS=" + name, "-c", os.path.join(src, "ops.c"), "-o", o])
        objs.append(o)
    sh(cc + flags + [os.path.join(src, "main.c")] + objs + link + ["-o", exe])
    r = sh(run + [exe, expect], check=False, capture=True)
    print(r.stdout)
    assert r.returncode == 0 and "PASS" in r.stdout, "SIMD and plain C results differ"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["run", "errors", "driver", "linkcheck", "example", "backends", "nowebgpu", "webgpulib", "simd",
                                     "header", "emit", "emit-backends", "libs", "ship", "hostgl",
                                     "words"])
    p.add_argument("--variant", choices=sorted(SIMD_VARIANTS), help="simd: what to build")
    p.add_argument("--llvm", default="", help="simd: the LLVM release directory")
    p.add_argument("--arm64", default="", help="simd: tools/fetch-deps.sh arm64's directory")
    p.add_argument("--bin", default="")
    p.add_argument("--tint")
    p.add_argument("--include")
    p.add_argument("--webgpu-include")
    p.add_argument("--vulkan-include", default="", help="emit: the Vulkan headers")
    p.add_argument("--work")
    p.add_argument("--adapter", default="")
    p.add_argument("--koi-backends", default="", help="nowebgpu, webgpulib: koicc's --koi-backends")
    p.add_argument("--link", action="append", default=[], help="webgpulib: a link argument (--link=-lfoo)")
    p.add_argument("--plugin-clang", default="")
    p.add_argument("--emsdk", default="")
    p.add_argument("--node-modules", default="")
    p.add_argument("--browser", choices=["", "chrome", "firefox"], default="")
    p.add_argument("--browser-bin", default="")
    p.add_argument("--toolchain", default="native", choices=["native", "wgpu", "node-jspi", "node-asyncify", "web-jspi", "web-asyncify"])
    p.add_argument("--program", default="", help="run: the program to run")
    p.add_argument("--args", default="", help="run: arguments for the program, one shell-quoted string")
    p.add_argument("--timeout", type=int, default=240, help="seconds to wait for a browser result")
    p.add_argument("--env", action="append", default=[], help="KEY=VALUE for the test program")
    p.add_argument("src", nargs="*")
    a = p.parse_args()
    for kv in a.env:
        k, _, v = kv.partition("=")
        EXTRA_ENV[k] = v
    if a.mode == "run":
        cmd_run(a)
    elif a.mode == "errors":
        a.src = a.src[0]
        cmd_errors(a)
    elif a.mode == "driver":
        cmd_driver(a)
    elif a.mode == "linkcheck":
        cmd_linkcheck(a)
    elif a.mode == "simd":
        cmd_simd(a)
    elif a.mode == "header":
        cmd_header(a)
    elif a.mode == "emit":
        cmd_emit(a)
    elif a.mode == "emit-backends":
        cmd_emit_backends(a)
    elif a.mode == "libs":
        cmd_libs(a)
    elif a.mode == "ship":
        cmd_ship(a)
    elif a.mode == "backends":
        cmd_backends(a)
    elif a.mode == "hostgl":
        cmd_hostgl(a)
    elif a.mode == "words":
        cmd_words(a)
    elif a.mode == "nowebgpu":
        cmd_nowebgpu(a)
    elif a.mode == "webgpulib":
        cmd_webgpulib(a)
    else:
        a.example = a.src[0]
        cmd_example(a)


if __name__ == "__main__":
    main()
