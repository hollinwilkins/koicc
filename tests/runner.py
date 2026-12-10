#!/usr/bin/env python3
"""CWUA test runner, called by CTest.

  runner.py build  --bin DIR --work DIR --toolchain T [--lld-dir D] [--emsdk E] SRC...
      Builds SRC with cwuacc into one program in DIR, for `run --prebuilt`.
      T: native (linked with lld if --lld-dir), node-jspi, node-asyncify,
      web-jspi, web-asyncify.
  runner.py run    --bin DIR --tint TINT --work DIR [--prebuilt DIR] [--adapter A] SRC...
      Runs the program (built first unless --prebuilt; it checks its own
      results and exits non-zero on failure), and validates every WGSL module
      the runtime generated with tint. --wasm runs it in node; --browser
      chrome|firefox --browser-bin B in that browser, headless on its WebGPU,
      through browser/harness.html.
  runner.py diag   --bin DIR --include DIR --webgpu-include DIR SRC
      Runs the device pass in Clang's -verify mode: SRC carries
      // expected-error {{...}} comments.
  runner.py driver --bin DIR --work DIR
      Checks cwuacc's cc compatibility (dependency files, -E, -S, response
      files, multiple sources, exit codes).
  runner.py sample --bin DIR --work DIR SAMPLE_DIR
      Copies a sample project and builds it with `make CC=cwuacc`, then runs it.
"""
import argparse, glob, http.server, json, os, shutil, signal, subprocess, sys, threading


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


def fresh(path):
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


EXTRA_ENV = {}


def adapter_env(env, adapter):
    env.update(EXTRA_ENV)
    if adapter:
        env["CWUA_ADAPTER"] = adapter
    env["CWUA_DEBUG"] = "1"  # print the adapter in the log
    return env


LAVAPIPE_ICD = "/usr/share/vulkan/icd.d/lvp_icd.json"


def directives(src):
    """`// cwua-test: <key> <value>` lines at the top of a test file:
    expect-fail <text>, ldflags <flags>."""
    d = {}
    with open(src) as f:
        for line in f:
            if not line.startswith("// cwua-test:"):
                break
            key, _, val = line[len("// cwua-test:"):].strip().partition(" ")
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


def run_browser(browser, binary, site, env_json, work, timeout):
    """Serves SITE (the built prog.mjs), the harness as /index.html and
    ENV_JSON as /env.json on 127.0.0.1, opens it in a fresh headless BROWSER
    profile and returns the JSON the page posts to /result."""
    pages = {"/index.html": (open(HARNESS, "rb").read(), "text/html"), "/env.json": (env_json, "application/json")}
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


def toolchain(a):
    """native, node-jspi, node-asyncify, web-jspi or web-asyncify."""
    if a.toolchain:
        return a.toolchain
    if a.browser:
        return "web-" + (a.wasm or "jspi")
    if a.wasm:
        return "node-" + a.wasm
    return "native"


def program_path(out, tc):
    return os.path.join(out, "prog" if tc == "native" else "prog.mjs")


def build_program(a, tc, out):
    """Builds a.src with cwuacc for toolchain TC into OUT: each source
    compiled at -O2, then linked."""
    env = dict(os.environ)
    if a.plugin_clang:
        env["CWUA_PLUGIN_CLANG"] = a.plugin_clang
    cwuacc = os.path.join(a.bin, "cwuacc")
    link = directives(a.src[0]).get("ldflags", "").split()
    if tc == "native":
        if a.lld_dir:  # several times faster than GNU ld on Dawn's static library
            link += ["-B" + a.lld_dir, "-fuse-ld=lld"]
    else:
        env["CWUA_HOSTCC"] = os.path.join(a.emsdk, "upstream", "emscripten", "emcc")
        # node builds link at -O1: Binaryen's post-link -O2 passes more than
        # double the link time. Browser builds keep them.
        link += ["-O2" if tc.startswith("web-") else "-O1", "-sEXIT_RUNTIME", "-sALLOW_MEMORY_GROWTH"]
        if tc.startswith("web-"):
            link += ["-sENVIRONMENT=web", "-sEXPORTED_RUNTIME_METHODS=ENV,FS"]
        else:
            link += ["-sENVIRONMENT=node", "-sEXPORTED_RUNTIME_METHODS=ENV"]
        if tc.endswith("asyncify"):
            link.append("-sASYNCIFY")
    objs = []
    for i, src in enumerate(a.src):
        obj = os.path.join(out, f"{i}-{os.path.splitext(os.path.basename(src))[0]}.o")
        sh([cwuacc, "-std=c11", "-O2", "-Wall", "-Werror", "-c", src, "-o", obj], env=env)
        objs.append(obj)
    sh([cwuacc] + objs + link + ["-o", program_path(out, tc)], env=env)


def cmd_build(a):
    build_program(a, toolchain(a), fresh(a.work))
    print("PASS")


def cmd_run(a):
    work = fresh(a.work)
    dump = fresh(os.path.join(work, "wgsl"))
    tc = toolchain(a)
    out = a.prebuilt
    if not out:
        out = os.path.join(work, "bin")
        os.makedirs(out)
        build_program(a, tc, out)
    exe = program_path(out, tc)
    expect_fail = directives(a.src[0]).get("expect-fail")
    env = dict(os.environ)
    if a.browser:
        penv = dict(EXTRA_ENV, CWUA_DEBUG="1", CWUA_DUMP_WGSL="/wgsl")
        res = run_browser(a.browser, a.browser_bin, out, json.dumps(penv).encode(), work, a.timeout)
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
    elif a.wasm:
        # Run in node with Dawn's `webgpu` package. The adapter is chosen by
        # node's Vulkan drivers, not CWUA_ADAPTER.
        env = adapter_env(env, "")
        if a.adapter == "cpu":
            env["VK_DRIVER_FILES"] = LAVAPIPE_ICD
        env["CWUA_DUMP_WGSL"] = dump
        env["CWUA_NODE_MODULES"] = a.node_modules
        node = glob.glob(os.path.join(a.emsdk, "node", "*", "bin", "node"))[0]
        run_mjs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wasm", "run.mjs")
        run_program([node, "--experimental-wasm-jspi", run_mjs, exe], env, expect_fail)
    else:
        env = adapter_env(env, a.adapter)
        env["CWUA_DUMP_WGSL"] = dump
        run_program([exe], env, expect_fail)
    mods = sorted(glob.glob(os.path.join(dump, "*.wgsl")))
    for m in mods:
        sh([a.tint, "--format", "wgsl", "-o", os.devnull, m])
    print(f"PASS ({len(mods)} WGSL modules validated)")


def cmd_diag(a):
    sh([os.path.join(a.bin, "cwua-device"), "-w", "-ferror-limit=0", "-Xclang", "-verify", "-I", a.include,
        "-idirafter", a.webgpu_include, "-x", "c", a.src])
    print("PASS")


def cmd_driver(a):
    work = fresh(a.work)
    cc = os.path.join(a.bin, "cwuacc")
    src = os.path.join(work, "src")
    os.makedirs(src)

    def write(name, text):
        with open(os.path.join(src, name), "w") as f:
            f.write(text)

    write("k.h", "#include <cwua.h>\n__compute__ cw_workgroup_size(1, 1, 1) void k(int *p);\n")
    write("k.c", '#include "k.h"\n__compute__ cw_workgroup_size(1, 1, 1) void k(int *p) { p[0] = 7; }\n')
    write("main.c", '#include "k.h"\n#include <stdio.h>\nint main(void) {\n'
          '  int *d, h = 0;\n  if (cw_init_default(NULL)) return 2;\n'
          '  cw_malloc((void **)&d, 4);\n  cw_launch(k, cw_dim3_make(1, 1, 1), d);\n'
          '  cw_memcpy(&h, d, 4);\n  printf("h=%d\\n", h);\n  return h != 7;\n}\n')
    write("bad.c", "#include <cwua.h>\n__device__ double f(double x) { return x; }\n")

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
    assert "cw_launch" not in r.stdout and "void k(int *p)" in r.stdout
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

    # A device-pass error fails the compile and leaves no object behind.
    bad_obj = os.path.join(work, "bad.o")
    r = sh([cc, "-c", os.path.join(src, "bad.c"), "-o", bad_obj], check=False, capture=True)
    assert r.returncode != 0 and "'double' is not supported" in r.stdout, r.stdout
    assert not os.path.exists(bad_obj)
    print("PASS")


def cmd_sample(a):
    work = os.path.join(fresh(a.work), os.path.basename(a.sample.rstrip("/")))
    shutil.copytree(a.sample, work)
    sh(["make", "-j4", "CC=" + os.path.join(a.bin, "cwuacc")], cwd=work)
    sh(["make", "run"], cwd=work, env=adapter_env(dict(os.environ), a.adapter))
    print("PASS")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["build", "run", "diag", "driver", "sample"])
    p.add_argument("--bin", required=True)
    p.add_argument("--tint")
    p.add_argument("--include")
    p.add_argument("--webgpu-include")
    p.add_argument("--work")
    p.add_argument("--adapter", default="")
    p.add_argument("--plugin-clang", default="")
    p.add_argument("--wasm", choices=["", "jspi", "asyncify"], default="")
    p.add_argument("--emsdk", default="")
    p.add_argument("--node-modules", default="")
    p.add_argument("--browser", choices=["", "chrome", "firefox"], default="")
    p.add_argument("--browser-bin", default="")
    p.add_argument("--toolchain", default="", choices=["", "native", "node-jspi", "node-asyncify", "web-jspi", "web-asyncify"])
    p.add_argument("--prebuilt", default="", help="run: the program from `build` in this directory")
    p.add_argument("--lld-dir", default="", help="directory holding ld.lld, for native links")
    p.add_argument("--timeout", type=int, default=240, help="seconds to wait for a browser result")
    p.add_argument("--env", action="append", default=[], help="KEY=VALUE for the test program")
    p.add_argument("src", nargs="*")
    a = p.parse_args()
    for kv in a.env:
        k, _, v = kv.partition("=")
        EXTRA_ENV[k] = v
    if a.mode == "build":
        cmd_build(a)
    elif a.mode == "run":
        cmd_run(a)
    elif a.mode == "diag":
        a.src = a.src[0]
        cmd_diag(a)
    elif a.mode == "driver":
        cmd_driver(a)
    else:
        a.sample = a.src[0]
        cmd_sample(a)


if __name__ == "__main__":
    main()
