#!/usr/bin/env python3
"""CWUA test runner, called by CTest.

  runner.py run    --bin DIR --tint TINT --work DIR [--adapter A] [--plugin-clang C] SRC...
      Builds SRC with cwuacc into one program, runs it (it checks its own
      results and exits non-zero on failure), and validates every WGSL module
      the runtime generated with tint.
  runner.py diag   --bin DIR --include DIR --webgpu-include DIR SRC
      Runs the device pass in Clang's -verify mode: SRC carries
      // expected-error {{...}} comments.
  runner.py driver --bin DIR --work DIR
      Checks cwuacc's cc compatibility (dependency files, -E, -S, response
      files, multiple sources, exit codes).
  runner.py sample --bin DIR --work DIR SAMPLE_DIR
      Copies a sample project and builds it with `make CC=cwuacc`, then runs it.
"""
import argparse, glob, os, shutil, subprocess, sys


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


def cmd_run(a):
    work = fresh(a.work)
    dump = fresh(os.path.join(work, "wgsl"))
    env = dict(os.environ)
    if a.plugin_clang:
        env["CWUA_PLUGIN_CLANG"] = a.plugin_clang
    cc = [os.path.join(a.bin, "cwuacc"), "-std=c11", "-O2", "-Wall", "-Werror"]
    d = directives(a.src[0])
    expect_fail = d.get("expect-fail")
    ldflags = d.get("ldflags", "").split()
    if a.wasm:
        # Emscripten build run in node with Dawn's `webgpu` package. The
        # adapter is chosen by node's Vulkan drivers, not CWUA_ADAPTER.
        env["CWUA_HOSTCC"] = os.path.join(a.emsdk, "upstream", "emscripten", "emcc")
        exe = os.path.join(work, "prog.mjs")
        cc += ["-sEXIT_RUNTIME", "-sENVIRONMENT=node", "-sALLOW_MEMORY_GROWTH", "-sEXPORTED_RUNTIME_METHODS=ENV"]
        if a.wasm == "asyncify":
            cc.append("-sASYNCIFY")
        sh(cc + a.src + ldflags + ["-o", exe], env=env)
        env = adapter_env(env, "")
        if a.adapter == "cpu":
            env["VK_DRIVER_FILES"] = LAVAPIPE_ICD
        env["CWUA_DUMP_WGSL"] = dump
        env["CWUA_NODE_MODULES"] = a.node_modules
        node = glob.glob(os.path.join(a.emsdk, "node", "*", "bin", "node"))[0]
        run_mjs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wasm", "run.mjs")
        run_program([node, "--experimental-wasm-jspi", run_mjs, exe], env, expect_fail)
    else:
        exe = os.path.join(work, "prog")
        sh(cc + a.src + ldflags + ["-o", exe], env=env)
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

    write("k.h", "#include <cwua.h>\n__compute__ cwua_workgroup_size(1, 1, 1) void k(int *p);\n")
    write("k.c", '#include "k.h"\n__compute__ cwua_workgroup_size(1, 1, 1) void k(int *p) { p[0] = 7; }\n')
    write("main.c", '#include "k.h"\n#include <stdio.h>\nint main(void) {\n'
          '  int *d, h = 0;\n  if (cwua_init_default(NULL)) return 2;\n'
          '  cwua_malloc((void **)&d, 4);\n  cwua_launch(k, cwua_dim3_make(1, 1, 1), d);\n'
          '  cwua_memcpy(&h, d, 4);\n  printf("h=%d\\n", h);\n  return h != 7;\n}\n')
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
    assert "cwua_launch" not in r.stdout and "void k(int *p)" in r.stdout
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
    p.add_argument("mode", choices=["run", "diag", "driver", "sample"])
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
    p.add_argument("--env", action="append", default=[], help="KEY=VALUE for the test program")
    p.add_argument("src", nargs="*")
    a = p.parse_args()
    for kv in a.env:
        k, _, v = kv.partition("=")
        EXTRA_ENV[k] = v
    if a.mode == "run":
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
