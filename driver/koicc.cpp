// koicc - the Koi compiler driver, a drop-in replacement for cc.
//
// For each C source it compiles, koicc runs:
//   1. the device pass (koi-device): Koi checks, WGSL, a C stub file;
//   2. the host pass: the host compiler on the unmodified source;
//   3. the host compiler on the stub;
//   4. a relocatable link (cc -r) merging both objects into the one object
//      file the build system asked for.
// Linking adds the runtime (the implementation part of koi.h, compiled once
// and cached), the link file (driver/devlink.cpp: each kernel's device code
// resolved across the program's files, and Vulkan kernels compiled to
// SPIR-V) and the libraries of the selected backends: Dawn for WebGPU, which
// is C++, so then it links with the host's C++ driver; otherwise with the C
// compiler.
//
// Environment:
//   KOI_HOSTCC     host C compiler (default: cc)
//   KOI_HOSTCXX    host C++ driver for linking (default: derived from KOI_HOSTCC)
//   KOI_PLUGIN_CLANG  run the device pass as a plugin in this clang binary
//                   instead of the standalone koi-device
//   KOI_CACHE_DIR  where compiled runtimes, link files and SPIR-V are kept
//                   (default: $XDG_CACHE_HOME/koi or ~/.cache/koi)
//   KOI_DUMP_GLSL=DIR  the link step saves each Vulkan kernel's GLSL there
//   KOI_VERBOSE=1  print every command;  KOI_KEEP=1 keep intermediate files
//
// Options of its own:
//   -Xkoi <arg>    pass <arg> to the device pass only
//   --koi-backends=<list>  the backends to compile device code for, from
//                  webgpu, vulkan (Linux; MoltenVK on macOS), metal (macOS), gles30, gles20 and cpu (default: every backend
//                  the target supports but gles20, which is opt-in: GLSL ES
//                  1.00 is emitted only when it is named; "default" in the
//                  list is the defaults, as in default,gles20). A backend
//                  named is strict: generic code it can't run is an error;
//                  "name?" (gles20?) leaves that code out instead, as the
//                  defaults vulkan, metal and gles30 do. Device code is compiled once per
//                  backend with __KOI_BACKEND_<NAME>__ defined; host code
//                  sees __KOI_BACKEND_CPU__ (koi.h's) when cpu is selected.
//                  koi.h is built with KOI_NO_<NAME> for each backend left
//                  out, and its libraries aren't linked. A Koi built
//                  without WebGPU (-DKOI_WEBGPU=OFF) leaves webgpu out
//                  unless --koi-webgpu-include names a webgpu.h.
//   --koi-emit=DIR a.c b.c ...  writes C files any C compiler builds into a
//                  program with the sources and the runtime: DIR/<name>.koi.c
//                  per source and DIR/koi-link.c for the set ("generated
//                  files" below). koicc compiles such files as plain C.
//   --koi-webgpu-lib=dawn|none  (or KOI_WEBGPU_LIB) natively, link Koi's Dawn
//                  (the default) or no WebGPU library, for programs that
//                  link their own (-lwgpu_native, their own Dawn).
//   --koi-webgpu-include=DIR  (or KOI_WEBGPU_INCLUDE) natively, the
//                  directory holding the webgpu/webgpu.h of the library
//                  the program links, instead of Dawn's: used by every
//                  compile and the runtime's, so give it when compiling and
//                  when linking. wgpu-native's (with webgpu/wgpu.h) works.
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <fcntl.h>
#include <glob.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#ifdef __APPLE__
#include <climits>
#include <mach-o/dyld.h>
#endif
#include "devlink.h"
#include "linkcheck.h"

using Args = std::vector<std::string>;

namespace {

bool g_verbose = false;

[[noreturn]] void die(const std::string &msg) {
  fprintf(stderr, "koicc: error: %s\n", msg.c_str());
  exit(1);
}

std::string env(const char *name, const std::string &def = "") {
  const char *v = getenv(name);
  return v && *v ? v : def;
}

bool startsWith(const std::string &s, const char *p) { return s.compare(0, strlen(p), p) == 0; }
bool endsWith(const std::string &s, const char *p) {
  size_t n = strlen(p);
  return s.size() >= n && s.compare(s.size() - n, n, p) == 0;
}

std::string dirName(const std::string &p) {
  size_t i = p.rfind('/');
  return i == std::string::npos ? "." : i == 0 ? "/" : p.substr(0, i);
}
std::string baseName(const std::string &p) {
  size_t i = p.rfind('/');
  return i == std::string::npos ? p : p.substr(i + 1);
}
std::string stripExt(const std::string &p) {
  size_t s = p.rfind('/'), d = p.rfind('.');
  return d == std::string::npos || (s != std::string::npos && d < s) ? p : p.substr(0, d);
}

// Splits on whitespace, honoring '...', "..." and backslash escapes (GCC
// response file syntax).
Args splitWords(const std::string &text) {
  Args out;
  std::string cur;
  bool have = false;
  char q = 0;
  for (size_t i = 0; i < text.size(); ++i) {
    char c = text[i];
    if (c == '\\' && i + 1 < text.size()) {
      cur += text[++i];
      have = true;
    } else if (q) {
      if (c == q) q = 0;
      else cur += c;
    } else if (c == '\'' || c == '"') {
      q = c;
      have = true;
    } else if (isspace((unsigned char)c)) {
      if (have) out.push_back(cur);
      cur.clear();
      have = false;
    } else {
      cur += c;
      have = true;
    }
  }
  if (have) out.push_back(cur);
  return out;
}

void expandResponseFiles(Args &args, int depth = 0) {
  if (depth > 16) die("response files nested too deeply");
  Args out;
  bool any = false;
  for (auto &a : args) {
    if (a.size() > 1 && a[0] == '@') {
      std::ifstream f(a.substr(1));
      if (!f) { // gcc keeps an unreadable @file as a literal argument
        out.push_back(a);
        continue;
      }
      std::stringstream ss;
      ss << f.rdbuf();
      for (auto &w : splitWords(ss.str())) out.push_back(w);
      any = true;
    } else
      out.push_back(a);
  }
  args = out;
  if (any) expandResponseFiles(args, depth + 1);
}

int run(const Args &cmd) {
  if (g_verbose) {
    for (size_t i = 0; i < cmd.size(); ++i) fprintf(stderr, "%s%s", i ? " " : "+ ", cmd[i].c_str());
    fprintf(stderr, "\n");
  }
  std::vector<char *> argv;
  for (auto &a : cmd) argv.push_back(const_cast<char *>(a.c_str()));
  argv.push_back(nullptr);
  pid_t pid = fork();
  if (pid < 0) die("fork failed");
  if (pid == 0) {
    execvp(argv[0], argv.data());
    fprintf(stderr, "koicc: error: cannot run %s: %s\n", argv[0], strerror(errno));
    _exit(127);
  }
  int st;
  while (waitpid(pid, &st, 0) < 0)
    if (errno != EINTR) die("waitpid failed");
  if (WIFEXITED(st)) return WEXITSTATUS(st);
  return 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
}

// Like run, with the command's stderr also returned in err.
int runStderr(const Args &cmd, const std::string &errFile, std::string &err) {
  if (g_verbose) {
    for (size_t i = 0; i < cmd.size(); ++i) fprintf(stderr, "%s%s", i ? " " : "+ ", cmd[i].c_str());
    fprintf(stderr, "\n");
  }
  std::vector<char *> argv;
  for (auto &a : cmd) argv.push_back(const_cast<char *>(a.c_str()));
  argv.push_back(nullptr);
  pid_t pid = fork();
  if (pid < 0) die("fork failed");
  if (pid == 0) {
    FILE *f = fopen(errFile.c_str(), "w");
    if (f) dup2(fileno(f), 2);
    execvp(argv[0], argv.data());
    fprintf(stderr, "koicc: error: cannot run %s: %s\n", argv[0], strerror(errno));
    _exit(127);
  }
  int st;
  while (waitpid(pid, &st, 0) < 0)
    if (errno != EINTR) die("waitpid failed");
  std::ifstream f(errFile);
  std::stringstream ss;
  ss << f.rdbuf();
  err = ss.str();
  if (WIFEXITED(st)) return WEXITSTATUS(st);
  return 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
}

void runOrExit(const Args &cmd) {
  int rc = run(cmd);
  if (rc) exit(rc);
}

std::string runCapture(const Args &cmd) {
  std::string line;
  for (auto &a : cmd) line += "'" + a + "' ";
  FILE *p = popen(line.c_str(), "r");
  if (!p) die("cannot run " + cmd[0]);
  std::string out;
  char buf[4096];
  size_t n;
  while ((n = fread(buf, 1, sizeof buf, p)) > 0) out.append(buf, n);
  if (pclose(p) != 0) die("'" + line + "' failed");
  return out;
}

// ------------------------------------------------------------- configuration
struct Config {
  std::string device, plugin, resourceDir, include, webgpuInclude, libdir, wasmLibdir;
  std::string angleDir; // macOS: ANGLE's libEGL and libGLESv2, found by programs through an rpath
  // Linux: vkd3d-proton (D3D12 on Vulkan): include/ for koi.h, and lib/,
  // which programs find through an rpath. Empty: no d3d12 backend.
  std::string d3d12Dir;
  std::string dxc; // DXC's libdxcompiler, for the link step (d3d12)
  std::string vkd3d; // vkd3d-shader's library, for the link step (d3d11)
  // Linux: DXVK (D3D11 on Vulkan): include/dxvk for koi.h, and lib/ (with
  // SDL3 beside it), which programs find through an rpath. Empty: no d3d11
  // backend.
  std::string d3d11Dir;
  // linkLibs: always; webgpuLibs: with WebGPU (Dawn). webgpuInclude is
  // empty in a Koi built without WebGPU.
  Args linkLibs, webgpuLibs, extraInclude; // extraInclude: native headers beside WebGPU's (Vulkan)
};

std::string selfPath() {
#ifdef __APPLE__
  char buf[PATH_MAX], real[PATH_MAX];
  uint32_t size = sizeof buf;
  if (_NSGetExecutablePath(buf, &size) != 0 || !realpath(buf, real)) die("cannot locate the koicc executable");
  return real;
#else
  char buf[4096];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
  if (n <= 0) die("cannot locate the koicc executable");
  buf[n] = 0;
  return buf;
#endif
}

Config loadConfig() {
  std::string dir = dirName(selfPath());
  std::string path = dir + "/koicc.cfg";
  std::ifstream f(path);
  if (!f) die("cannot read " + path);
  std::map<std::string, std::string> kv;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    kv[line.substr(0, eq)] = line.substr(eq + 1);
  }
  auto pathOf = [&](const char *key) {
    std::string v = kv[key];
    if (v.empty()) die(std::string("missing '") + key + "' in " + path);
    return v[0] == '/' ? v : dir + "/" + v;
  };
  Config c;
  c.device = pathOf("device");
  c.plugin = pathOf("plugin");
  c.resourceDir = pathOf("resource_dir");
  c.include = pathOf("include");
  if (!kv["webgpu_include"].empty()) c.webgpuInclude = pathOf("webgpu_include");
  c.libdir = pathOf("libdir");
  if (!kv["wasm_libdir"].empty()) c.wasmLibdir = pathOf("wasm_libdir");
  if (!kv["angle_dir"].empty()) c.angleDir = pathOf("angle_dir");
  if (!kv["d3d12_dir"].empty()) c.d3d12Dir = pathOf("d3d12_dir");
  if (!kv["dxc"].empty()) c.dxc = pathOf("dxc");
  if (!kv["vkd3d_shader"].empty()) c.vkd3d = pathOf("vkd3d_shader");
  if (!kv["d3d11_dir"].empty()) c.d3d11Dir = pathOf("d3d11_dir");
  c.linkLibs = splitWords(kv["link_libs"]);
  c.webgpuLibs = splitWords(kv["webgpu_libs"]);
  for (auto &p : splitWords(kv["extra_include"])) c.extraInclude.push_back(p[0] == '/' ? p : dir + "/" + p);
  return c;
}

// ------------------------------------------------------------- arguments
// Options whose value is the next argument.
bool takesValue(const std::string &a) {
  static const char *const opts[] = {
      "-o", "-I", "-D", "-U", "-include", "-imacros", "-isystem", "-idirafter", "-iquote", "-iprefix",
      "-iwithprefix", "-iwithprefixbefore", "-isysroot", "-x", "-MF", "-MT", "-MQ", "-L", "-l", "-Xlinker",
      "-Xpreprocessor", "-Xassembler", "-Xclang", "-Xkoi", "-target", "-arch", "-u", "-T", "-z", "-e",
      "--sysroot", "-aux-info", "--param", "-G", "-B", "-specs", "-wrapper",
      // Emscripten link options
      "--pre-js", "--post-js", "--js-library", "--preload-file", "--embed-file", "--shell-file",
      "--extern-pre-js", "--extern-post-js", nullptr};
  for (int i = 0; opts[i]; ++i)
    if (a == opts[i]) return true;
  return false;
}

// Emscripten settings that change code generation, so emcc needs them when
// compiling as well as when linking.
bool emccCompileSetting(const std::string &a) {
  static const char *const names[] = {"SUPPORT_LONGJMP", "DISABLE_EXCEPTION_CATCHING", "WASM_LEGACY_EXCEPTIONS",
                                      "MEMORY64",        "SHARED_MEMORY",              "WASM_WORKERS",
                                      "USE_PTHREADS",    "RELOCATABLE",                "MAIN_MODULE",
                                      "SIDE_MODULE",     nullptr};
  if (!startsWith(a, "-s")) return false;
  std::string name = a.substr(2, a.find('=') == std::string::npos ? std::string::npos : a.find('=') - 2);
  for (int i = 0; names[i]; ++i)
    if (name == names[i]) return true;
  return false;
}

// Other Emscripten settings (-sFOO; the separate "-s FOO" form is not
// supported) and JS options only matter when linking; emcc warns when they
// reach a compile step.
bool emccLinkOnly(const std::string &a) {
  static const char *const opts[] = {"--pre-js", "--post-js", "--js-library", "--preload-file", "--embed-file",
                                     "--shell-file", "--extern-pre-js", "--extern-post-js", nullptr};
  if (a.size() > 2 && a[0] == '-' && a[1] == 's' && isupper((unsigned char)a[2])) return !emccCompileSetting(a);
  for (int i = 0; opts[i]; ++i)
    if (a == opts[i]) return true;
  return false;
}

// Preprocessor and language flags the device pass must also see so it parses
// the file exactly as the host pass does.
// Linker inputs and options: not passed to per-file compiles (Clang-based
// compilers warn about them with -c).
bool linkOnly(const std::string &a) {
  return startsWith(a, "-l") || startsWith(a, "-L") || startsWith(a, "-Wl,") || a == "-Xlinker" || a == "-static" ||
         a == "-shared" || a == "-rdynamic" || a == "-nostdlib" || a == "-nodefaultlibs" || a == "-nostartfiles";
}

bool forDevicePass(const std::string &a) {
  static const char *const exact[] = {
      "-include", "-imacros", "-isystem", "-idirafter", "-iquote", "-iprefix", "-iwithprefix",
      "-iwithprefixbefore", "-isysroot", "--sysroot", "-target", "-nostdinc", "-undef", "-ansi",
      "-funsigned-char", "-fsigned-char", "-fshort-enums", "-fno-short-enums", "-fms-extensions",
      "-fgnu89-inline", "-m32", "-m64", "-mx32", "-pthread", "-fopenmp", "-trigraphs", nullptr};
  for (int i = 0; exact[i]; ++i)
    if (a == exact[i]) return true;
  return startsWith(a, "-I") || startsWith(a, "-D") || startsWith(a, "-U") || startsWith(a, "-std=") ||
         startsWith(a, "--std=") || startsWith(a, "--sysroot=") || startsWith(a, "--target=") ||
         startsWith(a, "-isystem") || startsWith(a, "-iquote") || startsWith(a, "-idirafter");
}

bool isDepFlag(const std::string &a) {
  return a == "-M" || a == "-MM" || a == "-MD" || a == "-MMD" || a == "-MP" || a == "-MG" || a == "-MF" ||
         a == "-MT" || a == "-MQ" || startsWith(a, "-MF") || startsWith(a, "-MT") || startsWith(a, "-MQ");
}

// Flags that only affect preprocessing or are about inputs; dropped when
// compiling the generated stub.
bool notForStub(const std::string &a) {
  return forDevicePass(a) && !(a == "-m32" || a == "-m64" || a == "-mx32" || a == "-target" ||
                               startsWith(a, "--target=") || a == "--sysroot" || startsWith(a, "--sysroot=") ||
                               a == "-isysroot" || a == "-pthread");
}

struct Input {
  std::string path;
  bool isC;
};

struct Invocation {
  bool compileOnly = false, preprocessOnly = false, assembleOnly = false, depsOnly = false;
  std::string output;
  Args flags;    // all options in order, values attached as separate entries
  Args devExtra; // -Xkoi
  std::string backends; // --koi-backends
  std::string webgpuLib, webgpuInclude; // --koi-webgpu-lib, --koi-webgpu-include (or the environment)
  std::string emit; // --koi-emit: the directory for generated files
  std::vector<Input> inputs;
  std::vector<size_t> inputPos; // position in the original argument order
  Args ordered;  // options and inputs in order, for the link line
  bool hasMD = false, hasMF = false, hasMT = false;
};

Invocation parse(const Args &args) {
  Invocation inv;
  std::string lang; // from -x
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string &a = args[i];
    if (a == "-c") inv.compileOnly = true;
    else if (a == "-E") inv.preprocessOnly = true;
    else if (a == "-S") inv.assembleOnly = true;
    else if (a == "-M" || a == "-MM") inv.depsOnly = true;
    if (a == "-MD" || a == "-MMD") inv.hasMD = true;
    if (a == "-MF" || startsWith(a, "-MF")) inv.hasMF = true;
    if (a == "-MT" || a == "-MQ" || startsWith(a, "-MT") || startsWith(a, "-MQ")) inv.hasMT = true;

    if (a == "-o" || (startsWith(a, "-o") && a.size() > 2)) {
      if (a == "-o") {
        if (i + 1 >= args.size()) die("missing filename after '-o'");
        inv.output = args[++i];
      } else
        inv.output = a.substr(2);
      continue;
    }
    if (startsWith(a, "--koi-backends=")) {
      inv.backends = a.substr(strlen("--koi-backends="));
      continue;
    }
    if (startsWith(a, "--koi-emit=")) {
      inv.emit = a.substr(strlen("--koi-emit="));
      if (inv.emit.empty()) die("--koi-emit: expected a directory");
      continue;
    }
    if (startsWith(a, "--koi-webgpu-lib=")) {
      inv.webgpuLib = a.substr(strlen("--koi-webgpu-lib="));
      continue;
    }
    if (startsWith(a, "--koi-webgpu-include=")) {
      inv.webgpuInclude = a.substr(strlen("--koi-webgpu-include="));
      continue;
    }
    if (a == "-Xkoi") {
      if (i + 1 >= args.size()) die("missing argument after '-Xkoi'");
      inv.devExtra.push_back(args[++i]);
      continue;
    }
    if (a == "-x") {
      if (i + 1 >= args.size()) die("missing argument after '-x'");
      lang = args[i + 1];
      inv.flags.push_back(a);
      inv.flags.push_back(args[++i]);
      inv.ordered.push_back(a);
      inv.ordered.push_back(args[i]);
      continue;
    }
    if (a.size() > 1 && a[0] == '-') {
      inv.flags.push_back(a);
      inv.ordered.push_back(a);
      if (takesValue(a)) {
        if (i + 1 >= args.size()) die("missing argument after '" + a + "'");
        inv.flags.push_back(args[++i]);
        inv.ordered.push_back(args[i]);
      }
      continue;
    }
    bool isC = lang == "c" || ((lang.empty() || lang == "none") && endsWith(a, ".c"));
    if (a == "-") isC = false;
    inv.inputs.push_back({a, isC});
    inv.inputPos.push_back(inv.ordered.size());
    inv.ordered.push_back(a);
  }
  if (inv.webgpuLib.empty()) inv.webgpuLib = env("KOI_WEBGPU_LIB", "dawn");
  if (inv.webgpuLib != "dawn" && inv.webgpuLib != "none")
    die("--koi-webgpu-lib: expected dawn or none, not '" + inv.webgpuLib + "'");
  if (inv.webgpuInclude.empty()) inv.webgpuInclude = env("KOI_WEBGPU_INCLUDE");
  return inv;
}

// ------------------------------------------------------------- toolchain
struct Toolchain {
  std::string cc, cxx;
  bool emcc = false;
  Args deviceTarget; // target flags for the device pass (from emcc --cflags)
};

// The program PATH finds for name, or "".
std::string which(const std::string &name) {
  std::stringstream path(env("PATH"));
  for (std::string d; std::getline(path, d, ':');)
    if (!d.empty() && access((d + "/" + name).c_str(), X_OK) == 0) return d + "/" + name;
  return "";
}

Toolchain hostToolchain() {
  Toolchain t;
  t.cc = env("KOI_HOSTCC", "cc");
  std::string base = baseName(t.cc);
  t.emcc = startsWith(base, "emcc");
  t.cxx = env("KOI_HOSTCXX");
  if (t.cxx.empty()) {
    std::string dir = t.cc.find('/') == std::string::npos ? "" : dirName(t.cc) + "/";
    std::string cxx;
    size_t p;
    if (t.emcc) cxx = "em++" + base.substr(4);
    else if ((p = base.rfind("clang")) != std::string::npos) cxx = base.substr(0, p) + "clang++" + base.substr(p + 5);
    else if ((p = base.rfind("gcc")) != std::string::npos) cxx = base.substr(0, p) + "g++" + base.substr(p + 3);
    else if (base == "cc") cxx = "c++";
    else die("cannot derive a C++ driver from KOI_HOSTCC=" + t.cc + "; set KOI_HOSTCXX");
    t.cxx = dir + cxx;
  }
  if (t.emcc && env("EMSDK_PYTHON").empty()) {
    // emsdk's own Python where it has one (macOS, whose python3 is too old
    // for Emscripten), as emsdk_env.sh would set it.
    std::string emsdk = dirName(dirName(dirName(t.cc.find('/') == std::string::npos ? which(t.cc) : t.cc)));
    glob_t g;
    if (glob((emsdk + "/python/*/bin/python3").c_str(), 0, nullptr, &g) == 0 && g.gl_pathc)
      setenv("EMSDK_PYTHON", g.gl_pathv[g.gl_pathc - 1], 1);
    globfree(&g);
  }
  if (t.emcc) {
    // The device pass must see the same target as emcc: sizes, alignment,
    // predefined macros and sysroot headers. Backend-only flags are dropped.
    Args f = splitWords(runCapture({t.cc, "--cflags", "--use-port=emdawnwebgpu"}));
    for (size_t i = 0; i < f.size(); ++i) {
      if (f[i] == "-mllvm") {
        ++i;
        continue;
      }
      if (startsWith(f[i], "-f")) continue;
      t.deviceTarget.push_back(f[i]);
    }
  }
#ifdef __APPLE__
  // The device pass's Clang doesn't search for the macOS SDK the way Apple's
  // cc does: give it SDKROOT, or the SDK xcrun names. A -isysroot on the
  // command line comes after this one and wins.
  if (!t.emcc) {
    std::string sdk = env("SDKROOT");
    if (sdk.empty()) {
      sdk = runCapture({"xcrun", "--show-sdk-path"});
      while (!sdk.empty() && (sdk.back() == '\n' || sdk.back() == '\r')) sdk.pop_back();
    }
    if (!sdk.empty()) t.deviceTarget.insert(t.deviceTarget.end(), {"-isysroot", sdk});
  }
#endif
  return t;
}

struct TempDir {
  std::string path;
  TempDir() {
    std::string base = env("TMPDIR", "/tmp") + "/koicc-XXXXXX";
    std::vector<char> buf(base.begin(), base.end());
    buf.push_back(0);
    if (!mkdtemp(buf.data())) die("cannot create a temporary directory");
    path = buf.data();
  }
  ~TempDir() {
    if (!env("KOI_KEEP").empty()) {
      fprintf(stderr, "koicc: kept %s\n", path.c_str());
      return;
    }
    run({"rm", "-rf", path});
  }
};

// Compiles one C source to `out` (pipeline steps 1-4).
// .wgsl files read by the device pass (koiw_wgsl_file), listed in the stub as
// "// KOI-DEP <path>", join the host pass's dependency file, so make
// rebuilds the object when one changes.
void addWgslDeps(const Invocation &inv, const std::string &stub, const std::string &out) {
  std::ifstream in(stub);
  std::vector<std::string> deps;
  for (std::string line; std::getline(in, line);) {
    if (startsWith(line, "// KOI-DEP ")) deps.push_back(line.substr(sizeof "// KOI-DEP " - 1));
    else if (!startsWith(line, "/*") && !startsWith(line, "//")) break;
  }
  if (deps.empty()) return;
  std::string depFile = stripExt(out) + ".d";
  for (size_t i = 0; i < inv.flags.size(); ++i) {
    const std::string &a = inv.flags[i];
    if (a == "-MF" && i + 1 < inv.flags.size()) depFile = inv.flags[i + 1];
    else if (startsWith(a, "-MF") && a.size() > 3) depFile = a.substr(3);
  }
  std::ifstream din(depFile);
  std::stringstream ss;
  ss << din.rdbuf();
  std::string d = ss.str(), target;
  for (size_t i = 0; i < d.size(); ++i) // the first rule's targets: up to a ':' followed by space
    if (d[i] == ':' && (i + 1 == d.size() || isspace((unsigned char)d[i + 1]))) {
      target = d.substr(0, i);
      break;
    }
  if (target.empty()) return;
  auto esc = [](const std::string &p) {
    std::string o;
    for (char c : p) {
      if (c == ' ' || c == '#') o += '\\';
      if (c == '$') o += '$';
      o += c;
    }
    return o;
  };
  std::ofstream dout(depFile, std::ios::app);
  if (!d.empty() && d.back() != '\n') dout << "\n";
  dout << target << ":";
  for (auto &p : deps) dout << " " << esc(p);
  dout << "\n";
  for (auto &p : deps) dout << esc(p) << ":\n";
}

#ifdef __APPLE__
#  define KOI_RUNTIME_LANG "objective-c"
#else
#  define KOI_RUNTIME_LANG "c"
#endif

// Natively, the directory with the webgpu/webgpu.h programs compile
// against: --koi-webgpu-include's, else Dawn's (empty in a Koi built
// without WebGPU).
std::string webgpuIncludeFor(const Config &cfg, const Invocation &inv) {
  return inv.webgpuInclude.empty() ? cfg.webgpuInclude : inv.webgpuInclude;
}

// The backends to compile for: --koi-backends, checked, or the target's.
// Natively, WebGPU is one when there is a webgpu.h (webgpuIncludeFor).
bool hasBackend(const Args &b, const char *name);
Args backendsFor(const Config &cfg, const Toolchain &tc, const Invocation &inv) {
#ifdef __APPLE__
  Args all = {"webgpu", "metal", "vulkan", "gles30", "gles20", "cpu"};
#else
  Args all = {"webgpu", "vulkan", "gles30", "gles20", "cpu"};
#endif
  // Direct3D 12 on Linux (through vkd3d-proton) when Koi has it; never a
  // default there: it runs on Vulkan, which Koi uses directly.
  if (!cfg.d3d12Dir.empty()) all.insert(all.end() - 1, "d3d12");
  // Direct3D 11 likewise (through DXVK; M32).
  if (!cfg.d3d11Dir.empty()) all.insert(all.end() - 1, "d3d11");
  if (tc.emcc) all = {"webgpu", "gles30", "gles20", "cpu"};
  // Generated files hold every backend, on Linux and macOS alike: Metal's
  // MSL is source, and Vulkan's SPIR-V comes from the glslang koicc links.
  if (!inv.emit.empty() && !tc.emcc) all = {"webgpu", "vulkan", "metal", "gles30", "gles20", "cpu"};
  if (!tc.emcc && webgpuIncludeFor(cfg, inv).empty()) {
    all.erase(all.begin());
    if (inv.backends == "webgpu" || startsWith(inv.backends, "webgpu,") || inv.backends.find(",webgpu") != std::string::npos)
      die("--koi-backends: this Koi was built without WebGPU (-DKOI_WEBGPU=OFF); give --koi-webgpu-include "
          "for another WebGPU library");
  }
  Args def; // the defaults: all but gles20 (OpenGL ES 2.0 is opt-in), d3d12 and d3d11
  for (auto &a : all)
    if (a != "gles20" && a != "d3d12" && a != "d3d11") def.push_back(a);
  if (inv.backends.empty()) return def;
  Args got;
  std::stringstream ss(inv.backends);
  for (std::string b; std::getline(ss, b, ',');) {
    if (b.empty()) continue;
    if (!b.empty() && b.back() == '?') b.pop_back(); // (lenient: lenientBackend)
    if (b == "default") { // (default,gles20: the defaults and OpenGL ES 2.0)
      for (auto &d : def)
        if (!hasBackend(got, d.c_str())) got.push_back(d);
      continue;
    }
    bool ok = false;
    for (auto &a : all) ok |= a == b;
    if (!ok) {
      std::string list;
      for (auto &a : all) list += (list.empty() ? "" : ", ") + a;
      die("--koi-backends: '" + b + "' is not a backend for this target (" + list + ")");
    }
    bool dup = false;
    for (auto &g : got) dup |= g == b;
    if (!dup) got.push_back(b);
  }
  if (got.empty()) die("--koi-backends: no backends");
  return got;
}

bool hasBackend(const Args &b, const char *name) {
  for (auto &x : b)
    if (x == name) return true;
  return false;
}

// A default backend that can't run some generic code just leaves those
// kernels out (the device pass's "name?"): Vulkan, Metal and OpenGL ES 3.0,
// when the list is the defaults (none, or "default" and b not named).
// A backend listed as "name?" is lenient too (default,gles20?).
bool lenientBackend(const Invocation &inv, const std::string &b) {
  bool def = false, named = false;
  std::stringstream ss(inv.backends);
  for (std::string x; std::getline(ss, x, ',');) {
    if (x == b + "?") return b != "cpu" && b != "webgpu";
    def |= x == "default", named |= x == b;
  }
  if (b != "vulkan" && b != "metal" && b != "gles30") return false;
  return inv.backends.empty() || (def && !named);
}

// Headers for koi.h's backends: WebGPU's (webgpuIncludeFor natively, before
// the program's own include paths only when given; emdawnwebgpu's under
// Emscripten) when it is selected, Vulkan's and glslang's natively;
// and KOI_NO_<NAME> for each of the target's backends left out (KOI_NO_CPU
// too: koi.h then doesn't define __KOI_BACKEND_CPU__ for host code). The
// device pass isn't emcc: it finds emdawnwebgpu's headers through the
// target flags (Toolchain::deviceTarget), so port is false for it.
void addBackendFlags(Args &cmd, const Config &cfg, const Toolchain &tc, const Invocation &inv, const Args &backends,
                     bool port = true) {
  bool webgpu = hasBackend(backends, "webgpu");
  if (tc.emcc) {
    if (webgpu && port) cmd.push_back("--use-port=emdawnwebgpu");
  } else {
    if (webgpu && !inv.webgpuInclude.empty()) cmd.insert(cmd.end(), {"-isystem", inv.webgpuInclude});
    else if (webgpu) cmd.insert(cmd.end(), {"-idirafter", cfg.webgpuInclude});
    for (auto &d : cfg.extraInclude) cmd.insert(cmd.end(), {"-idirafter", d});
    if (hasBackend(backends, "d3d12")) cmd.insert(cmd.end(), {"-idirafter", cfg.d3d12Dir + "/include"});
    if (hasBackend(backends, "d3d11")) cmd.insert(cmd.end(), {"-idirafter", cfg.d3d11Dir + "/include/dxvk"});
  }
  for (const char *b : {"webgpu", "vulkan", "metal", "d3d12", "d3d11", "gles30", "gles20", "cpu"})
    if (!hasBackend(backends, b)) {
      std::string m = "-DKOI_NO_";
      for (const char *ch = b; *ch; ++ch) m += (char)toupper((unsigned char)*ch);
      cmd.push_back(m);
    }
}

// ------------------------------------------------------------- generated files
// koicc --koi-emit writes, for a set of sources, a portable stub per source
// (DIR/<name>.koi.c) and one link file (DIR/koi-link.c), which any C
// compiler builds with the sources and the runtime. Each starts with
//   /* Generated by koicc --koi-emit ... */
// and names the sources it came from, with a hash of each:
//   /* koi-source: <hash> <path relative to the file> */
const char GeneratedMark[] = "/* Generated by koicc --koi-emit";

std::string readAll(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

std::string hashHex(const std::string &key) {
  uint64_t x = 1469598103934665603ull; // FNV-1a
  for (unsigned char c : key) x = (x ^ c) * 1099511628211ull;
  char hex[17];
  snprintf(hex, sizeof hex, "%016llx", (unsigned long long)x);
  return hex;
}

std::string realPath(const std::string &p) {
  char *r = realpath(p.c_str(), nullptr);
  if (!r) die("cannot resolve " + p + ": " + strerror(errno));
  std::string s = r;
  free(r);
  return s;
}

// The path of file `to` relative to directory `from` (both absolute).
std::string relativePath(const std::string &from, const std::string &to) {
  auto parts = [](const std::string &p) {
    std::vector<std::string> v;
    std::stringstream ss(p);
    for (std::string x; std::getline(ss, x, '/');)
      if (!x.empty()) v.push_back(x);
    return v;
  };
  std::vector<std::string> f = parts(from), t = parts(to);
  size_t i = 0;
  while (i < f.size() && i + 1 < t.size() && f[i] == t[i]) ++i;
  std::string r;
  for (size_t j = i; j < f.size(); ++j) r += "../";
  for (size_t j = i; j < t.size(); ++j) r += t[j] + (j + 1 < t.size() ? "/" : "");
  return r;
}

// A generated file's opening lines: what it is and the sources it holds.
std::string generatedHeader(const std::string &what, const Args &sources, const std::string &dir) {
  std::string h = std::string(GeneratedMark) + ": " + what + " Do not edit. */\n";
  for (auto &src : sources)
    h += "/* koi-source: " + hashHex(readAll(src)) + " " + relativePath(dir, realPath(src)) + " */\n";
  return h;
}

// Warns about each source of a generated file (text, at path) that changed
// after it was generated. A source that isn't there (a library's consumer
// has only the generated files) isn't checked.
void warnIfStale(const std::string &path, const std::string &text) {
  std::stringstream in(text);
  for (std::string line; std::getline(in, line) && startsWith(line, "/*");) {
    const char tag[] = "/* koi-source: ";
    if (!startsWith(line, tag) || !endsWith(line, " */")) continue;
    std::string rest = line.substr(sizeof tag - 1, line.size() - (sizeof tag - 1) - 3);
    size_t sp = rest.find(' ');
    if (sp == std::string::npos) continue;
    std::string hash = rest.substr(0, sp), src = rest.substr(sp + 1);
    if (src.empty() || src[0] != '/') src = dirName(path) + "/" + src;
    struct stat st;
    if (stat(src.c_str(), &st) != 0) continue;
    if (hashHex(readAll(src)) != hash)
      fprintf(stderr, "koicc: warning: %s is stale: %s changed after it was generated; run koicc --koi-emit again\n",
              path.c_str(), src.c_str());
  }
}

// Compiles one C source to `out` (pipeline steps 1-4); returns the stub.
// A file koicc --koi-emit generated is plain C: the host compiler builds it.
std::string compileOne(const Config &cfg, const Toolchain &tc, const Invocation &inv, const std::string &src,
                       const std::string &out, const std::string &tmp, int index) {
  Args backends = backendsFor(cfg, tc, inv);
  // For the device pass: a default backend that can't run some generic code
  // just leaves those kernels out ("name?"); one the program asked for makes
  // it an error. Vulkan and Metal are lenient by default. Backends left out
  // aren't compiled for at all: koi.h is built without them (KOI_NO_<NAME>),
  // so neither is their namespaced code (__koiv_compute__, ...).
  std::string blist, first;
  for (auto &b : backends) {
    blist += (blist.empty() ? "" : ",") + b + (lenientBackend(inv, b) ? "?" : "");
    if (first.empty() && b != "cpu") first = b;
  }
  std::string pfx = tmp + "/" + std::to_string(index) + "-" + stripExt(baseName(src));
  std::string stub = pfx + ".stub.c", hostObj = pfx + ".host.o", stubObj = pfx + ".stub.o";
  {
    std::ifstream f(src, std::ios::binary);
    char head[sizeof GeneratedMark - 1];
    if (f.read(head, sizeof head) && std::string(head, sizeof head) == GeneratedMark) {
      warnIfStale(src, readAll(src));
      Args cmd = {tc.cc, "-w", "-I", cfg.include};
      addBackendFlags(cmd, cfg, tc, inv, backends);
      for (size_t i = 0; i < inv.flags.size(); ++i) {
        const std::string &a = inv.flags[i];
        if ((tc.emcc && emccLinkOnly(a)) || linkOnly(a)) {
          if (takesValue(a)) ++i;
          continue;
        }
        cmd.push_back(a);
      }
      if (inv.hasMD && !inv.hasMF) cmd.insert(cmd.end(), {"-MF", stripExt(out) + ".d"});
      if (inv.hasMD && !inv.hasMT) cmd.insert(cmd.end(), {"-MT", out});
      cmd.insert(cmd.end(), {"-c", src, "-o", out});
      runOrExit(cmd);
      return "";
    }
  }

  // 1. device pass
  Args dev;
  std::string plugClang = env("KOI_PLUGIN_CLANG");
  if (!plugClang.empty())
    dev = {plugClang, "-fsyntax-only", "-D__KOI_DEVICE__", "-fplugin=" + cfg.plugin, "-Xclang",
           "-plugin-arg-koi", "-Xclang", "out=" + stub, "-Xclang", "-plugin-arg-koi", "-Xclang",
           "backends=" + blist, "-Xclang", "-fnative-half-type", "-Xclang", "-fnative-half-arguments-and-returns"};
  else
    dev = {cfg.device, "-koi-out=" + stub, "-koi-backends=" + blist, "-resource-dir", cfg.resourceDir};
  dev.insert(dev.end(), {"-w", "-I", cfg.include});
  if (!first.empty()) {
    std::string m = "-D__KOI_BACKEND_";
    for (char ch : first) m += (char)toupper((unsigned char)ch);
    dev.push_back(m + "__");
  }
  addBackendFlags(dev, cfg, tc, inv, backends, false);
  dev.insert(dev.end(), tc.deviceTarget.begin(), tc.deviceTarget.end());
  for (size_t i = 0; i < inv.flags.size(); ++i) {
    const std::string &a = inv.flags[i];
    if (!forDevicePass(a)) {
      if (takesValue(a)) ++i;
      continue;
    }
    dev.push_back(a);
    if (takesValue(a) && i + 1 < inv.flags.size()) dev.push_back(inv.flags[++i]);
  }
  dev.insert(dev.end(), inv.devExtra.begin(), inv.devExtra.end());
  dev.insert(dev.end(), {"-x", "c", src});
  runOrExit(dev);

  // 2. host pass: the user's flags, with dependency output pointed at the
  //    real object rather than our temporary one.
  // Emscripten's Clang has no _Float16 for wasm32; native __fp16 gives
  // koi_f16 the same arithmetic (and device-only code using it compiles).
  const Args nativeHalf = {"-Xclang", "-fnative-half-type", "-Xclang", "-fnative-half-arguments-and-returns",
                           "-D__KOI_NATIVE_FP16__"};
  Args host = {tc.cc, "-I", cfg.include};
  if (tc.emcc) host.insert(host.end(), nativeHalf.begin(), nativeHalf.end());
  // CPU contexts run kernels as the host pass compiles them (I23.7); koi.h
  // defines __KOI_BACKEND_CPU__ unless addBackendFlags gives KOI_NO_CPU.
  addBackendFlags(host, cfg, tc, inv, backends);
  for (size_t i = 0; i < inv.flags.size(); ++i) {
    const std::string &a = inv.flags[i];
    if ((tc.emcc && emccLinkOnly(a)) || linkOnly(a)) {
      if (takesValue(a)) ++i;
      continue;
    }
    host.push_back(a);
  }
  if (inv.hasMD && !inv.hasMF) host.insert(host.end(), {"-MF", stripExt(out) + ".d"});
  if (inv.hasMD && !inv.hasMT) host.insert(host.end(), {"-MT", out});
  host.insert(host.end(), {"-c", src, "-o", hostObj});
  runOrExit(host);
  if (inv.hasMD) addWgslDeps(inv, stub, out);

  // 3. stub: code generation flags only (e.g. -fPIC, -m32, -g), no warnings.
  Args st = {tc.cc};
  for (size_t i = 0; i < inv.flags.size(); ++i) {
    const std::string &a = inv.flags[i];
    bool val = takesValue(a);
    if ((tc.emcc && emccLinkOnly(a)) || linkOnly(a) || notForStub(a) || isDepFlag(a) || a == "-x" || startsWith(a, "-W") || a == "-pedantic" ||
        a == "-pedantic-errors" || a == "-Xkoi") {
      if (val) ++i;
      continue;
    }
    st.push_back(a);
    if (val && i + 1 < inv.flags.size()) st.push_back(inv.flags[++i]);
  }
  if (tc.emcc) st.insert(st.end(), nativeHalf.begin(), nativeHalf.end());
  addBackendFlags(st, cfg, tc, inv, backends);
  st.insert(st.end(), {"-w", "-I", cfg.include, "-x", "c", "-c", stub, "-o", stubObj});
  runOrExit(st);

  // 4. merge
  Args merge = {tc.cc, "-r", "-nostdlib"};
  if (tc.emcc)
    for (const std::string &a : inv.flags)
      if (emccCompileSetting(a)) merge.push_back(a);
  merge.insert(merge.end(), {hostObj, stubObj, "-o", out});
  runOrExit(merge);
  return stub;
}

} // namespace

// ------------------------------------------------------------- runtime
// The code-generation flags of the link command (optimization, debug
// information, sanitizers, target, PIC) for what koicc compiles itself;
// true if they set the optimization level.
bool codegenFlags(Args &cmd, const Args &link) {
  bool opt = false;
  for (size_t i = 0; i < link.size(); ++i) {
    const std::string &a = link[i];
    bool val = a == "-target" || a == "--sysroot";
    if (startsWith(a, "-O") || startsWith(a, "-g") || startsWith(a, "-fsanitize") || a == "-pthread" ||
        startsWith(a, "-m") || startsWith(a, "--target=") || startsWith(a, "--sysroot=") || val ||
        a == "-fPIC" || a == "-fpic" || a == "-fPIE" || a == "-fpie" || a == "-fno-omit-frame-pointer") {
      opt |= startsWith(a, "-O");
      cmd.push_back(a);
      if (val && i + 1 < link.size()) cmd.push_back(link[++i]);
    }
  }
  return opt;
}

// Compiles cmd + {-c src -o obj} once: parallel links of one build would
// all compile obj, so the first does while the others wait for the lock.
void compileCached(Args cmd, const std::string &obj, const Args &input, const char *what) {
  struct stat st;
  if (stat(obj.c_str(), &st) == 0) return;
  int lock = open((obj + ".lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
  if (lock >= 0) flock(lock, LOCK_EX);
  if (stat(obj.c_str(), &st) == 0) {
    if (lock >= 0) close(lock);
    return;
  }
  std::string part = obj + ".part" + std::to_string(getpid());
  cmd.insert(cmd.end(), input.begin(), input.end());
  cmd.insert(cmd.end(), {"-o", part});
  if (run(cmd)) {
    unlink(part.c_str());
    die(std::string("compiling ") + what + " failed");
  }
  if (rename(part.c_str(), obj.c_str())) die("cannot create " + obj);
  if (lock >= 0) close(lock);
}

// $KOI_CACHE_DIR, else $XDG_CACHE_HOME/koi or ~/.cache/koi; tmp if none.
std::string cacheDir(const std::string &tmp) {
  std::string dir = env("KOI_CACHE_DIR");
  if (dir.empty() && !env("XDG_CACHE_HOME").empty()) dir = env("XDG_CACHE_HOME") + "/koi";
  if (dir.empty() && !env("HOME").empty()) dir = env("HOME") + "/.cache/koi";
  if (dir.empty() || (mkdir(dir.c_str(), 0777) && errno != EEXIST)) dir = tmp; // no cache: build it here
  return dir;
}

// The runtime is the implementation part of koi.h. koicc compiles it
// (KOI_IMPLEMENTATION) once per compiler, target and set of
// code-generation flags taken from the link command, and caches the object
// in $KOI_CACHE_DIR (default $XDG_CACHE_HOME/koi or ~/.cache/koi).
// The runtime, built once per target, flags and backend set and cached.
// backends: the program's; when it chose them (--koi-backends), koi_init
// keeps to them.
std::string runtimeObject(const Config &cfg, const Toolchain &tc, const Invocation &inv, const Args &link,
                          const std::string &tmp, const Args &backends, bool chosen) {
  Args cmd = {tc.cc, "-std=gnu11", "-DKOI_IMPLEMENTATION", "-w", "-I", cfg.include};
  if (chosen) {
    unsigned mask = 0; // koi_backend's bits
    for (auto &b : backends)
      mask |= b == "webgpu" ? 1u : b == "vulkan" ? 2u : b == "cpu" ? 4u : b == "metal" ? 8u : b == "gles20" ? 16u
             : b == "gles30" ? 32u : b == "d3d12" ? 64u : b == "d3d11" ? 128u : 0u;
    cmd.push_back("-DKOI__PROGRAM_BACKENDS=" + std::to_string(mask));
  }
  addBackendFlags(cmd, cfg, tc, inv, backends);
  // Hooks (see "hooks" in koi.h): -DKOI_HOOKS on the link command.
  for (auto &a : inv.ordered)
    if (a == "-DKOI_HOOKS") {
      cmd.push_back(a);
      break;
    }
  if (!codegenFlags(cmd, link)) cmd.push_back("-O2");
  std::ifstream h(cfg.include + "/koi.h", std::ios::binary);
  if (!h) die("cannot read " + cfg.include + "/koi.h");
  std::string key((std::istreambuf_iterator<char>(h)), std::istreambuf_iterator<char>());
  // The WebGPU headers too: another library's (or version's) are another runtime.
  if (!tc.emcc && hasBackend(backends, "webgpu"))
    for (const char *f : {"/webgpu/webgpu.h", "/webgpu/wgpu.h"}) {
      std::ifstream w(webgpuIncludeFor(cfg, inv) + f, std::ios::binary);
      key.append(std::istreambuf_iterator<char>(w), std::istreambuf_iterator<char>());
    }
  for (auto &a : cmd) key += "\n" + a;
  std::string obj = cacheDir(tmp) + "/runtime-" + hashHex(key) + (tc.emcc ? "-wasm32" : "") + ".o";
  // On macOS the runtime's Metal part is Objective-C.
  compileCached(cmd, obj, {"-x", tc.emcc ? "c" : KOI_RUNTIME_LANG, "-c", "/dev/null", "-include", cfg.include + "/koi.h"},
                "the Koi runtime (koi.h with KOI_IMPLEMENTATION)");
  return obj;
}

// The link file (driver/devlink.cpp) of the objects and archives in inputs,
// compiled and cached by its text; "" when they have no kernels.
std::string linkObject(const Config &cfg, const Toolchain &tc, const Invocation &inv, const Args &link,
                       const std::string &tmp, const Args &backends, const Args &inputs) {
  koi::DevLinkOptions o;
  o.Spirv = hasBackend(backends, "vulkan") && !tc.emcc;
  if (hasBackend(backends, "d3d12") && !tc.emcc) o.Dxc = cfg.dxc;
  if (hasBackend(backends, "d3d11") && !tc.emcc) o.Vkd3d = cfg.vkd3d;
  o.Cache = cacheDir(tmp);
  o.DumpGlsl = env("KOI_DUMP_GLSL");
  o.DumpHlsl = env("KOI_DUMP_HLSL");
  std::string src = tmp + "/koi-link.c";
  unsigned n = 0;
  o.Kernels = &n;
  if (koi::writeDeviceLink(inputs, src, o)) exit(1);
  if (!n) return "";
  Args cmd = {tc.cc, "-w", "-I", cfg.include};
  addBackendFlags(cmd, cfg, tc, inv, backends);
  codegenFlags(cmd, link);
  std::ifstream f(src, std::ios::binary);
  std::string key((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  for (auto &a : cmd) key += "\n" + a;
  std::string obj = o.Cache + "/link-" + hashHex(key) + (tc.emcc ? "-wasm32" : "") + ".o";
  compileCached(cmd, obj, {"-x", "c", "-c", src}, "the link file");
  return obj;
}

// koicc --koi-emit=DIR a.c b.c ...: compiles the sources as usual (every
// check, every backend the target has, Metal's on Linux too), checks them
// together as a link would, and writes DIR/<name>.koi.c per source and
// DIR/koi-link.c for the set (see "generated files" above).
// --koi-emit's dependency file (see emitFiles): the generated files in dir
// depend on every prerequisite of the sources' own dependency files, as
// absolute paths (build systems read them from another directory).
void writeEmitDeps(const std::string &out, const std::vector<std::string> &depFiles, const Args &srcs,
                   const std::string &dir) {
  char cwd[4096];
  std::string base = getcwd(cwd, sizeof cwd) ? std::string(cwd) + "/" : "";
  std::vector<std::string> deps;
  std::set<std::string> seen;
  for (auto &df : depFiles) {
    std::string d = readAll(df), tok;
    size_t colon = std::string::npos;
    for (size_t i = 0; i < d.size(); ++i) // after the first rule's targets
      if (d[i] == ':' && (i + 1 == d.size() || isspace((unsigned char)d[i + 1]))) {
        colon = i;
        break;
      }
    if (colon == std::string::npos) continue;
    auto flush = [&] {
      if (tok.empty() || tok == ":") return tok.clear();
      std::string p = tok[0] == '/' ? tok : base + tok;
      if (seen.insert(p).second) deps.push_back(p);
      tok.clear();
    };
    for (size_t i = colon + 1; i < d.size(); ++i) {
      char c = d[i];
      if (c == '\\' && i + 1 < d.size() && d[i + 1] == '\n') ++i, flush();
      else if (c == '\\' && i + 1 < d.size() && (d[i + 1] == ' ' || d[i + 1] == '#')) tok += d[++i];
      else if (c == '$' && i + 1 < d.size() && d[i + 1] == '$') tok += d[++i];
      else if (isspace((unsigned char)c)) flush();
      else tok += c;
    }
    flush();
  }
  auto esc = [](const std::string &p) {
    std::string o;
    for (char c : p) {
      if (c == ' ' || c == '#') o += '\\';
      if (c == '$') o += '$';
      o += c;
    }
    return o;
  };
  std::string text = esc(dir + "/koi-link.c");
  for (auto &s : srcs) text += " " + esc(dir + "/" + stripExt(baseName(s)) + ".koi.c");
  text += ":";
  for (auto &p : deps) text += " \\\n  " + esc(p);
  text += "\n";
  for (auto &p : deps) text += esc(p) + ":\n"; // (a removed header is no error)
  std::ofstream f(out, std::ios::binary);
  f << text;
  if (!f) die("cannot write " + out);
}

int emitFiles(const Config &cfg, const Toolchain &tc, const Invocation &inv, const std::string &tmp) {
  if (inv.compileOnly || !inv.output.empty())
    die("--koi-emit writes DIR/<name>.koi.c per source and DIR/koi-link.c; it takes no -c or -o");
  Args srcs, objs, stubs;
  std::map<std::string, std::string> names;
  for (auto &in : inv.inputs) {
    if (!in.isC) die("--koi-emit: " + in.path + " is not a C source");
    std::string n = stripExt(baseName(in.path));
    if (n == "koi-link") die("--koi-emit: a source can't be named koi-link.c (the link file's name)");
    if (!names.emplace(n, in.path).second)
      die("--koi-emit: " + names[n] + " and " + in.path + " would both write " + n + ".koi.c");
    srcs.push_back(in.path);
  }
  if (srcs.empty()) die("--koi-emit: no sources");
  // -MD or -MMD (-MF FILE, default DIR/koi-link.d): one dependency file whose
  // targets are the generated files, and whose prerequisites are what every
  // source read (headers, koiw_wgsl_file's .wgsl files), for build systems
  // to regenerate them (koi_generate). Each source's own is made apart.
  Invocation each = inv;
  std::string depOut, depFlag;
  if (inv.hasMD) {
    each.flags.clear();
    for (size_t i = 0; i < inv.flags.size(); ++i) {
      const std::string &a = inv.flags[i];
      if (!isDepFlag(a)) {
        each.flags.push_back(a);
        continue;
      }
      if (a == "-MD" || a == "-MMD") depFlag = a;
      if (a == "-MF" && i + 1 < inv.flags.size()) depOut = inv.flags[i + 1];
      else if (startsWith(a, "-MF") && a.size() > 3) depOut = a.substr(3);
      if (takesValue(a)) ++i;
    }
    if (depOut.empty()) depOut = inv.emit + "/koi-link.d";
    each.hasMF = each.hasMT = true;
  }
  std::vector<std::string> depFiles;
  for (size_t k = 0; k < srcs.size(); ++k) {
    std::string obj = tmp + "/" + std::to_string(k) + "-" + stripExt(baseName(srcs[k])) + ".o";
    Invocation one = each;
    if (inv.hasMD) {
      depFiles.push_back(stripExt(obj) + ".d");
      one.flags.insert(one.flags.end(), {depFlag, "-MF", depFiles.back(), "-MT", "koi-emit"});
    }
    std::string stub = compileOne(cfg, tc, one, srcs[k], obj, tmp, (int)k);
    if (stub.empty()) die("--koi-emit: " + srcs[k] + " is a generated file");
    objs.push_back(obj);
    stubs.push_back(stub);
  }
  // As a link would: items defined differently, recursion across files.
  if (koi::checkLink(objs, "")) return 1;
  Args backends = backendsFor(cfg, tc, inv);
  if (mkdir(inv.emit.c_str(), 0777) && errno != EEXIST) die("cannot create " + inv.emit + ": " + strerror(errno));
  std::string dir = realPath(inv.emit);
  koi::DevLinkOptions o;
  o.Spirv = hasBackend(backends, "vulkan");
  if (hasBackend(backends, "d3d12")) o.Dxc = cfg.dxc;
  if (hasBackend(backends, "d3d11")) o.Vkd3d = cfg.vkd3d;
  o.Cache = cacheDir(tmp);
  o.DumpGlsl = env("KOI_DUMP_GLSL");
  o.DumpHlsl = env("KOI_DUMP_HLSL");
  o.Complete = true;
  o.Header = generatedHeader("the device code of these files' kernels and shaders, linked together, for any C "
                             "compiler (KOI_NO_<NAME> leaves a backend out).", srcs, dir);
  if (koi::writeDeviceLink(objs, inv.emit + "/koi-link.c", o)) return 1;
  for (size_t k = 0; k < srcs.size(); ++k) {
    // The stub, without koicc's note (its link step's input) and the
    // .wgsl files it read.
    std::stringstream in(readAll(stubs[k]));
    std::string text = generatedHeader("the Koi kernels of " + baseName(srcs[k]) + ", for any C compiler: build it "
                                       "with that file, koi-link.c and the Koi runtime.", {srcs[k]}, dir);
    bool note = false, first = true;
    for (std::string line; std::getline(in, line); first = false) {
      if (line == "/* KOI-NOTE-BEGIN */") note = true;
      bool skip = note || (first && startsWith(line, "/* Generated by koi-device")) || startsWith(line, "// KOI-DEP ");
      if (line == "/* KOI-NOTE-END */") note = false;
      if (!skip) text += line + "\n";
    }
    std::string out = inv.emit + "/" + stripExt(baseName(srcs[k])) + ".koi.c", part = out + ".part";
    std::ofstream f(part, std::ios::binary);
    f << text;
    f.close();
    if (!f || rename(part.c_str(), out.c_str())) die("cannot write " + out);
  }
  if (inv.hasMD) writeEmitDeps(depOut, depFiles, srcs, dir);
  return 0;
}

int main(int argc, char **argv) {
  Args args(argv + 1, argv + argc);
  g_verbose = !env("KOI_VERBOSE").empty();
  expandResponseFiles(args);
  if (args.empty()) die("no input files");
  if (args.size() == 1 && (args[0] == "--version" || args[0] == "-v" || args[0] == "--help")) {
    printf("koicc (Koi) 0.1.0\n");
    Toolchain tc = hostToolchain();
    return run({tc.cc, args[0]});
  }

  Invocation inv = parse(args);
  Toolchain tc = hostToolchain();

  // Preprocess, assemble-only, dependency-only and no-input invocations (for
  // example `cc -dumpversion`) go straight to the host compiler.
  if (inv.preprocessOnly || inv.assembleOnly || inv.depsOnly || inv.inputs.empty()) {
    Config cfg = loadConfig();
    Args cmd = {tc.cc, "-I", cfg.include};
    Args backends = backendsFor(cfg, tc, inv);
    addBackendFlags(cmd, cfg, tc, inv, backends);
    for (auto &a : args)
      if (!startsWith(a, "--koi-backends=") && !startsWith(a, "--koi-webgpu-lib=") && !startsWith(a, "--koi-emit=") &&
          !startsWith(a, "--koi-webgpu-include="))
        cmd.push_back(a);
    return run(cmd);
  }

  Config cfg = loadConfig();
  TempDir tmp;
  if (!inv.emit.empty()) return emitFiles(cfg, tc, inv, tmp.path);

  if (inv.compileOnly) {
    size_t nc = 0;
    for (auto &in : inv.inputs) nc += in.isC;
    if (nc > 1 && !inv.output.empty()) die("cannot specify '-o' with '-c' and multiple files");
    int idx = 0;
    for (auto &in : inv.inputs) {
      if (!in.isC) continue; // like cc: non-C inputs are ignored by -c (linker input unused)
      std::string out = inv.output.empty() ? stripExt(baseName(in.path)) + ".o" : inv.output;
      compileOne(cfg, tc, inv, in.path, out, tmp.path, idx++);
    }
    return 0;
  }

  // Compile (if needed) and link: with the C++ driver when Dawn or glslang
  // (C++ libraries) are linked. With --koi-webgpu-lib=none the program
  // links its own WebGPU library (and the C++ driver, if it needs one).
  Args backends = backendsFor(cfg, tc, inv);
  bool chosen = !inv.backends.empty();
  bool webgpu = hasBackend(backends, "webgpu");
  bool dawn = webgpu && !tc.emcc && inv.webgpuLib == "dawn" && inv.webgpuInclude.empty();
  if (dawn && cfg.webgpuLibs.empty()) dawn = false; // a Koi built without WebGPU has none to link
  Args link = {dawn || (tc.emcc && webgpu) ? tc.cxx : tc.cc}; // (emdawnwebgpu is C++ too)
  Args ordered = inv.ordered;
  for (size_t k = 0; k < inv.inputs.size(); ++k) {
    if (!inv.inputs[k].isC) continue;
    std::string obj = tmp.path + "/" + std::to_string(k) + "-" + stripExt(baseName(inv.inputs[k].path)) + ".o";
    compileOne(cfg, tc, inv, inv.inputs[k].path, obj, tmp.path, (int)k);
    ordered[inv.inputPos[k]] = obj;
  }
  // Drop compile-only flags from the link line: preprocessor, language and
  // dependency options, which the C++ driver would misapply (-x c, -std=c11).
  for (size_t i = 0; i < ordered.size(); ++i) {
    const std::string &a = ordered[i];
    if (a == "-x") { // inputs are objects by now
      ++i;
      continue;
    }
    bool isInput = false;
    for (size_t p : inv.inputPos) isInput |= p == i;
    if (!isInput && (forDevicePass(a) || isDepFlag(a) || startsWith(a, "-W") || a == "-pedantic" ||
                     a == "-pedantic-errors") &&
        !(a == "-m32" || a == "-m64" || a == "-mx32" || a == "-pthread" || a == "-target" ||
          startsWith(a, "--target=") || a == "--sysroot" || startsWith(a, "--sysroot=") || startsWith(a, "-Wl,"))) {
      if (takesValue(a)) ++i;
      continue;
    }
    link.push_back(a);
    if (!isInput && takesValue(a) && i + 1 < ordered.size()) link.push_back(ordered[++i]);
  }
  if (!inv.output.empty()) link.insert(link.end(), {"-o", inv.output});
  if (tc.emcc) {
    // Blocking calls need JSPI (default) or Asyncify. Under JSPI,
    // koi_jspi.js lets the runtime report blocking outside main clearly.
    if (cfg.wasmLibdir.empty()) die("this Koi build has no wasm32 runtime (emsdk was not found when it was built)");
    bool asyncify = false, jspi = false, stackSize = false;
    for (auto &a : args) {
      asyncify |= a == "-sASYNCIFY" || a == "-sASYNCIFY=1";
      jspi |= a == "-sJSPI" || a == "-sJSPI=1" || a == "-sASYNCIFY=2";
      stackSize |= startsWith(a, "-sASYNCIFY_STACK_SIZE=");
    }
    // Asyncify saves the stack of every frame under a blocking call into a
    // buffer, 4 KiB by default, which overflows (a trap with "unreachable")
    // under a few frames with large locals. 64 KiB unless the program asks.
    if (asyncify && !jspi && !stackSize) link.push_back("-sASYNCIFY_STACK_SIZE=65536");
    if (!asyncify && !jspi) {
      link.push_back("-sJSPI");
      jspi = true;
    }
    if (jspi) {
      link.insert(link.end(), {"--post-js", cfg.wasmLibdir + "/koi_jspi.js"});
      // CPU contexts run each invocation of a kernel with barriers as its
      // own promising call (runtime/cpu.c): add it to the program's list.
      std::string exports = "koi__jspi_invocation";
      for (auto it = link.begin(); it != link.end();)
        if (startsWith(*it, "-sJSPI_EXPORTS=")) {
          exports += "," + it->substr(strlen("-sJSPI_EXPORTS="));
          it = link.erase(it);
        } else ++it;
      link.push_back("-sJSPI_EXPORTS=" + exports);
    }
    // OpenGL ES 2.0 contexts are WebGL 1, OpenGL ES 3.0 ones WebGL 2 (-lGL:
    // Emscripten's WebGL library).
    // The runtime first: archives the program links after it (its own
    // WebGPU library) resolve its references; an object is linked whole.
    link.insert(link.begin() + 1, runtimeObject(cfg, tc, inv, link, tmp.path, backends, chosen));
    if (webgpu) link.push_back("--use-port=emdawnwebgpu");
    if (hasBackend(backends, "gles20") || hasBackend(backends, "gles30")) link.push_back("-lGL");
    if (hasBackend(backends, "gles30")) link.push_back("-sMAX_WEBGL_VERSION=2");
  }
  else {
    link.insert(link.begin() + 1, runtimeObject(cfg, tc, inv, link, tmp.path, backends, chosen));
#ifdef __APPLE__
    // The runtime is Objective-C on macOS (Metal); Foundation and objc
    // either way.
    link.insert(link.end(), {"-framework", "Foundation", "-lobjc"});
    if (hasBackend(backends, "metal")) link.insert(link.end(), {"-framework", "Metal"});
    if ((hasBackend(backends, "gles20") || hasBackend(backends, "gles30")) && !cfg.angleDir.empty())
      link.push_back("-Wl,-rpath," + cfg.angleDir);
#endif
    // vkd3d-proton (Linux), which the D3D12 runtime loads, and DXC, which
    // it loads to compile kernels with hooks in them.
    if (hasBackend(backends, "d3d12")) {
      link.push_back("-Wl,-rpath," + cfg.d3d12Dir + "/lib");
      if (!cfg.dxc.empty()) link.push_back("-Wl,-rpath," + dirName(cfg.dxc));
    }
    // DXVK (Linux), which the D3D11 runtime loads.
    if (hasBackend(backends, "d3d11")) {
      link.push_back("-Wl,-rpath," + cfg.d3d11Dir + "/lib");
      if (!cfg.vkd3d.empty()) link.push_back("-Wl,-rpath," + dirName(cfg.vkd3d)); /* (hooks: vkd3d-shader at run time) */
    }
    link.push_back("-L" + cfg.libdir);
    if (dawn) link.insert(link.end(), cfg.webgpuLibs.begin(), cfg.webgpuLibs.end());
    link.insert(link.end(), cfg.linkLibs.begin(), cfg.linkLibs.end());
  }

  // Checks across files (driver/linkcheck.cpp): the objects on the command
  // line, and the archive members the linker map says were used.
  Args objs, archives, libDirs, libs;
  for (size_t k = 0; k < inv.inputs.size(); ++k) {
    const std::string &p = ordered[inv.inputPos[k]];
    if (endsWith(p, ".a")) archives.push_back(p);
    else if (!endsWith(p, ".so") && p.find(".so.") == std::string::npos && !endsWith(p, ".dylib")) objs.push_back(p);
  }
  std::string map;
  bool userMap = false;
  for (size_t i = 0; i < link.size(); ++i) {
    const std::string &a = link[i];
    if (startsWith(a, "-L")) libDirs.push_back(a.size() > 2 ? a.substr(2) : (i + 1 < link.size() ? link[i + 1] : ""));
    if (startsWith(a, "-l") && a.size() > 2) libs.push_back(a.substr(2));
    size_t m = a.find("-Map");
    if (m != std::string::npos && startsWith(a, "-Wl,")) {
      userMap = true;
      if (a.compare(m, 5, "-Map=") == 0) map = a.substr(m + 5, a.find(',', m) == std::string::npos ? std::string::npos : a.find(',', m) - m - 5);
    }
    if (startsWith(a, "-Wl,-map,")) { // Apple's linker
      userMap = true;
      map = a.substr(9, a.find(',', 9) == std::string::npos ? std::string::npos : a.find(',', 9) - 9);
    }
  }
  for (auto &l : libs) // for naming the callers of missing device functions
    for (auto &d : libDirs)
      if (std::ifstream(d + "/lib" + l + ".a")) {
        archives.push_back(d + "/lib" + l + ".a");
        break;
      }
  // The link file: every kernel's device code, resolved across the objects
  // and archives (all their members: which the program uses isn't known yet).
  {
    Args in = objs;
    for (auto &x : archives) // (not Koi's own: Dawn's)
      if (!startsWith(x, (cfg.libdir + "/").c_str())) in.push_back(x);
    std::string lo = linkObject(cfg, tc, inv, link, tmp.path, backends, in);
    if (!lo.empty()) link.insert(link.begin() + 2, lo);
  }
  if (!userMap) {
    map = tmp.path + "/link.map";
#ifdef __APPLE__
    link.push_back(tc.emcc ? "-Wl,-Map=" + map : "-Wl,-map," + map); // Apple's linker
#else
    link.push_back("-Wl,-Map=" + map);
#endif
  }
  std::string err;
  int rc = runStderr(link, tmp.path + "/link.err", err);
  fputs(err.c_str(), stderr);
  if (rc) {
    koi::explainMissing(err, objs, archives);
    return rc;
  }
  if (!map.empty() && koi::checkLink(objs, map)) {
    std::string out = inv.output.empty() ? (tc.emcc ? "a.out.js" : "a.out") : inv.output;
    unlink(out.c_str());
    if (tc.emcc) unlink((stripExt(out) + ".wasm").c_str());
    return 1;
  }
  return 0;
}
