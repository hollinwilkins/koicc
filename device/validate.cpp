// validate.cpp - WGSL validation with Tint, linked into the standalone
// cwua-device only (Tint comes from the Dawn release's libwebgpu_dawn.a).
#include "cwua_device.h"
#include "src/tint/lang/wgsl/program/program.h"
#include "src/tint/lang/wgsl/reader/reader.h"

namespace cwua {
namespace {

bool validate(const std::string &Src, std::vector<WgslDiag> &Out) {
  tint::Source::File File("cwua.wgsl", Src);
  tint::wgsl::reader::Options Opts;
  Opts.allowed_features = tint::wgsl::AllowedFeatures::Everything();
  tint::Program P = tint::wgsl::reader::Parse(&File, Opts);
  for (auto &D : P.Diagnostics()) {
    if (D.severity == tint::diag::Severity::Warning) continue;
    Out.push_back({D.severity == tint::diag::Severity::Error, D.source.range.begin.line,
                   D.source.range.begin.column, D.message.Plain()});
  }
  return P.IsValid();
}

struct Install {
  Install() { Validator = validate; }
} TheInstall;

} // namespace
} // namespace cwua
