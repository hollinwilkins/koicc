#!/usr/bin/env python3
"""Generates the minicoro region of koi.h: minicoro (Eduardo Bart's stackful
coroutines in C, public domain or MIT No Attribution), which the CPU runtime's
barrier fibers switch with natively. The pinned commit is downloaded and its
hash checked, or read from a local copy given as the argument.

Its names get the koi__ prefix (mco_resume -> koi__mco_resume, MCO_API ->
KOI__MCO_API, the assembly symbols too), so a program can use its own
minicoro, and its functions are static. The usage notes at the top of the
file are dropped; its license stays.

Run: tools/gen-minicoro.py [minicoro.h] (rewrites the region in place)
"""
import hashlib, re, sys, urllib.request
from region import write_region

COMMIT = "02dad0f8b7cbb12fe6e216ae7a76db15ca55cd7b"
SHA256 = "c4205e8db0a95456dfde9f73f071609c6d2cad2ebfd1d74ed0a9254f121caa2f"
URL = f"https://raw.githubusercontent.com/edubart/minicoro/{COMMIT}/minicoro.h"

if len(sys.argv) > 1:
    data = open(sys.argv[1], "rb").read()
else:
    data = urllib.request.urlopen(URL).read()
if hashlib.sha256(data).hexdigest() != SHA256:
    sys.exit(f"minicoro.h does not match the pinned commit {COMMIT}")
src = data.decode()

# Drop the usage notes (the first comment), keeping the code and the license.
code = src[src.index("*/", src.index("/*")) + 2:].lstrip("\n")
# The identifiers, longest prefix first: Mach-O's assembly names (__mco_x for
# the C symbol _mco_x), then _mco_x, mco_x and the macros.
b = r"(?<![A-Za-z0-9_])"
for pat, rep in [(b + r"__mco_", "_koi__mco__"), (b + r"_mco_", "koi__mco__"), (b + r"mco_", "koi__mco_"),
                 (b + r"_MCO_", "KOI__MCO__"), (b + r"MCO_", "KOI__MCO_"), (b + r"MINICORO_", "KOI__MINICORO_")]:
    code = re.sub(pat, rep, code)
left = re.findall(b + r"_*[mM][cC][oO]_\w*", code)
if left:
    sys.exit(f"names left unprefixed: {sorted(set(left))}")

head = f"""/* minicoro, https://github.com/edubart/minicoro at {COMMIT[:12]}
 * (Eduardo Bart; public domain or MIT No Attribution, below), with its
 * names prefixed koi__. */
#define KOI__MCO_API static __attribute__((unused))
#define KOI__MCO_NO_DEBUG
#define KOI__MINICORO_IMPL
"""
write_region("minicoro", head + code)
