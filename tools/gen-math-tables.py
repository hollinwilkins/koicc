#!/usr/bin/env python3
"""Generates the math-tables region of koi.h: constants and polynomial tables
for the math functions, computed with Python's Decimal at 120 digits. Needs
no packages. Run: tools/gen-math-tables.py (rewrites the region in place)

  - 2/pi in 24-bit pieces, for exact range reduction of sin/cos/tan;
  - g(x) = erfc(x) * exp(x^2) as Taylor polynomials around interval
    midpoints, from the ODE g' = 2 x g - 2/sqrt(pi);
  - Chebyshev interpolants (converted to powers of x - mid) of tgamma on
    [1, 2] and of lgamma(x) / ((x - 1)(x - 2)) on [0.5, 1], [1, 2], [2, 3].
"""
from decimal import Decimal as D, getcontext
from fractions import Fraction
import struct

getcontext().prec = 120


def pi():
    getcontext().prec += 2
    three = D(3)
    lasts, t, s, n, na, d, da = 0, three, 3, 1, 0, 0, 24
    while s != lasts:
        lasts = s
        n, na = n + na, na + 8
        d, da = d + da, da + 32
        t = (t * n) / d
        s += t
    getcontext().prec -= 2
    return +s


PI = pi()


def cos(x):
    getcontext().prec += 2
    i, lasts, s, fact, num, sign = 0, 0, D(1), 1, D(1), 1
    while s != lasts:
        lasts = s
        i += 2
        fact *= i * (i - 1)
        num *= x * x
        sign *= -1
        s += num / fact * sign
    getcontext().prec -= 2
    return +s


def f32(x):
    """Nearest float to x (round to nearest even), as a Python float."""
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def flit(x):
    """A C float literal that reads back as exactly f32(x)."""
    v = f32(x)
    if v == 0:
        return "0.0f"
    for p in range(6, 12):
        s = f"{v:.{p}e}"
        if f32(float(s)) == v:
            return s + "f"
    return f"{v:.9e}f"


# ---------------------------------------------------------------- 2/pi
def two_over_pi_chunks(n):
    """c_j: bits 24j+1 .. 24j+24 of the binary expansion of 2/pi, as integers."""
    v = 2 / PI
    bits = int(v * (D(2) ** (24 * n)))  # floor(2/pi * 2^(24n))
    return [(bits >> (24 * (n - 1 - j))) & 0xFFFFFF for j in range(n)]


# ---------------------------------------------------------------- erfc
def erfc(x):
    """erfc(x) for x >= 0, from the positive series of erf."""
    x = D(x)
    # erf(x) = 2/sqrt(pi) exp(-x^2) sum 2^n x^(2n+1) / (1*3*...*(2n+1))
    term = x
    s = term
    n = 0
    while True:
        n += 1
        term = term * 2 * x * x / (2 * n + 1)
        s += term
        if term < s * D(10) ** -110:
            break
    erf = 2 / PI.sqrt() * (-x * x).exp() * s
    return 1 - erf


ERFC_LO, ERFC_HI, ERFC_W, ERFC_DEG = D("0.0"), D("10.25"), D("0.25"), 8


def erfc_table():
    rows = []
    a = ERFC_LO + ERFC_W / 2
    k2 = 2 / PI.sqrt()
    while a < ERFC_HI:
        c = [erfc(a) * (a * a).exp()]
        c.append(2 * a * c[0] - k2)
        for n in range(1, ERFC_DEG):
            c.append((2 * a * c[n] + 2 * c[n - 1]) / (n + 1))
        rows.append(c)
        a += ERFC_W
    return rows


# ---------------------------------------------------------------- gamma
def bernoulli(n):
    """B_0..B_n (B_1 = +1/2 convention unused here)."""
    A = [Fraction(0)] * (n + 1)
    B = []
    for m in range(n + 1):
        A[m] = Fraction(1, m + 1)
        for j in range(m, 0, -1):
            A[j - 1] = j * (A[j - 1] - A[j])
        B.append(A[0])
    return B


BERN = bernoulli(60)
LN2PI_2 = (2 * PI).ln() / 2


def lgamma(x):
    """ln Gamma(x) for x > 0: shift to x + 80 and use Stirling's series."""
    x = D(x)
    N = 80
    w = x + N
    s = (w - D("0.5")) * w.ln() - w + LN2PI_2
    for k in range(1, 30):
        b = BERN[2 * k]
        s += D(b.numerator) / D(b.denominator) / (2 * k * (2 * k - 1) * w ** (2 * k - 1))
    p = D(1)
    for k in range(N):
        p *= x + k
    return s - p.ln()


def cheb_fit(f, lo, hi, deg):
    """Interpolate f at deg+1 Chebyshev nodes on [lo, hi]; return the
    coefficients of the polynomial in powers of (x - mid)."""
    lo, hi = D(lo), D(hi)
    mid, hw = (lo + hi) / 2, (hi - lo) / 2
    n = deg + 1
    nodes = [cos(PI * (k + D("0.5")) / n) for k in range(n)]
    fx = [f(mid + hw * t) for t in nodes]
    a = []
    for j in range(n):
        s = sum(fx[k] * cos(PI * j * (k + D("0.5")) / n) for k in range(n))
        a.append(s * (1 if j == 0 else 2) / n)
    # Chebyshev series in t -> powers of t, then t = u / hw
    T = [[D(1)], [D(0), D(1)]]
    for j in range(2, n):
        p = [D(0)] + [2 * c for c in T[j - 1]]
        for i, c in enumerate(T[j - 2]):
            p[i] -= c
        T.append(p)
    mono = [D(0)] * n
    for j in range(n):
        for i, c in enumerate(T[j]):
            mono[i] += a[j] * c
    return [mono[i] / hw ** i for i in range(n)]


def lgr(x):
    x = D(x)
    return lgamma(x) / ((x - 1) * (x - 2))


def main():
    out = []
    w = out.append
    w("/* Tables for the math functions. */")
    n = 12
    w(f"/* 2/pi in 24-bit pieces: 2/pi = sum c[j] * 2^(-24 (j + 1)). */")
    w(f"#define KOI__TWO_OVER_PI_N {n}")
    w("static const float koi__two_over_pi[KOI__TWO_OVER_PI_N] KOI__UNUSED = {")
    ch = two_over_pi_chunks(n)
    for i in range(0, n, 4):
        w("  " + ", ".join(f"{c}.0f" for c in ch[i:i + 4]) + ",")
    w("};")
    w("")
    rows = erfc_table()
    w("/* erfc(x) = exp(-x^2) * g(x); g as Taylor polynomials in (x - mid) on")
    w(f" * intervals of width {ERFC_W} from {ERFC_LO}, highest power first. */")
    w(f"#define KOI__ERFC_LO {ERFC_LO}f")
    w(f"#define KOI__ERFC_W {ERFC_W}f")
    w(f"#define KOI__ERFC_N {len(rows)}")
    w(f"#define KOI__ERFC_DEG {ERFC_DEG}")
    w(f"static const float koi__erfc_g[KOI__ERFC_N * (KOI__ERFC_DEG + 1)] KOI__UNUSED = {{")
    for r in rows:
        w("  " + ", ".join(flit(c) for c in reversed(r)) + ",")
    w("};")
    w("")

    def poly(name, cs, comment):
        w(f"/* {comment} Highest power first. */")
        w(f"static const float {name}[{len(cs)}] KOI__UNUSED = {{")
        rc = list(reversed(cs))
        for i in range(0, len(rc), 4):
            w("  " + ", ".join(flit(c) for c in rc[i:i + 4]) + ",")
        w("};")
        w("")

    poly("koi__tgamma_1_2", cheb_fit(lambda x: lgamma(x).exp(), 1, 2, 12),
         "tgamma(x) on [1, 2], in powers of (x - 1.5).")
    poly("koi__lgr_05_1", cheb_fit(lgr, "0.5", 1, 12),
         "lgamma(x) / ((x - 1)(x - 2)) on [0.5, 1], in powers of (x - 0.75).")
    poly("koi__lgr_1_2", cheb_fit(lgr, 1, 2, 12),
         "lgamma(x) / ((x - 1)(x - 2)) on [1, 2], in powers of (x - 1.5).")
    poly("koi__lgr_2_3", cheb_fit(lgr, 2, 3, 10),
         "lgamma(x) / ((x - 1)(x - 2)) on [2, 3], in powers of (x - 2.5).")
    # Taylor series, highest power first.
    tanh = []  # tanh x = sum_{n>=1} 2^2n (2^2n - 1) B_2n x^(2n-1) / (2n)!
    from math import factorial, comb
    for n in range(1, 14):
        b = BERN[2 * n]
        tanh.append(Fraction(2 ** (2 * n) * (2 ** (2 * n) - 1)) * b / factorial(2 * n))
    poly("koi__tanh_series", [D(c.numerator) / D(c.denominator) for c in tanh],
         "tanh(x) = x * P(x^2) for |x| < 0.55: coefficients of P.")
    asin = [Fraction(comb(2 * n, n), 4 ** n * (2 * n + 1)) for n in range(1, 14)]
    poly("koi__asin_series", [D(c.numerator) / D(c.denominator) for c in asin],
         "asin(x) = x + x^3 * P(x^2) for |x| <= 0.5: coefficients of P.")
    # Constants as float-float pairs (hi = nearest float, lo = rest).
    w("/* Constants: _H is the nearest float, _L the rest. */")
    consts = [("PI", PI), ("PIO2", PI / 2), ("LN2", D(2).ln()), ("INVLN2", 1 / D(2).ln()),
              ("INVLN10", 1 / D(10).ln()), ("TWO_THIRDS", D(2) / 3), ("LN_SQRT_2PI", LN2PI_2),
              ("LNPI", PI.ln()), ("INVSQRTPI2", 2 / PI.sqrt())]
    for name, v in consts:
        h = f32(v)
        w(f"#define KOI__{name}_H {flit(h)}")
        w(f"#define KOI__{name}_L {flit(v - D(h))}")
    # ln2 with 15 significant bits, so k * hi is exact for |k| < 512.
    ln2 = D(2).ln()
    hi = D(int(ln2 * 2 ** 15)) / 2 ** 15
    w(f"#define KOI__LN2_EXP_H {flit(hi)} /* 15 bits: k * this is exact */")
    w(f"#define KOI__LN2_EXP_L {flit(ln2 - hi)}")
    w("")
    from region import write_region
    write_region("math-tables", "\n".join(out))


if __name__ == "__main__":
    main()
