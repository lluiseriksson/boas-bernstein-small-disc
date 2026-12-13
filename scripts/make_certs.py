#!/usr/bin/env python3
"""Generate the rational certificates in certs/ (floating point is used only to
FIND candidates; every claim is re-checked exactly by verify/verify_zero_float.py).

usage: python scripts/make_certs.py [witness_raw.json]
"""
import json
import os
import sys
from fractions import Fraction

import numpy as np
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "verify"))
from exactlib import G, certify_sup_sq_upper, zeros_outside_closed_disc  # noqa: E402

CERTS = os.path.join(HERE, "..", "certs")
TH = np.linspace(0, 2 * np.pi, 1 << 16, endpoint=False)
E = np.exp(1j * TH)


def rat(x, den=10**9):
    return Fraction(int(round(x * den)), den)


def frac_str(f):
    return "%d/%d" % (f.numerator, f.denominator)


def maxabs(coef_low, r=1.0):
    c = np.array(coef_low[::-1], dtype=complex)
    v = np.abs(np.polyval(c, r * E))
    i = int(np.argmax(v))
    f = lambda t: -abs(np.polyval(c, r * np.exp(1j * t)))
    res = minimize_scalar(f, bounds=(TH[i] - 1e-3, TH[i] + 1e-3), method="bounded",
                          options={"xatol": 1e-15})
    return -res.fun, res.x


def s_of_theta(t):
    # z(s) = (1 - s^2 + 2 i s)/(1 + s^2) = e^{i t}  <=>  s = tan(t/2)
    return np.tan(t / 2.0)


def build_cert(n, k, coeffs_low_complex, tag, den=10**16):
    kq = Fraction(k).limit_denominator(1000)
    cq = [(rat(c.real, den), rat(c.imag, den)) for c in coeffs_low_complex]
    p = [G(a, b) for a, b in cq]
    assert zeros_outside_closed_disc(p, kq), (tag, n, k, "zeros")
    pc = [complex(float(a), float(b)) for a, b in cq]
    M, _ = maxabs(pc)
    dpc = [j * pc[j] for j in range(1, n + 1)]
    D, tD = maxabs(dpc)
    for slack in (1e-12, 1e-10, 1e-8, 1e-6):
        U = Fraction(M * M * (1 + slack)).limit_denominator(10**15)
        if U <= Fraction(M * M):
            continue
        if certify_sup_sq_upper(p, U):
            break
    else:
        raise RuntimeError("sup certificate failed %s %s %s" % (tag, n, k))
    t = tD % (2 * np.pi)
    if abs(t - np.pi) < 1e-6:
        t = np.pi - 1e-6
    s0 = Fraction(s_of_theta(t)).limit_denominator(10**16)
    from exactlib import circle_point, peval, pder, qdiv
    d2 = peval(pder(p), circle_point(s0)).abs2()
    L2 = qdiv(d2, U)
    L2f = Fraction(int(L2 * 10**15), 10**15)
    ratio = float(L2) ** 0.5
    return dict(n=n, k=frac_str(kq), coeffs=[[frac_str(a), frac_str(b)] for a, b in cq],
                U=frac_str(U), s0=frac_str(s0), L2=frac_str(L2f),
                ratio_lower=ratio, govil=n / (1 + float(kq) ** n))


def theorem_a_poly(n, k, eps):
    sstar = max(np.sin(np.pi * (2 * l + 1) / n) for l in range(n))
    gam = 0.5 * (sstar + (k + k ** (n - 1)) * sstar / (1 + k ** n))
    c = np.zeros(n + 1, dtype=complex)
    c[n] = 1.0
    c[0] = k ** n
    R = np.zeros(n + 1, dtype=complex)
    R[n] += -gam
    R[0] += gam
    R[1] += 1j
    R[n - 1] += 1j
    return c + eps * R


def ratio_num(c):
    c = np.asarray(c)
    M = np.abs(np.polyval(c[::-1], E)).max()
    d = np.array([j * c[j] for j in range(1, len(c))])
    return np.abs(np.polyval(d[::-1], E)).max() / M


def main():
    os.makedirs(CERTS, exist_ok=True)
    # ---------------- Theorem A witnesses
    out = []
    for n in range(2, 9):
        for k in (0.2, 0.5, 0.8):
            best = None
            for eps in np.geomspace(1e-11, 0.3, 140):
                c = theorem_a_poly(n, k, eps)
                if np.min(np.abs(np.roots(c[::-1]))) <= k * (1 + 1e-7):
                    continue
                r = ratio_num(c)
                if best is None or r > best[0]:
                    best = (r, eps)
            c = theorem_a_poly(n, k, best[1])
            cert = build_cert(n, k, c, "A")
            cert["eps"] = best[1]
            out.append(cert)
            print("A", n, k, cert["ratio_lower"], cert["govil"], cert["ratio_lower"] - cert["govil"], flush=True)
    json.dump(dict(description="Theorem A: certified first-order deformations of z^n + k^n "
                   "(R = -gamma (z^n - 1) + i (z + z^{n-1}))", certs=out),
              open(os.path.join(CERTS, "theoremA_witnesses.json"), "w"), indent=1)

    # ---------------- table witnesses from the numerical search
    raw = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else {}
    out = []
    for key, w in sorted(raw.items(), key=lambda kv: (kv[1]["n"], kv[1]["k"])):
        n, k = w["n"], w["k"]
        z = np.array(w["zr"]) + 1j * np.array(w["zi"])
        z = z * (1 + 2e-7)              # push zeros strictly outside |z| = k
        c = np.poly(z)[::-1]
        try:
            cert = build_cert(n, k, c, "T")
        except AssertionError:
            z = z * (1 + 1e-5)
            cert = build_cert(n, k, np.poly(z)[::-1], "T")
        out.append(cert)
        print("T", n, k, cert["ratio_lower"], cert["govil"], cert["ratio_lower"] - cert["govil"], flush=True)
    if out:
        json.dump(dict(description="Certified lower bounds for C(n,k)", certs=out),
                  open(os.path.join(CERTS, "witnesses.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
