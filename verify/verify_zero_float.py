#!/usr/bin/env python3
"""Layer (a): exact rational verification (zero float, no '/' and no '**').

Checks
  B1  Theorem B algebra: for 2 <= n <= 60 the Fejer-Riesz minimiser
      h = (1 + z^n - alpha (z + z^{n-1}))/sqrt2, alpha = n/(n+2), gives
      t - T = |h|^2, the normal equations, and n t - G = 2n/(n+2).
  B2  Theorem B explicit near-extremal polynomials P_{n,k}: zeros in |z| > k
      (Schur-Cohn), sup|P|^2 bound (Sturm), certified ratio > n/(1+k^n).
  A1  Theorem A witnesses (first-order deformations of z^n + k^n).
  T1  Table witnesses (certs/witnesses.json): certified C(n,k) lower bounds.
  M1  Failure of radial monotonicity of r M(P',r)/M(P,r) (certs/monotone.json).
  Q1  n = 2 family identity 4ak V = (a+k)^2 (1+ak)^2 and the stationarity cubic.
Prints ALL_PASS on success.
"""
import json
import os
import sys
from fractions import Fraction as Q

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exactlib import (G, ONE, ZERO, certify_sup_sq_upper, circle_point, gq, pder,
                      peval, qdiv, qpow, zeros_outside_closed_disc)

HERE = os.path.dirname(os.path.abspath(__file__))
CERTS = os.path.join(HERE, "..", "certs")
FAIL = []


def check(cond, msg):
    if cond:
        print("PASS", msg)
    else:
        print("FAIL", msg)
        FAIL.append(msg)


def rq(s):
    return Q(s)


# ------------------------------------------------------------------ B1
def laurent_abs2(h):
    """|h(e^{i th})|^2 = sum_m r_m e^{i m th}; return dict m -> r_m (real h)."""
    n = len(h) - 1
    r = {}
    for m in range(-n, n + 1):
        s = ZERO
        for j in range(n + 1):
            if 0 <= j + m <= n:
                s = s + h[j + m] * h[j]
        r[m] = s
    return r


def theorem_b_algebra(n):
    alpha = Q(n, n + 2)
    # sqrt2 * h = (1, -alpha, 0..0, -alpha, 1); for n = 2 the two middle terms merge
    hh = [ZERO] * (n + 1)
    hh[0] = hh[0] + ONE
    hh[n] = hh[n] + ONE
    hh[1] = hh[1] - alpha
    hh[n - 1] = hh[n - 1] - alpha
    r2 = laurent_abs2(hh)          # = 2 |h|^2
    r = {m: qdiv(v, 2) for m, v in r2.items()}   # |h|^2
    # T(th) = sum_{m=1}^{n-1} tau_m cos(m th) - cos(n th),  t - T = |h|^2
    # cos coefficient of |h|^2 at m >= 1 is 2 r_m ; so tau_m = -2 r_m, and t = r_0
    ok = (2 * r[n] == ONE)         # cos(n th) coefficient of |h|^2 must be +1
    t = r[0]
    tau = {m: -2 * r[m] for m in range(1, n)}
    Gv = sum(((n - m) * tau[m] for m in range(1, n)), ZERO)
    val = n * t - Gv
    ok = ok and val == Q(2 * n, n + 2)
    # objective = || h * D_n ||^2 where D_n = 1 + z + ... + z^{n-1}; normal equations
    c = [ZERO] * (2 * n)
    for s in range(2 * n):
        for j in range(max(0, s - n + 1), min(s, n) + 1):
            c[s] = c[s] + hh[j]
    obj2 = sum((x * x for x in c), ZERO)        # = 2 * objective
    ok = ok and obj2 == 2 * val
    for j in range(1, n):
        # d/dh_j sum_s c_s^2 = 2 sum_{s: j in window(s)} c_s
        g = sum((c[s] for s in range(2 * n) if max(0, s - n + 1) <= j <= min(s, n)), ZERO)
        ok = ok and g == 0
    # explicit tau for the paper: tau_1 = tau_{n-1} = 2 alpha, tau_{n-2} = -alpha^2 (n >= 4)
    if n >= 4:
        exp = {m: ZERO for m in range(1, n)}
        exp[1] = exp[1] + 2 * alpha
        exp[n - 1] = exp[n - 1] + 2 * alpha
        exp[n - 2] = exp[n - 2] - alpha * alpha
        ok = ok and all(exp[m] == tau[m] for m in range(1, n)) and t == 1 + alpha * alpha
    if n == 3:
        ok = ok and tau[1] == 2 * alpha - alpha * alpha and tau[2] == 2 * alpha and t == 1 + alpha * alpha
    if n == 2:
        ok = ok and tau[1] == 4 * alpha and t == 1 + 2 * alpha * alpha
    return ok


ok_b1 = all(theorem_b_algebra(n) for n in range(2, 61))
check(ok_b1, "B1 Fejer-Riesz minimiser: value n t - G = 2n/(n+2), normal equations, explicit tau (2 <= n <= 60)")


# ------------------------------------------------------------------ B2
def theorem_b_poly(n, k, lam):
    """P_{n,k}(z) = z^n + k^n (sum_m tau_m z^{n-m}) - (1 + lam k) k^n, coefficients low->high."""
    alpha = Q(n, n + 2)
    kn = qpow(k, n)
    p = [G(0)] * (n + 1)
    p[n] = G(1)
    if n == 2:
        p[1] = p[1] + G(2 * kn)                 # tau_1 = 2 (n = 2)
    else:
        p[n - 1] = p[n - 1] + G(2 * alpha * kn)  # m = 1
        p[1] = p[1] + G(2 * alpha * kn)          # m = n-1
        if n == 3:
            p[2] = p[2] - G(alpha * alpha * kn)  # m = n-2 = 1 merges with z^{n-1} = z^2
        else:
            p[2] = p[2] - G(alpha * alpha * kn)  # m = n-2 -> z^2
    p[0] = p[0] - G((1 + lam * k) * kn)
    return p


def theorem_b_bound(n, k, lam):
    """Explicit lower bound of the theorem: (n + k^n Gv) / (1 + k^n (t + lam k) + k^{2n} F^2 / 2)
    with F = 1 + sum |tau_m|; returned as (num, den) with ratio >= num/den."""
    alpha = Q(n, n + 2)
    if n == 2:
        tau = {1: Q(2)}
        t = Q(3, 2)
    elif n == 3:
        tau = {1: 2 * alpha - alpha * alpha, 2: 2 * alpha}
        t = 1 + alpha * alpha
    else:
        tau = {m: ZERO for m in range(1, n)}
        tau[1] = tau[1] + 2 * alpha
        tau[n - 1] = tau[n - 1] + 2 * alpha
        tau[n - 2] = tau[n - 2] - alpha * alpha
        t = 1 + alpha * alpha
    Gv = sum(((n - m) * tau[m] for m in tau), ZERO)
    F = 1 + sum((abs(v) for v in tau.values()), ZERO)
    kn = qpow(k, n)
    num = n + kn * Gv
    den = 1 + kn * (t + lam * k) + qdiv(kn * kn * F * F, 2)
    return num, den, n * t - Gv


ok_b2 = True
rows_b2 = []
for n in range(2, 9):
    for k in (Q(1, 20), Q(1, 10), Q(1, 5)):
        lam = Q(5)
        p = theorem_b_poly(n, k, lam)
        zo = zeros_outside_closed_disc(p, k)
        num, den, cval = theorem_b_bound(n, k, lam)
        sup_ok = certify_sup_sq_upper(p, den * den)          # sup |P|^2 < den^2
        d1 = peval(pder(p), G(1))
        exact_num = d1.re == num and d1.im == 0                # P'(1) = n + k^n G
        kn = qpow(k, n)
        govil_beaten = num * num * (1 + kn) * (1 + kn) > n * n * den * den
        ok = zo and sup_ok and exact_num and cval == Q(2 * n, n + 2)
        ok_b2 = ok_b2 and ok
        rows_b2.append((n, str(k), zo, sup_ok, exact_num, govil_beaten))
check(ok_b2, "B2 explicit P_{n,k} (lam=5): zeros in |z|>k, sup|P| <= theorem bound, P'(1) exact, 2<=n<=8, k in {1/20,1/10,1/5}")
nbeat = sum(1 for r in rows_b2 if r[5])
check(all(r[5] for r in rows_b2 if r[1] == "1/20"),
      "B2' the explicit theorem bound alone beats Govil n/(1+k^n) at k = 1/20 for 2 <= n <= 8 (%d/%d rows overall)" % (nbeat, len(rows_b2)))


# ------------------------------------------------------------------ certificate replay
def replay(cert, tag):
    n = cert["n"]
    k = rq(cert["k"])
    p = [G(rq(c[0]), rq(c[1])) for c in cert["coeffs"]]   # low -> high
    if len(p) != n + 1 or p[n].iszero():
        return False, "degree"
    if not zeros_outside_closed_disc(p, k):
        return False, "zeros"
    U = rq(cert["U"])
    if not certify_sup_sq_upper(p, U):
        return False, "sup"
    z0 = circle_point(rq(cert["s0"]))
    d2 = peval(pder(p), z0).abs2()
    L2 = qdiv(d2, U)                                       # certified ratio^2 lower bound
    kn = qpow(k, n)
    govil2 = qdiv(Q(n * n), (1 + kn) * (1 + kn))
    if not L2 > govil2:
        return False, "not above Govil"
    claimed = rq(cert["L2"])
    if not (L2 >= claimed):
        return False, "claimed L2"
    return True, "ok"


def load(name):
    with open(os.path.join(CERTS, name)) as fh:
        return json.load(fh)


wa = load("theoremA_witnesses.json")
okA = True
for c in wa["certs"]:
    r, why = replay(c, "A")
    okA = okA and r
    if not r:
        print("  A witness failed", c["n"], c["k"], why)
check(okA and len(wa["certs"]) >= 20, "A1 Theorem A deformation witnesses certified above Govil (%d instances)" % len(wa["certs"]))

wt = load("witnesses.json")
okT = True
for c in wt["certs"]:
    r, why = replay(c, "T")
    okT = okT and r
    if not r:
        print("  table witness failed", c["n"], c["k"], why)
check(okT and len(wt["certs"]) >= 20, "T1 table witnesses certified (%d instances)" % len(wt["certs"]))


# ------------------------------------------------------------------ M1
mono = load("monotone.json")
p = [G(rq(c[0]), rq(c[1])) for c in mono["coeffs"]]
dp = pder(p)
r1 = ONE
r2 = rq(mono["r2"])
# f(r) = r M(P',r)/M(P,r).  Lower bound f(1) >= |P'(z1)| / sqrt(U1), upper bound
# f(r2) <= r2 sqrt(V2) / |P(r2 z2)| ; certify f(1)^2 > f(r2)^2 exactly.
U1 = rq(mono["U1"])
V2 = rq(mono["V2"])
z1 = circle_point(rq(mono["s1"]))
z2 = circle_point(rq(mono["s2"]))
a = peval(dp, z1).abs2()
b = peval(p, G(r2) * z2).abs2()
okM = certify_sup_sq_upper(p, U1, ONE) and certify_sup_sq_upper(dp, V2, r2)
lhs = qdiv(a, U1)                      # f(1)^2 >= lhs
rhs = qdiv(r2 * r2 * V2, b)            # f(r2)^2 <= rhs
okM = okM and lhs > rhs
check(okM, "M1 r M(P',r)/M(P,r) strictly decreases from r=1 to r=%s for the certified quartic" % mono["r2"])


# ------------------------------------------------------------------ Q1  (n = 2 family)
# bivariate polynomials in (a,k) as dicts {(i,j): coeff}
def bmul(x, y):
    out = {}
    for (i, j), u in x.items():
        for (k2, l2), v in y.items():
            key = (i + k2, j + l2)
            out[key] = out.get(key, ZERO) + u * v
    return {kk: vv for kk, vv in out.items() if vv != 0}


def badd(x, y, s=ONE):
    out = dict(x)
    for kk, v in y.items():
        out[kk] = out.get(kk, ZERO) + s * v
    return {kk: vv for kk, vv in out.items() if vv != 0}


A_ = {(1, 0): ONE}
K_ = {(0, 1): ONE}
one = {(0, 0): ONE}
b_ = badd(A_, K_, -ONE)                       # b = a - k
c_ = {(1, 1): -ONE}                           # c = -a k
# V = b^2 + (1-c)^2 - b^2 (1+c)^2 / (4c);  4 c V = 4 c b^2 + 4 c (1-c)^2 - b^2 (1+c)^2
omc = badd(one, c_, -ONE)
opc = badd(one, c_)
b2 = bmul(b_, b_)
fourcV = badd(badd(bmul({(1, 1): Q(-4)}, b2), bmul({(1, 1): Q(-4)}, bmul(omc, omc))), bmul(b2, bmul(opc, opc)), -ONE)
# claim: V = (a+k)^2 (1+ak)^2 / (4ak), i.e. 4cV = -(a+k)^2 (1+ak)^2
apk = badd(A_, K_)
opak = badd(one, {(1, 1): ONE})
target = bmul({(0, 0): -ONE}, bmul(bmul(apk, apk), bmul(opak, opak)))
check(badd(fourcV, target, -ONE) == {}, "Q1 n=2 family: max|P|^2 = (a+k)^2 (1+ak)^2 / (4ak) in the vertex regime (polynomial identity)")

# stationarity cubic of log R(a)^2 = log (2+a-k)^2 - log V  (exact identity check by sampling)
def cubic(a, k):
    return (k * a * a * a + (-4 * k * k + 6 * k - 1) * a * a + (-k * k * k + 2 * k * k - 4 * k + 2) * a + k * k - 2 * k)


okc = True
for k in (Q(1, 10), Q(3, 10), Q(1, 2), Q(7, 10), Q(9, 10)):
    for a in (Q(1, 7), Q(2, 3), Q(5, 4), Q(3)):
        # derivative of F(a) = 2 log(2+a-k) - 2 log(a+k) - 2 log(1+ak) + log(a) (+const)
        dF = qdiv(2, 2 + a - k) - qdiv(2, a + k) - qdiv(2 * k, 1 + a * k) + qdiv(1, a)
        rhs_ = qdiv(-cubic(a, k), a * (a + k) * (a * k + 1) * (a - k + 2))
        okc = okc and dF == rhs_
check(okc, "Q1' stationarity of the n=2 family is the cubic k a^3 + (6k-4k^2-1) a^2 + (2-4k+2k^2-k^3) a + k^2 - 2k = 0")

if FAIL:
    print("FAILURES:", len(FAIL))
    sys.exit(1)
print("ALL_PASS")
