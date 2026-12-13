#!/usr/bin/env python3
"""Layer (b): independent 50-digit mpmath audit (non-rigorous cross-check).

HP1  Theorem A: the deformation P_eps = z^n + k^n + eps R, R = -gamma(z^n-1) + i(z+z^{n-1}),
     beats n/(1+k^n) for small eps, zeros move outward, 2 <= n <= 10, k in (0,1) grid.
HP2  Theorem B extremal trigonometric polynomial: max T = t and n t - G = 2n/(n+2).
HP3  Theorem B asymptotics: (n - ratio(P_{n,k}))/k^n -> 2n/(n+2) as k -> 0.
HP4  n = 2 family: Gamma(k) from the cubic agrees with direct maximisation, exceeds 2/(1+k^2),
     and (2 - Gamma(k))/k^2 -> 1.
HP5  The radial-monotonicity counterexample.
Prints HP_ALL_PASS on success.
"""
import json
import os
import sys

import mpmath as mp

mp.mp.dps = 50
HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []


def check(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        FAIL.append(m)


def polyval(c_low, z):
    r = mp.mpc(0)
    for a in reversed(c_low):
        r = r * z + a
    return r


def deriv(c_low):
    return [j * c_low[j] for j in range(1, len(c_low))]


def sup_abs(c_low, r=1, grid=720):
    best = mp.mpf(0)
    bt = mp.mpf(0)
    for i in range(grid):
        t = 2 * mp.pi * i / grid
        v = abs(polyval(c_low, r * mp.expjpi(2 * mp.mpf(i) / grid)))
        if v > best:
            best, bt = v, t
    f = lambda t: -abs(polyval(c_low, r * mp.exp(1j * t)))
    # golden-section refinement on the bracket
    a, b = bt - 2 * mp.pi / grid, bt + 2 * mp.pi / grid
    gr = (mp.sqrt(5) - 1) / 2
    c1, d1 = b - gr * (b - a), a + gr * (b - a)
    for _ in range(140):
        if f(c1) < f(d1):
            b = d1
        else:
            a = c1
        c1, d1 = b - gr * (b - a), a + gr * (b - a)
    return max(best, -f((a + b) / 2))


def ratio(c_low, grid=720):
    return sup_abs(deriv(c_low), grid=grid) / sup_abs(c_low, grid=grid)


# ---------------------------------------------------------------- HP1
ok1 = True
for n in range(2, 11):
    for k in (mp.mpf(1) / 10, mp.mpf(3) / 10, mp.mpf(1) / 2, mp.mpf(7) / 10, mp.mpf(9) / 10):
        sstar = max(mp.sin(mp.pi * (2 * l + 1) / n) for l in range(n))
        gam = (sstar + (k + k ** (n - 1)) * sstar / (1 + k ** n)) / 2
        assert (k + k ** (n - 1)) * sstar / (1 + k ** n) < gam < sstar
        eps = k ** n * mp.mpf(10) ** (-6)
        c = [mp.mpc(0)] * (n + 1)
        c[n] += 1 - eps * gam
        c[0] += k ** n + eps * gam
        c[1] += 1j * eps
        c[n - 1] += 1j * eps
        rts = mp.polyroots(list(reversed(c)), maxsteps=200, extraprec=200)
        out = min(abs(z) for z in rts) > k
        r = ratio(c, grid=360 * n)
        gain = r - n / (1 + k ** n)
        # first-order prediction: eps * n (sstar - gam)/(1+k^n)
        pred = eps * n * (sstar - gam) / (1 + k ** n)
        ok1 = ok1 and out and gain > 0 and abs(gain / pred - 1) < mp.mpf(1) / 100
check(ok1, "HP1 Theorem A deformation: zeros move outward and ratio gain matches eps n (s*-gamma)/(1+k^n), 2<=n<=10")

# ---------------------------------------------------------------- HP2
ok2 = True
for n in range(3, 21):
    al = mp.mpf(n) / (n + 2)
    T = lambda th: 2 * al * (mp.cos(th) + mp.cos((n - 1) * th)) - al ** 2 * mp.cos((n - 2) * th) - mp.cos(n * th)
    tmax = max(T(2 * mp.pi * i / (400 * n)) for i in range(400 * n))
    t = 1 + al ** 2
    Gv = 2 * al * (n - 1) + 2 * al - 2 * al ** 2
    ok2 = ok2 and tmax <= t + mp.mpf(10) ** (-40) and t - tmax < mp.mpf(10) ** (-4) and abs(n * t - Gv - mp.mpf(2 * n) / (n + 2)) < mp.mpf(10) ** (-45)
check(ok2, "HP2 extremal T: max T = 1 + alpha^2 (attained), n t - G = 2n/(n+2), 3<=n<=20")

# ---------------------------------------------------------------- HP3
ok3 = True
for n in range(2, 7):
    al = mp.mpf(n) / (n + 2)
    errs = []
    for k in (mp.mpf(1) / 100, mp.mpf(1) / 1000):
        kn = k ** n
        c = [mp.mpc(0)] * (n + 1)
        c[n] = 1
        if n == 2:
            c[1] += 2 * kn
        else:
            c[n - 1] += 2 * al * kn
            c[1] += 2 * al * kn
            c[2] -= al ** 2 * kn
        c[0] -= (1 + 5 * k) * kn
        rts = mp.polyroots(list(reversed(c)), maxsteps=300, extraprec=300)
        ok3 = ok3 and min(abs(z) for z in rts) > k
        r = ratio(c, grid=360 * n)
        errs.append(abs((n - r) / kn - mp.mpf(2 * n) / (n + 2)))
    ok3 = ok3 and errs[1] < errs[0] and errs[1] < 6 * n * mp.mpf(1) / 1000 + mp.mpf(10) ** (-6)
check(ok3, "HP3 (n - ratio(P_{n,k}))/k^n -> 2n/(n+2) with O(k) error, 2<=n<=6")


# ---------------------------------------------------------------- HP4
def Rfam(a, k):
    b, c = a - k, -a * k
    A, B, C = 4 * c, 2 * b * (1 - (-c)) * 0 + 2 * b * (1 + c), b * b + (1 - c) ** 2
    xs = [mp.mpf(-1), mp.mpf(1)]
    xv = -B / (2 * A)
    if -1 < xv < 1:
        xs.append(xv)
    m = max(A * x * x + B * x + C for x in xs)
    return (2 + abs(b)) / mp.sqrt(m)


ok4 = True
for k in (mp.mpf(1) / 100, mp.mpf(1) / 10, mp.mpf(3) / 10, mp.mpf(1) / 2, mp.mpf(7) / 10, mp.mpf(9) / 10):
    roots = mp.polyroots([k, 6 * k - 4 * k ** 2 - 1, 2 - 4 * k + 2 * k ** 2 - k ** 3, k ** 2 - 2 * k], maxsteps=200, extraprec=200)
    cands = [mp.re(z) for z in roots if abs(mp.im(z)) < mp.mpf(10) ** (-30) and mp.re(z) > k]
    gam = max(Rfam(a, k) for a in cands)
    # direct maximisation on a grid + golden refinement
    grid = [k + 3 * (mp.mpf(i) / 3000) ** 3 for i in range(1, 3001)]
    vals = [Rfam(a, k) for a in grid]
    direct = max(vals)
    ok4 = ok4 and abs(gam - direct) < mp.mpf(10) ** (-5) and gam >= direct - mp.mpf(10) ** (-30) and gam > 2 / (1 + k ** 2)
    if k == mp.mpf(1) / 100:
        ok4 = ok4 and abs((2 - gam) / k ** 2 - 1) < mp.mpf(5) / 100
check(ok4, "HP4 n=2 family: cubic root gives Gamma(k) = direct max > 2/(1+k^2); (2-Gamma)/k^2 ~ 1")

# ---------------------------------------------------------------- HP5
mono = json.load(open(os.path.join(HERE, "..", "certs", "monotone.json")))
c = [mp.mpc(mp.mpf(mp.fraction(*map(int, a.split("/")))), mp.mpf(mp.fraction(*map(int, b.split("/"))))) for a, b in mono["coeffs"]]


def f(r):
    return r * sup_abs(deriv(c), r, grid=4000) / sup_abs(c, r, grid=4000)


f1, f2 = f(mp.mpf(1)), f(mp.mpf(21) / 20)
check(f1 > f2 and abs(f1 - mp.mpf("1.48185429637")) < mp.mpf(10) ** (-8), "HP5 monotonicity counterexample: f(1)=%s > f(21/20)=%s" % (mp.nstr(f1, 15), mp.nstr(f2, 15)))

if FAIL:
    print("FAILURES", len(FAIL))
    sys.exit(1)
print("HP_ALL_PASS")
