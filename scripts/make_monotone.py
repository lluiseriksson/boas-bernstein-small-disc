#!/usr/bin/env python3
"""Certificate for the failure of radial monotonicity (floats only to locate points)."""
import json, os, sys
from fractions import Fraction
import numpy as np
from scipy.optimize import minimize_scalar
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "verify"))
from exactlib import G, certify_sup_sq_upper
zs = [Fraction(-3, 1000) - Fraction(146, 1000) * 1j if False else None]
roots = [complex(-0.003, -0.146), complex(-0.162, 4.493), complex(0.058, 2.191), complex(0.1, -6.588)]
c = np.poly(roots)[::-1]                       # low -> high
cq = [(Fraction(x.real).limit_denominator(10**9), Fraction(x.imag).limit_denominator(10**9)) for x in c]
pc = np.array([complex(float(a), float(b)) for a, b in cq])
dpc = np.array([j * pc[j] for j in range(1, len(pc))])
TH = np.linspace(0, 2 * np.pi, 1 << 17, endpoint=False)
def argmax(cl, r):
    f = lambda t: -abs(np.polyval(cl[::-1], r * np.exp(1j * t)))
    v = [-f(t) for t in TH]; i = int(np.argmax(v))
    res = minimize_scalar(f, bounds=(TH[i] - 1e-4, TH[i] + 1e-4), method="bounded", options={"xatol": 1e-15})
    return -res.fun, res.x
r2 = Fraction(21, 20)
M1, _ = argmax(pc, 1.0); D1, t1 = argmax(dpc, 1.0)
M2, t2 = argmax(pc, 1.05); D2, _ = argmax(dpc, 1.05)
print("f(1)=", D1 / M1, "f(1.05)=", 1.05 * D2 / M2)
p = [G(a, b) for a, b in cq]
dp = [G(j * a, j * b) for j, (a, b) in enumerate(cq)][1:]
U1 = Fraction(M1 * M1 * (1 + 1e-11)).limit_denominator(10**14)
V2 = Fraction(D2 * D2 * (1 + 1e-11)).limit_denominator(10**14)
assert certify_sup_sq_upper(p, U1) and certify_sup_sq_upper(dp, V2, r2)
s1 = Fraction(np.tan(t1 / 2)).limit_denominator(10**12)
s2 = Fraction(np.tan(t2 / 2)).limit_denominator(10**12)
fs = lambda f: "%d/%d" % (f.numerator, f.denominator)
json.dump(dict(description="quartic P with r M(P',r)/M(P,r) larger at r=1 than at r=21/20",
               roots_approx=[[z.real, z.imag] for z in roots],
               coeffs=[[fs(a), fs(b)] for a, b in cq], r2=fs(r2), U1=fs(U1), V2=fs(V2), s1=fs(s1), s2=fs(s2),
               f1_approx=D1 / M1, f2_approx=1.05 * D2 / M2),
          open(os.path.join(HERE, "..", "certs", "monotone.json"), "w"), indent=1)
