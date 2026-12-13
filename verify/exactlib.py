#!/usr/bin/env python3
"""Exact arithmetic toolkit (zero float, no '/' and no '**' operators).

Gaussian rationals, polynomials over Q(i), the Schur-Cohn test for zeros
outside a disc of rational radius, Sturm sequences over Q, and rational
points of the unit circle.  Everything is exact: Python ints and Fractions.
"""
from fractions import Fraction as Q

ZERO = Q(0)
ONE = Q(1)


def qdiv(a, b):
    """Exact quotient a/b of rationals without the '/' operator."""
    a = Q(a)
    b = Q(b)
    if b == 0:
        raise ZeroDivisionError("qdiv by zero")
    return a * Q(b.denominator, b.numerator)


def qpow(a, e):
    r = ONE
    for _ in range(e):
        r = r * a
    return r


class G:
    """Gaussian rational re + i*im."""

    __slots__ = ("re", "im")

    def __init__(self, re=0, im=0):
        self.re = Q(re)
        self.im = Q(im)

    def __add__(self, o):
        o = gq(o)
        return G(self.re + o.re, self.im + o.im)

    __radd__ = __add__

    def __sub__(self, o):
        o = gq(o)
        return G(self.re - o.re, self.im - o.im)

    def __rsub__(self, o):
        return gq(o) - self

    def __neg__(self):
        return G(-self.re, -self.im)

    def __mul__(self, o):
        o = gq(o)
        return G(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    __rmul__ = __mul__

    def conj(self):
        return G(self.re, -self.im)

    def abs2(self):
        return self.re * self.re + self.im * self.im

    def inv(self):
        n = self.abs2()
        return G(qdiv(self.re, n), qdiv(-self.im, n))

    def __eq__(self, o):
        o = gq(o)
        return self.re == o.re and self.im == o.im

    def __hash__(self):
        return hash((self.re, self.im))

    def iszero(self):
        return self.re == 0 and self.im == 0

    def __repr__(self):
        return "G(%s,%s)" % (self.re, self.im)


def gq(x):
    return x if isinstance(x, G) else G(x, 0)


# ---------------------------------------------------------------- polynomials
# A polynomial is a list of coefficients, index = power (low to high).

def ptrim(p):
    p = list(p)
    while len(p) > 1 and (p[-1].iszero() if isinstance(p[-1], G) else p[-1] == 0):
        p.pop()
    return p


def padd(p, q):
    n = max(len(p), len(q))
    z = G(0) if (p and isinstance(p[0], G)) or (q and isinstance(q[0], G)) else ZERO
    out = []
    for i in range(n):
        a = p[i] if i < len(p) else z
        b = q[i] if i < len(q) else z
        out.append(a + b)
    return ptrim(out)


def pscale(p, c):
    return ptrim([c * a for a in p])


def pmul(p, q):
    z = G(0) if isinstance(p[0], G) or isinstance(q[0], G) else ZERO
    out = [z] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] = out[i + j] + a * b
    return ptrim(out)


def ppow(p, e):
    r = [G(1)] if isinstance(p[0], G) else [ONE]
    for _ in range(e):
        r = pmul(r, p)
    return r


def pder(p):
    if len(p) == 1:
        return [p[0] * 0]
    return ptrim([p[i] * i for i in range(1, len(p))])


def peval(p, x):
    r = p[-1] * 1
    for a in reversed(p[:-1]):
        r = r * x + a
    return r


def deg(p):
    p = ptrim(p)
    return len(p) - 1


# ---------------------------------------------------------------- Schur-Cohn

def zeros_outside_closed_unit_disc(q):
    """True iff every zero of q (Gaussian rational coefficients, q(0) != 0)
    lies in |z| > 1.  Lemma (Schur-Cohn): with q*(z) = z^d conj(q(1/conj z)),
    q has all zeros in |z| > 1 iff |q(0)| > |a_d| and Tq = conj(q(0)) q - a_d q*
    (degree <= d-1) has all zeros in |z| > 1.  Degree 0: true iff nonzero."""
    q = ptrim([gq(c) for c in q])
    while True:
        d = deg(q)
        if d == 0:
            return not q[0].iszero()
        a0 = q[0]
        ad = q[d]
        if not (a0.abs2() > ad.abs2()):
            return False
        qstar = [q[d - j].conj() for j in range(d + 1)]
        t = padd(pscale(q, a0.conj()), pscale(qstar, -ad))
        # degree drops: coefficient of z^d is conj(a0) ad - ad conj(a0) = 0
        q = ptrim(t[:d]) if len(t) > d else ptrim(t)


def zeros_outside_closed_disc(p, k):
    """All zeros of p lie in |z| > k (k > 0 rational)."""
    k = Q(k)
    q = [gq(c) * qpow(k, j) for j, c in enumerate(p)]
    return zeros_outside_closed_unit_disc(q)


# ---------------------------------------------------------------- Sturm over Q

def qtrim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def qprimitive_pos(p):
    """Scale a rational polynomial by a POSITIVE rational to integer, content 1."""
    from math import gcd
    l = 1
    for c in p:
        l = l * c.denominator // gcd(l, c.denominator)
    ints = [int(c * l) for c in p]
    g = 0
    for c in ints:
        g = gcd(g, abs(c))
    if g == 0:
        return [ZERO]
    return [Q(c, g) for c in ints]


def qrem(a, b):
    a = qtrim(a)
    b = qtrim(b)
    lb = b[-1]
    a = list(a)
    while len(a) >= len(b) and not (len(a) == 1 and a[0] == 0):
        c = qdiv(a[-1], lb)
        sh = len(a) - len(b)
        for i, bc in enumerate(b):
            a[sh + i] = a[sh + i] - c * bc
        a.pop()
        a = qtrim(a) if a else [ZERO]
        if len(a) < len(b):
            break
    return qtrim(a) if a else [ZERO]


def qder(p):
    if len(p) == 1:
        return [ZERO]
    return qtrim([p[i] * i for i in range(1, len(p))])


def sign(x):
    return (x > 0) - (x < 0)


def sturm_real_root_count(p):
    """Number of distinct real roots of the rational polynomial p."""
    p = qprimitive_pos(qtrim(p))
    if len(p) == 1:
        return 0
    seq = [p, qprimitive_pos(qder(p))]
    while len(seq[-1]) > 1 or seq[-1][0] != 0:
        r = qrem(seq[-2], seq[-1])
        if len(r) == 1 and r[0] == 0:
            break
        seq.append(qprimitive_pos([-c for c in r]))
        if len(seq[-1]) == 1:
            break

    def var(signs):
        s = [x for x in signs if x != 0]
        return sum(1 for i in range(len(s) - 1) if s[i] != s[i + 1])

    pinf = [sign(f[-1]) for f in seq]
    minf = [sign(f[-1]) * (1 if (len(f) - 1) % 2 == 0 else -1) for f in seq]
    return var(minf) - var(pinf)


def positive_on_real_line(F):
    """F rational polynomial: F(s) > 0 for every real s, and deg F even with
    positive leading coefficient (so F > 0 also 'at infinity')."""
    F = qtrim(F)
    if (len(F) - 1) % 2 != 0 or F[-1] <= 0:
        return False
    if peval_q(F, ZERO) <= 0:
        return False
    return sturm_real_root_count(F) == 0


def peval_q(p, x):
    r = p[-1]
    for a in reversed(p[:-1]):
        r = r * x + a
    return r


# ---------------------------------------------------------------- circle

def circle_point(s):
    """Rational point z(s) = (1 - s^2 + 2 i s)/(1 + s^2) on |z| = 1."""
    s = Q(s)
    d = ONE + s * s
    return G(qdiv(ONE - s * s, d), qdiv(2 * s, d))


def sup_sq_on_circle_poly(p, r=ONE):
    """Return the rational polynomial N(s) with |p(r z(s))|^2 (1+s^2)^{2n} = N(s),
    n = deg p, together with n.  p has Gaussian rational coefficients."""
    p = [gq(c) for c in ptrim([gq(c) for c in p])]
    n = deg(p)
    r = Q(r)
    num = [G(1), G(0, 2), G(-1)]          # 1 + 2 i s - s^2  (numerator of z(s))
    den = [G(1), G(0), G(1)]              # 1 + s^2
    acc = [G(0)]
    for j, a in enumerate(p):
        term = pmul(ppow(num, j), ppow(den, n - j))
        acc = padd(acc, pscale(term, a * qpow(r, j)))
    A = qtrim([c.re for c in acc])
    B = qtrim([c.im for c in acc])
    N = qadd(qmul(A, A), qmul(B, B))
    return N, n


def qadd(p, q):
    n = max(len(p), len(q))
    return qtrim([(p[i] if i < len(p) else ZERO) + (q[i] if i < len(q) else ZERO) for i in range(n)])


def qmul(p, q):
    out = [ZERO] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] = out[i + j] + a * b
    return qtrim(out)


def qpoly_pow(p, e):
    r = [ONE]
    for _ in range(e):
        r = qmul(r, p)
    return r


def certify_sup_sq_upper(p, U, r=ONE):
    """Certify max_{|z|=r} |p(z)|^2 < U exactly (Sturm)."""
    N, n = sup_sq_on_circle_poly(p, r)
    W = qpoly_pow([ONE, ZERO, ONE], 2 * n)
    F = qadd([Q(U) * c for c in W], [-c for c in N])
    return positive_on_real_line(F)


def value_sq_at(p, z):
    return peval([gq(c) for c in p], z).abs2()
