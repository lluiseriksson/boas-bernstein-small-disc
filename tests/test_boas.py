"""Layer (c): pytest -W error, with negative controls."""
import copy
import json
import os
import sys
from fractions import Fraction as Q

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "verify"))

from ast_audit import audit  # noqa: E402
from exactlib import (G, certify_sup_sq_upper, circle_point, peval, qpow,  # noqa: E402
                      sturm_real_root_count, zeros_outside_closed_disc)

CERTS = os.path.join(HERE, "..", "certs")


def load(name):
    with open(os.path.join(CERTS, name)) as fh:
        return json.load(fh)


def test_ast_audit_zero_float():
    for f in ("exactlib.py", "verify_zero_float.py"):
        assert audit(os.path.join(HERE, "..", "verify", f)) == (0, 0, 0)


@pytest.mark.parametrize("n", [2, 3, 5, 8])
@pytest.mark.parametrize("k", [Q(1, 5), Q(1, 2), Q(4, 5)])
def test_govil_polynomial_is_on_the_boundary(n, k):
    # z^n + k^n has all zeros ON |z| = k: excluded by the strict test, accepted for k' < k
    p = [G(qpow(k, n))] + [G(0)] * (n - 1) + [G(1)]
    assert not zeros_outside_closed_disc(p, k)
    assert zeros_outside_closed_disc(p, k * Q(999, 1000))


@pytest.mark.parametrize("n", [2, 4])
def test_govil_sup_is_sharp(n):
    k = Q(1, 2)
    p = [G(qpow(k, n))] + [G(0)] * (n - 1) + [G(1)]
    M2 = (1 + qpow(k, n)) * (1 + qpow(k, n))
    assert certify_sup_sq_upper(p, M2 * Q(10**12 + 1, 10**12))
    assert not certify_sup_sq_upper(p, M2 * Q(10**12 - 1, 10**12))


def test_sturm_counts():
    # (s-1)(s+2)(s^2+1) has 2 real roots; s^2+1 has none
    poly = [Q(-2), Q(1), Q(-1), Q(1), Q(1)]  # (s^2 + s - 2)(s^2 + 1) = s^4 + s^3 - s^2 + s - 2
    assert sturm_real_root_count(poly) == 2
    assert sturm_real_root_count([Q(1), Q(0), Q(1)]) == 0


def test_circle_points_on_circle():
    for s in (Q(0), Q(1, 3), Q(-7, 2), Q(123, 457)):
        assert circle_point(s).abs2() == 1


def _replay(c):
    import verify_zero_float as vzf  # noqa: F401  (module runs its checks on import)
    return vzf.replay(c, "test")


@pytest.fixture(scope="module")
def vzf_module():
    import importlib
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod = importlib.import_module("verify_zero_float")
    assert "ALL_PASS" in buf.getvalue()
    return mod


def test_all_certificates_replay(vzf_module):
    for name in ("theoremA_witnesses.json", "witnesses.json"):
        for c in load(name)["certs"]:
            ok, why = vzf_module.replay(c, "t")
            assert ok, (name, c["n"], c["k"], why)


def test_tampered_U_is_rejected(vzf_module):
    c = copy.deepcopy(load("witnesses.json")["certs"][0])
    U = Q(c["U"]) * Q(99, 100)
    c["U"] = "%d/%d" % (U.numerator, U.denominator)
    ok, why = vzf_module.replay(c, "t")
    assert not ok and why == "sup"


def test_tampered_zero_inside_is_rejected(vzf_module):
    c = copy.deepcopy(load("witnesses.json")["certs"][0])
    k = Q(c["k"])
    # replace the constant term so that P(0) is tiny: then some zero has |z| < k
    c["coeffs"][0] = ["1/1000000000", "0"]
    ok, why = vzf_module.replay(c, "t")
    assert not ok and why == "zeros"
    assert k > 0


def test_inflated_claim_is_rejected(vzf_module):
    c = copy.deepcopy(load("theoremA_witnesses.json")["certs"][3])
    L2 = Q(c["L2"]) * Q(101, 100)
    c["L2"] = "%d/%d" % (L2.numerator, L2.denominator)
    ok, why = vzf_module.replay(c, "t")
    assert not ok and why == "claimed L2"


def test_degree_one_has_no_gap():
    # n = 1: P = z - zeta, |zeta| >= k: max|P'|/max|P| = 1/(1+|zeta|) <= 1/(1+k) = n/(1+k^n)
    k = Q(1, 3)
    for zeta in (G(Q(1, 3)), G(0, Q(-1, 2)), G(Q(3, 5), Q(4, 5)), G(-2)):
        assert zeta.abs2() >= k * k
        p = [-zeta, G(1)]
        # sup |P|^2 = (1+|zeta|)^2 ; check sup|P|^2 >= (1+k)^2 via the point z = -zeta/|zeta| direction:
        assert not certify_sup_sq_upper(p, (1 + k) * (1 + k) * Q(999, 1000))


def test_theorem_b_constant_small_n(vzf_module):
    for n in range(2, 12):
        assert vzf_module.theorem_b_algebra(n)


def test_theorem_b_wrong_alpha_fails():
    # with alpha = 1/2 instead of n/(n+2) the value n t - G exceeds 2n/(n+2) for n >= 3
    from exactlib import qdiv
    for n in range(3, 10):
        al = Q(1, 2)
        t = 1 + al * al
        Gv = 2 * al * (n - 1) + 2 * al - 2 * al * al
        assert n * t - Gv > qdiv(2 * n, n + 2)


def test_monotone_certificate_tamper(vzf_module):
    m = load("monotone.json")
    p = [G(Q(a), Q(b)) for a, b in m["coeffs"]]
    assert certify_sup_sq_upper(p, Q(m["U1"]))
    assert not certify_sup_sq_upper(p, Q(m["U1"]) * Q(9, 10))
    z = circle_point(Q(m["s1"]))
    assert peval(p, z).abs2() > 0
