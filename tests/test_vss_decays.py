"""``VSS`` decays end to end: Lagrangian → extracted vertex → width.

``test_pheno.py`` pins ``vss_squared`` on hand-written couplings.  Here the
couplings come out of a CP-conserving 2HDM through
``DecayCalculator.from_model``, so the momentum tags, the rotations and the
leg bookkeeping are the real ones.  With ``|g_{AhZ}| = g_Z cos(β−α)/2``
(``g_Z² = g² + g'²``) and ``|g_{H⁺hW}| = g cos(β−α)/2``,

    Γ(A→Zh)   = g_Z² cos²(β−α) λ^{3/2}(m_A², m_h², m_Z²) / (64π m_A³ m_Z²)
    Γ(H⁺→W⁺h) = g²  cos²(β−α) λ^{3/2}(m_H±², m_h², m_W²) / (64π m_H±³ m_W²)

The masses and the angle are recomputed from the parameters with the textbook
2HDM mass matrices, not read back from the model.
"""

import math

import numpy as np
import pytest

from feynlag import (
    Lagrangian, Model, ParameterSet, Scalar, SU2, U1, hc, inner,
)
from feynlag.pheno import DecayCalculator
import sympy as sp

G, GP, V1, V2, M12SQ = 0.65, 0.35, 110.0, 220.0, 60000.0
LAM = (2.5, 0.3, 3.0, -2.4, -0.5)


@pytest.fixture(scope="module")
def calc():
    P = ParameterSet()
    gw, g1 = P.external("gw", G, positive=True), P.external("g1", GP, positive=True)
    su2, u1 = SU2("SU2L", coupling=gw), U1("U1Y", coupling=g1)
    v1 = P.external("v1", V1, positive=True, unit_dim=1)
    v2 = P.external("v2", V2, positive=True, unit_dim=1)
    m12sq = P.external("m12sq", M12SQ, unit_dim=2)
    l1, l2, l3, l4, l5 = (P.external(f"lam{i}", x)
                          for i, x in enumerate(LAM, 1))
    m11sq, m22sq = P.internal("m11sq", unit_dim=2), P.internal("m22sq", unit_dim=2)
    H1, H2 = (Scalar(f"H{k}", reps={su2: 2, u1: sp.Rational(1, 2)},
                     component_names=[f"H{k}p", f"H{k}0"]) for k in (1, 2))
    H1.expand_vev({H1.H10: v1})
    H2.expand_vev({H2.H20: v2})
    W, B = su2.bosons("W"), u1.bosons("B")

    a, b, x = inner(H1, H1), inner(H2, H2), inner(H1, H2)
    pot = (m11sq * a + m22sq * b - m12sq * (x + hc(x))
           + l1 / 2 * a**2 + l2 / 2 * b**2 + l3 * a * b + l4 * x * hc(x)
           + l5 / 2 * (x**2 + hc(x)**2))
    L = Lagrangian().add(-pot, sector="potential")
    L.add_kinetic(H1, H2)
    model = Model("THDM_vss", gauge_groups=[su2, u1], fields=[H1, H2, W, B],
                  parameters=P, lagrangian=L)
    model.solve_tadpoles([m11sq, m22sq])
    even, odd, charged, wpm, neutral = model.mass_blocks()
    model.diagonalize(even, names=["HH", "h"], angle="alpha",
                      values=P.numeric())
    model.diagonalize(odd, names=["G0", "A0"], angle="beta")
    model.diagonalize(charged, names=["Gp", "Hp"], conjugate_names=["Gm", "Hm"])
    model.diagonalize(wpm, names=["Wp"], conjugate_names=["Wm"])
    model.diagonalize(neutral, names=["Z", "A"], angle="thW")
    # the heavy CP-even state is left out: not needed, and extraction is slow
    keep = [f for f in model.physical.unitary_bosons if str(f) != "HH"]
    return DecayCalculator.from_model(model, boson_fields=keep)


@pytest.fixture(scope="module")
def truth():
    """Masses and cos²(β−α) from the textbook 2HDM formulae."""
    l1, l2, l3, l4, l5 = LAM
    vsq, tb, l345 = V1**2 + V2**2, V2 / V1, l3 + l4 + l5
    off = -M12SQ + l345 * V1 * V2
    even = np.array([[M12SQ * tb + l1 * V1**2, off],
                     [off, M12SQ / tb + l2 * V2**2]])
    msq, vec = np.linalg.eigh(even)
    mAsq = M12SQ * vsq / (V1 * V2) - l5 * vsq
    out = dict(
        h=msq[0], A0=mAsq, Hp=mAsq + vsq * (l5 - l4) / 2,
        W=G**2 * vsq / 4, Z=(G**2 + GP**2) * vsq / 4,
        # h·(v1, v2)/v = sin(β−α)
        cos2=1 - (vec[:, 0] @ np.array([V1, V2]))**2 / vsq)
    assert msq[0] > 0 and out["cos2"] > 1e-4      # physical and not aligned
    return out


def _width(gsq, cos2, Msq, msq, mVsq):
    lam = (Msq - msq - mVsq)**2 - 4 * msq * mVsq
    return gsq * cos2 * lam**1.5 / (64 * math.pi * Msq**1.5 * mVsq)


def _by_name(widths):
    return {frozenset(map(str, k)): w for k, w in widths.items()}


def test_a_to_z_h(calc, truth):
    got = _by_name(calc.numeric_partial_widths("A0"))[frozenset(("Z", "h"))]
    want = _width(G**2 + GP**2, truth["cos2"], truth["A0"], truth["h"], truth["Z"])
    assert want > 0
    assert got == pytest.approx(want, rel=1e-9)


def test_charged_higgs_to_w_h_and_no_photon_mode(calc, truth):
    widths = _by_name(calc.numeric_partial_widths("Hp"))
    w_h = next(w for k, w in widths.items()
               if "h" in k and k & {"Wp", "Wm"})
    want = _width(G**2, truth["cos2"], truth["Hp"], truth["h"], truth["W"])
    assert w_h == pytest.approx(want, rel=1e-9)
    # H⁺ → H⁺γ is extracted, but sits exactly at threshold: no phase space
    # (it used to round to −6e-8 GeV)
    assert any({"A", "Hp", "Hm"} == set(map(str, v.particles))
               for v in calc.vertices())
    assert not any("A" in k for k in widths)
