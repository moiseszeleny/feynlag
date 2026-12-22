"""The vacuum with scalars that have no registered VEV, and VEVs registered
after the model was first used.

SM + a Z2-odd real singlet S that does not get a VEV:

    V = -mu2 H†H + lam (H†H)² + muS2/2 S² + lamS/4 S⁴ + lamHS/2 H†H S²

- tadpole: mu2 = lam v², with no S left in it, whether or not S has an
  explicit zero VEV registered (it used to keep lamHS S²/2);
- m_h² = 2 lam v², m_S² = muS2 + lamHS v²/2, no h–S mixing;
- a VEV registered after a first ``tadpoles()`` call is taken into account
  (the cached vacuum used to be reused).
"""

import sympy as sp
import pytest

from feynlag import (
    ExternalParameter, Lagrangian, Model, SU2, Scalar, U1, ZN, dag,
)


def _singlet_model(register_s_vev):
    gw = ExternalParameter("gw", 0.65, positive=True)
    g1 = ExternalParameter("g1", 0.36, positive=True)
    SU2L, U1Y = SU2("SU2L", coupling=gw), U1("U1Y", coupling=g1)
    Z2 = ZN("Z2", 2)

    v = ExternalParameter("v", 246.0, positive=True, unit_dim=1)
    lam = ExternalParameter("lam", 0.129)
    lamS = ExternalParameter("lamS", 0.1)
    lamHS = ExternalParameter("lamHS", 0.3)
    mu2 = ExternalParameter("mu2", unit_dim=2)
    muS2 = ExternalParameter("muS2", unit_dim=2)

    H = Scalar("H", reps={SU2L: 2, U1Y: sp.Rational(1, 2)},
               component_names=["Gp", "H0"])
    S = Scalar("S", reps={}, component_names=["S"], real=True)
    Z2.assign(1, S)
    s0 = S.components[0]
    H.expand_vev({H.components[1]: v})
    if register_s_vev:
        S.expand_vev({s0: 0})

    HdH = (dag(H) * H.mat)[0]
    V = (-mu2.s * HdH + lam.s * HdH**2 + muS2.s / 2 * s0**2
         + lamS.s / 4 * s0**4 + lamHS.s / 2 * HdH * s0**2)
    L = Lagrangian().add(-V, sector="potential")
    model = Model("SM+S", gauge_groups=[SU2L, U1Y], discrete_groups=[Z2],
                  fields=[H, S],
                  parameters=[gw, g1, v, lam, lamS, lamHS, mu2, muS2],
                  lagrangian=L)
    syms = dict(v=v.s, lam=lam.s, lamHS=lamHS.s, mu2=mu2, muS2=muS2.s)
    return model, H, S, syms


@pytest.mark.parametrize("register_s_vev", [False, True])
def test_tadpole_has_no_unregistered_field(register_s_vev):
    model, H, S, p = _singlet_model(register_s_vev)
    tad = model.tadpoles()
    assert list(tad) == [p["v"]]
    assert sp.expand(tad[p["v"]] - p["v"] * (p["lam"] * p["v"]**2
                                             - p["mu2"].s)) == 0
    sol = model.solve_tadpoles([p["mu2"]])
    assert sp.expand(sol[p["mu2"].s] - p["lam"] * p["v"]**2) == 0


@pytest.mark.parametrize("register_s_vev", [False, True])
def test_masses_with_unregistered_singlet(register_s_vev):
    model, H, S, p = _singlet_model(register_s_vev)
    model.solve_tadpoles([p["mu2"]])
    f = {str(x): x for x in model.vacuum.fluctuations}
    h = f["H0_r"]
    s = S.components[0]
    M = model.mass_matrix([h, s]).applyfunc(sp.expand)
    assert sp.expand(M[0, 0] - 2 * p["lam"] * p["v"]**2) == 0
    assert M[0, 1] == 0 and M[1, 0] == 0
    assert sp.expand(M[1, 1] - (p["muS2"] + p["lamHS"] * p["v"]**2 / 2)) == 0


def test_vev_registered_after_first_use_is_seen():
    model, H, S, p = _singlet_model(register_s_vev=False)
    model.tadpoles()                       # caches the vacuum
    vS = ExternalParameter("vS", 50.0, positive=True, unit_dim=1)
    S.expand_vev({S.components[0]: vS})    # mutates the field only
    tad = model.tadpoles()
    assert set(tad) == {p["v"], vS.s}
    assert vS.s in model.vacuum.vevs
    # dV/dvS at the vacuum: vS (muS2 + lamS vS² + lamHS v²/2)
    assert tad[vS.s] != 0
    assert sp.expand(tad[vS.s].subs(vS.s, 0)) == 0
