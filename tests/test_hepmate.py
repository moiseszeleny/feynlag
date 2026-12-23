"""HEPmate YAML converter (issue #66): pins three results of arXiv:2612.31523."""
import pathlib
import unicodedata

import pytest
import sympy as sp

pytest.importorskip("yaml")

from feynlag.io.hepmate import convert, break_symmetry  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "hepmate"


def test_singlet_dm_checks_and_mass():
    c = convert(EX / "singlet_dm.yaml")
    report = c.model.validate()
    assert report.ok if hasattr(report, "ok") else "PASS" in report.summary()
    assert c.model.term_coverage().missing == []
    sol = break_symmetry(c, {"H": {"H0": "v"}}, tadpole_params=["mu_H2"])
    m = c.model
    f = {str(s): s for s in m.vacuum.fluctuations}
    M2 = m.mass_matrix([f["H0_r"], f["S"]]).subs(sol)
    mS2 = sp.simplify(M2[1, 1])
    syms = {str(s): s for s in mS2.free_symbols}
    assert sp.simplify(
        mS2 - (syms["mu_S2"] + syms["lambda_HS"] * syms["v"] ** 2 / 2)) == 0
    assert M2[0, 1] == 0


def test_vll_flags_missing_electron_mixing_term():
    c = convert(EX / "vll_singlet.yaml")
    nfd = lambda x: unicodedata.normalize("NFD", x)  # noqa: E731
    missing = [nfd(t.label) for t in c.model.term_coverage().missing]
    assert missing == [nfd("Ē·eR")]


def test_fourth_generation_anomalies():
    c = convert(EX / "fourth_gen_leptons.yaml")
    anom = c.model.validate().checks["anomalies"]
    nz = {k: str(v) for k, v in anom.nonzero.items()}
    assert nz["[U1Y][U1Y][U1Y]"] == "3/4"
    assert nz["[SU2L]^2-U1Y"] == "-1/4"
    assert "odd" in nz["Witten-SU2L"]


# --- convention pins (issue #66): SARAH references, see hepmate.py ---------

import warnings  # noqa: E402

import feynlag as fl  # noqa: E402
from feynlag import diracC, diracPL, diracPR  # noqa: E402
from feynlag.io import hepmate  # noqa: E402


def test_feynlag_yukawa_sign_matches_sarah():
    """SARAH: L = -Yu u.q.H + h.c. gives m_u = +v Yu/sqrt2 and an h ubar u
    coupling -Yu/sqrt2 in both chiralities. feynlag: L = -y Qbar Htilde uR."""
    ew = fl.electroweak_scaffold(lam=0.129)
    SU2L, U1Y, H, v = ew.SU2L, ew.U1Y, ew.H, ew.v
    P = fl.ParameterSet(*ew.parameters)
    y = P.external("y", 0.5, positive=True)
    Q = fl.WeylFermion("Q", reps={SU2L: 2, U1Y: sp.Rational(1, 6)},
                       chirality="L", nflavors=1, component_names=["uL", "dL"])
    uR = fl.WeylFermion("uR", reps={U1Y: sp.Rational(2, 3)}, chirality="R",
                        nflavors=1, component_names=["uR"])
    Ly = fl.yukawa(y, Q, fl.tilde(H), uR)
    L = fl.Lagrangian()
    ew.add_higgs(L)
    L.add(Ly, sector="yukawa")
    L.add_kinetic(Q, uR)
    m = fl.Model("up", gauge_groups=ew.gauge_groups,
                 fields=ew.fields + [Q, uR], parameters=P, lagrangian=L)
    M = fl.fermion_mass_matrix(Ly, Q.uLbar, uR.uR, m.vacuum, 1,
                               (fl.FL_I, fl.FL_J), gamma=diracPR)
    assert sp.simplify(M[0, 0] - y.s * v.s / sp.sqrt(2)) == 0
    h = next(f for f in m.vacuum.fluctuations if str(f) == "H0_r")
    tab = fl.extract_fermion_vertices(m.physical_lagrangian(sector="yukawa"), [h])
    for key in tab:
        if str(key[0]) in ("uLbar[fl_i]", "uRbar[fl_i]") and str(key[2]) in (
                "uR[fl_i]", "uL[fl_i]") and key[1] in (diracPR, diracPL):
            c = tab[key][1][(h,)]
            assert sp.simplify(sp.I * c + sp.I * y.s / sp.sqrt(2)) == 0  # -i y/sqrt2


def test_hepmate_su2_sign_constant_defaults_to_sarah():
    assert hepmate.HEPMATE_SU2_PRODUCT_SIGN == 1


_MAJORANA = {
    "name": "majorana",
    "gauge": [{"name": "SU2L", "type": "SU", "N": 2},
              {"name": "U1Y", "type": "U1"}],
    "fields": [
        {"name": "H", "spin": 0, "rep": {"SU2L": "2"}, "charge": {"U1Y": "1/2"}},
        {"name": "N", "spin": "1/2", "charge": {"U1Y": 0}, "sarah": "N"},
    ],
    "lagrangian": [{"coupling": "M_N", "fields": ["N", "N"], "factor": "1/2"}],
}


def test_majorana_half_gives_mass_M_N():
    """HEPmate -L = 1/2 M_N N N (SARAH: mass matrix of L = -1/2 psi^T M psi)
    is mass M_N, i.e. feynlag's -1/2 M N^T C P_L N."""
    c = convert(_MAJORANA)
    break_symmetry(c, {"H": {"H0": "v"}})
    nR = c.fields["N"]
    Lm = c.model.lagrangian.total
    M = fl.majorana_mass_matrix(Lm, nR.components[0], c.model.vacuum, 1,
                                (fl.FL_I, fl.FL_J), gamma=diracC * diracPL)
    assert sp.simplify(M[0, 0] - c.params["M_N"].s) == 0


def test_conj_sarah_name_flips_without_warning():
    spec = dict(_MAJORANA, name="conj")
    spec["fields"] = [
        {"name": "ec", "spin": "1/2", "charge": {"U1Y": 1}, "sarah": "conj[eR]"},
    ]
    spec["lagrangian"] = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = convert(spec)
    assert c.fields["ec"].name == "eR" and "ec" in c.flipped
    assert c.fields["ec"].chirality == "R"


def test_name_heuristic_is_a_warning_fallback_and_flip_overrides():
    spec = {"name": "w", "gauge": [{"name": "U1Y", "type": "U1"}],
            "fields": [{"name": "ec", "spin": "1/2", "charge": {"U1Y": 1}}],
            "lagrangian": []}
    with pytest.warns(UserWarning, match="SARAH name"):
        assert "ec" in convert(spec).flipped
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "ec" not in convert(spec, flip=lambda f, g: False).flipped
