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
