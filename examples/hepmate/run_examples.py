"""Run three HEPmate paper examples (arXiv:2612.31523) through the draft
converter and print the checks.  Needs PyYAML.

    python examples/hepmate/run_examples.py
"""
import pathlib

import sympy as sp

from feynlag.io.hepmate import convert, break_symmetry

HERE = pathlib.Path(__file__).parent


def show(path):
    c = convert(path)
    print(f"\n=== {c.model.name}  ({path})")
    for fields, label, coeff in c.matched:
        print(f"  {' '.join(fields):20s} -> {label:26s} coeff = {coeff}")
    print(" ", c.model.validate().summary().replace("\n", "\n  "))
    anom = c.model.validate().checks["anomalies"]
    if anom.nonzero:
        print("  nonzero anomalies:", anom.nonzero)
    print("  allowed but missing:", [t.label for t in c.model.term_coverage().missing])
    return c


if __name__ == "__main__":
    c = show(HERE / "singlet_dm.yaml")
    show(HERE / "vll_singlet.yaml")
    show(HERE / "fourth_gen_leptons.yaml")

    # End to end on Example 1: EWSB, masses and scalar vertices.
    sol = break_symmetry(c, {"H": {"H0": "v"}}, tadpole_params=["mu_H2"])
    m = c.model
    f = {str(s): s for s in m.vacuum.fluctuations}
    h, S = f["H0_r"], f["S"]
    print("\n=== singlet DM after EWSB")
    print("  tadpole:", sol)
    print("  M^2(h, S):", sp.simplify(m.mass_matrix([h, S]).subs(sol)))
    for k, v in m.feynman_rules([h, S], sector="potential").items():
        print("  ", tuple(map(str, k)), sp.factor(sp.sympify(v).subs(sol)))
