# HEPmate YAML → feynlag (draft, issue #66)

`feynlag.io.hepmate` reads a HEPmate model YAML (arXiv:2612.31523, sec. 2.2)
and builds a feynlag `Model`. Draft, not for merging yet. Tested against
feynlag 0.5.2.

```bash
pip install pyyaml
python examples/hepmate/run_examples.py
```

```python
from feynlag.io.hepmate import convert, break_symmetry
c = convert("examples/hepmate/singlet_dm.yaml")
c.model.validate()                 # invariance, hermiticity, anomalies
c.model.term_coverage().missing    # allowed but absent operators
break_symmetry(c, {"H": {"H0": "v"}}, tadpole_params=["mu_H2"])
```

## Mapping

| HEPmate YAML | feynlag |
|---|---|
| `gauge: {type: SU, N: 2/3}`, `{type: U1}` | `SU2`, `SU3`, `SUN(N)`, `U1`, each with coupling `g_<name>` |
| `global: {kind: Z, n}` | `ZN(name, n)`; field charges with `ZN.assign(k, field)` |
| `spin: 0`, `real: true` | `Scalar(..., real=True)`; doublet components `<name>p`, `<name>0` |
| `spin: 1/2` doublet (Q, L) | `Fermion(chirality="L")` |
| `spin: 1/2` singlet named `…c` or `…c<digits>` (uc, ec, Ec, ec4) | right-handed `Fermion` with conjugate charges: uc (3bar, -2/3) becomes uR (3, +2/3) |
| other `spin: 1/2` singlets (N, E) | left-handed `Fermion` |
| `lagrangian` term: `fields` + `coupling` x `factor` | the feynlag invariant with the same field content (up to h.c.), coefficient = coupling x factor. HEPmate: L = -sum; feynlag: V = sum c O, L_Y = -sum c O. Same sign. |
| `parameters` | `ExternalParameter` with that value; couplings with no value get none |

Each YAML term is matched against `suggest_potential` / `suggest_yukawa`.
If several independent contractions share the field content, the converter
stops and lists them rather than choosing one.

## What the three paper examples give

| Example | HEPmate (paper) | feynlag through the converter |
|---|---|---|
| 1, scalar singlet DM | checks pass | pass; nothing missing; m_S^2 = mu_S2 + lambda_HS v^2/2, as in eq. (1) |
| 2, vector-like lepton | flags the ec-E mass term as missing | pass; missing: `Ē·eR`, the same term |
| 4, fourth-generation leptons | SU(2)^2 U(1) = -1/4, U(1)^3 = 3/4, Witten odd | identical values; Witten count 5 with one SM generation (13 in the paper, with three) |

## Open items, in order of risk

1. **Yukawa sign and contraction convention.** HEPmate writes Weyl
   contractions (uc Q H); feynlag writes Q̄ H̃ uR. The checks don't care, but
   the sign of each Feynman rule relative to SARAH does. Verify against
   HEPmate's own `docs/model-format.md` (in the HEPmate repo, not feynlag)
   or one SARAH vertex.
2. **Majorana normalisation.** feynlag's invariant is ½ NᵀCN + h.c.; the
   converter doubles the coefficient so that HEPmate's "½ M N N" gives mass M.
   Verify N N ↔ NᵀC P_L N.
3. **The flip rule is a naming heuristic.** It needs an explicit list for
   models that don't follow the …c naming (pass your own `flip=` function).
4. **Unknown YAML keys.** The paper shortens the file ("..."); the schema
   is in HEPmate's `docs/model-format.md`, in the HEPmate repo.
   `generations`, `components` and the symmetry-breaking block are guesses;
   VEVs go through `break_symmetry` for now.
5. **Not mapped yet:** continuous global U(1)s (needed for Example 4's
   lepton number), an unflipped 3bar, SU(2)_R doublets flipped to RH (DLRSM).

## Found in feynlag along the way

The two vacuum bugs this exposed are #64 and #65, fixed in PR #67.
`break_symmetry` works around them until that is merged.
