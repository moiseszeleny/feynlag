"""Read a HEPmate model YAML and build a feynlag Model.

Draft for issue #66, not for merging yet: see the open items there. Scope: the symmetric (unbroken) phase. It declares groups,
fields, parameters and the Lagrangian, then lets feynlag run its checks
(invariance, hermiticity, anomalies, term coverage). Symmetry breaking,
diagonalization and Feynman rules are left to the usual feynlag calls,
because the HEPmate symmetry-breaking block is not in the paper.

Convention mapping (HEPmate paper, sec. 2.2 and fig. 2):
  * HEPmate: L = -(sum of coupling * factor * operator).
  * feynlag term_coverage: V = sum c O (potential), L = -sum c O (Yukawa).
    So the coefficient of each feynlag invariant is coupling * factor in both
    sectors, PROVIDED the two codes normalise the operator the same way.
  * HEPmate writes all fermions as left-handed Weyl spinors. feynlag's Dirac
    language wants chiral fields, so a left-handed conjugate field (uc, dc, ec,
    Ec, ...) is turned into a right-handed field with conjugate charges
    (uc ~ (3bar, 1, -2/3)  ->  uR ~ (3, 1, +2/3)). Which fields to flip is
    decided by `flip` (default: SU(2)-singlet fermions whose name ends in
    "c" or "c" plus digits, as in uc, ec, Ec, ec4; pass your own rule
    otherwise).
    Left-handed singlets that are not flipped (e.g. a Majorana N) stay Weyl.

Each YAML term is matched to the feynlag invariant with the same field
content (up to overall hermitian conjugation). When several independent
contractions share that content, the converter stops and lists them,
rather than picking one.
"""
from __future__ import annotations

import re
import sys
import warnings
from collections import Counter
from dataclasses import dataclass, field

import sympy as sp
import yaml
import feynlag as fl

# --------------------------------------------------------------------------
# conventions

# Relative sign of HEPmate's SU(2) product (Q.H) against SARAH's q.H, applied
# to every Yukawa coefficient. SARAH 4.15 SM.m has
#   LagHC = -(Yd conj[H].d.q + Ye conj[H].e.l + Yu u.q.H), AddHC -> True,
# which gives m_u = +v Yu/sqrt2 and an h-ubar-u coupling -Yu/sqrt2. HEPmate's
# fig. 2 writes L = -(Y_u * uc Q H * (-1)) but the paper does not define its
# SU(2) product, so "same as SARAH" (+1) is an assumption.
# TODO: confirm against the LagHC line of the SARAH model that `hepmate`
# generates for Example 1, or against HEPmate's docs/model-format.md.
HEPMATE_SU2_PRODUCT_SIGN = 1

# Keys under which a field may carry its SARAH name (`conj[uR]`). The paper
# does not name the key; take the real one from HEPmate's docs/model-format.md.
SARAH_NAME_KEYS = ("sarah", "sarah_name")

_CONJ_NAME = re.compile(r"^\s*conj\[\s*(\w+)\s*\]\s*$")


def _sarah_name(f_spec):
    for k in SARAH_NAME_KEYS:
        if k in f_spec:
            return str(f_spec[k])
    return None


# --------------------------------------------------------------------------
# helpers


def _num(x) -> sp.Expr:
    """'1/2', 0.5, -1 -> exact SymPy number where possible."""
    if isinstance(x, str):
        return sp.Rational(x) if re.fullmatch(r"[-+]?\d+(/\d+)?", x.strip()) \
            else sp.sympify(x)
    if isinstance(x, float):
        return sp.nsimplify(x, rational=False)
    return sp.Integer(x)


_CONJ_SU3 = {"3": "3bar", "3bar": "3", "1": "1", "8": "8"}


@dataclass
class Conversion:
    model: fl.Model
    fields: dict
    groups: dict
    params: dict
    flipped: set
    matched: list = field(default_factory=list)   # (yaml term, feynlag label, coefficient)
    notes: list = field(default_factory=list)


class ConversionError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# groups


def _build_groups(spec):
    gauge, discrete = {}, {}
    for g in spec.get("gauge", []):
        name, kind = g["name"], g["type"].upper()
        coup = fl.ExternalParameter(f"g_{name}", positive=True)
        if kind == "U1":
            gauge[name] = fl.U1(name, coupling=coup)
        elif kind == "SU" and int(g["N"]) == 2:
            gauge[name] = fl.SU2(name, coupling=coup)
        elif kind == "SU" and int(g["N"]) == 3:
            gauge[name] = fl.SU3(name, coupling=coup)
        elif kind == "SU":
            gauge[name] = fl.SUN(int(g["N"]), name, coupling=coup)
        else:
            raise ConversionError(f"gauge group type {g['type']!r} not handled")
    for g in spec.get("global", []):
        if g.get("kind", "").upper() == "Z":
            discrete[g["name"]] = fl.ZN(g["name"], int(g["n"]))
        else:
            # Continuous global U(1)s: feynlag has GlobalU1, but its per-flavour
            # charge API is not mapped yet.
            raise ConversionError(f"global symmetry {g!r}: only Z_n mapped so far")
    return gauge, discrete


# --------------------------------------------------------------------------
# fields


def _is_doublet(f_spec, gauge):
    return any(str(f_spec.get("rep", {}).get(n, "1")) != "1"
               for n, G in gauge.items() if isinstance(G, fl.SU2))


def _default_flip(f_spec, gauge):
    return (f_spec["spin"] in (0.5, "1/2") and not _is_doublet(f_spec, gauge)
            and re.search(r"c\d*$", f_spec["name"]) is not None)


def _reps(f_spec, gauge, conjugate=False):
    reps = {}
    for gname, G in gauge.items():
        if isinstance(G, fl.U1):
            q = _num(f_spec.get("charge", {}).get(gname, 0))
            reps[G] = -q if conjugate else q
        else:
            r = str(f_spec.get("rep", {}).get(gname, "1"))
            if conjugate:
                if isinstance(G, fl.SU3) and r in _CONJ_SU3:
                    r = _CONJ_SU3[r]
                elif r not in ("1",) and not (isinstance(G, fl.SU2)):
                    raise ConversionError(
                        f"{f_spec['name']}: conjugate of rep {r} of {gname} not mapped")
            if r == "3bar":
                raise ConversionError(
                    f"{f_spec['name']}: an unflipped 3bar is not mapped yet "
                    f"(feynlag SU3 legacy labels are 1, 3, 8)")
            reps[G] = int(r)
    return reps


def _rename_flipped(name):
    new = re.sub(r"c(\d*)$", r"R\1", name)
    return new if new != name else name + "R"


def _flip_decision(f_spec, gauge, flip):
    """(flip?, name of the right-handed field if known).

    Order: explicit `flip=` override; the SARAH name (`conj[X]` -> flip, field
    X); the `...c` name rule, as a fallback that warns."""
    sarah = _sarah_name(f_spec)
    m = _CONJ_NAME.match(sarah) if sarah else None
    if flip is not None:
        return bool(flip(f_spec, gauge)), (m.group(1) if m else None)
    if m:
        return True, m.group(1)
    if sarah is not None:
        return False, None
    if _default_flip(f_spec, gauge):
        warnings.warn(
            f"{f_spec['name']}: no SARAH name; flipping to a right-handed field "
            f"because the name ends in 'c'. Give the field its SARAH name "
            f"(e.g. conj[...]) or pass flip=.", stacklevel=3)
        return True, None
    return False, None


def _build_fields(spec, gauge, discrete, flip):
    out, flipped = {}, set()
    for f_spec in spec["fields"]:
        name, spin = f_spec["name"], f_spec["spin"]
        gens = int(f_spec.get("generations", 1))   # key name is a guess
        if spin == 0:
            dim2 = _is_doublet(f_spec, gauge)
            comps = f_spec.get("components") or (
                [f"{name}p", f"{name}0"] if dim2 else [name])
            fld = fl.Scalar(name, reps=_reps(f_spec, gauge),
                            real=bool(f_spec.get("real", False)),
                            component_names=comps)
        elif spin in (0.5, "1/2"):
            do_flip, rname = _flip_decision(f_spec, gauge, flip)
            if do_flip:
                fld = fl.Fermion(rname or _rename_flipped(name),
                                 reps=_reps(f_spec, gauge, conjugate=True),
                                 chirality="R", nflavors=gens)
                flipped.add(name)
            else:
                fld = fl.Fermion(name, reps=_reps(f_spec, gauge),
                                 chirality="L", nflavors=gens)
        else:
            raise ConversionError(f"{name}: spin {spin} not handled")
        for zname, k in (f_spec.get("global") or {}).items():
            discrete[zname].assign(int(k) % discrete[zname].N
                                   if hasattr(discrete[zname], "N") else int(k), fld)
        out[name] = fld
    return out, flipped


# --------------------------------------------------------------------------
# term matching


def _content_of_invariant(expr, comp2field):
    """Field content of one feynlag invariant: Counter of (field, conj)."""
    first = sp.expand(expr)
    first = first.args[0] if isinstance(first, sp.Add) else first
    c = Counter()
    for fac, power in (a.as_base_exp() for a in sp.Mul.make_args(first)):
        if fac.is_number:
            continue
        if fac.func.__name__ in ("Bilinear", "MajoranaBilinear"):
            for arg, conj in ((fac.args[0], True), (fac.args[-1], False)):
                base = str(arg.base) if hasattr(arg, "base") else str(arg)
                barred = base.endswith("bar")
                base = base[:-3] if barred else base
                c[(comp2field[base], barred)] += 1
        elif isinstance(fac, sp.conjugate):
            c[(comp2field[str(fac.args[0])], True)] += int(power)
        elif isinstance(fac, sp.Symbol):
            c[(comp2field[str(fac)], False)] += int(power)
    # a real scalar is its own conjugate
    return c


def _content_of_yaml(term, fields, flipped):
    c = Counter()
    for tok in term["fields"]:
        conj = tok.endswith("*")
        name = tok.rstrip("*")
        fld = fields[name]
        if name in flipped:            # LH conjugate field -> barred RH field
            c[(fld.name, not conj)] += 1
        else:
            c[(fld.name, conj)] += 1
    return c


def _real_fold(c, real_names):
    out = Counter()
    for (n, conj), k in c.items():
        out[(n, False if n in real_names else conj)] += k
    return out


def _conj(c):
    return Counter({(n, not conj): k for (n, conj), k in c.items()})


def _same(a, b, fermion_names):
    """Equal up to hermitian conjugation; for terms with fermions, compare
    with the fermion bar flags only (bilinear + h.c. fixes them)."""
    return a == b or a == _conj(b)


def _bosons(g):
    b = g.bosons()
    return list(b) if isinstance(b, (list, tuple)) else [b]


# --------------------------------------------------------------------------
# main entry


def convert(path_or_dict, flip=None, name=None) -> Conversion:
    spec = path_or_dict if isinstance(path_or_dict, dict) else \
        yaml.safe_load(open(path_or_dict))
    gauge, discrete = _build_groups(spec)
    fields, flipped = _build_fields(spec, gauge, discrete, flip)

    values = spec.get("parameters", {}) or {}
    params = {}

    def P(cname):
        if cname not in params:
            v = values.get(cname)
            params[cname] = fl.ExternalParameter(
                cname, None if v is None else float(v))
        return params[cname]

    scalars = [f for f in fields.values() if isinstance(f, fl.Scalar)]
    fermions = [f for f in fields.values() if not isinstance(f, fl.Scalar)]
    G, D = list(gauge.values()), list(discrete.values())
    basis = list(fl.suggest_potential(scalars, G, D))
    if fermions:
        basis += list(fl.suggest_yukawa(fermions, scalars, G, D))

    comp2field = {}
    for f in fields.values():
        for comp in f.components:
            base = str(comp.base) if hasattr(comp, "base") else str(comp)
            comp2field[base] = f.name
        comp2field[f.name] = f.name
    real_names = {f.name for f in scalars if f.real}

    keyed = [(_real_fold(_content_of_invariant(t.expr, comp2field), real_names), t)
             for t in basis]

    lag = fl.Lagrangian()
    lag.add_kinetic(*scalars)
    conv = Conversion(None, fields, gauge, params, flipped)
    for term in spec.get("lagrangian", []):
        want = _real_fold(_content_of_yaml(term, fields, flipped), real_names)
        hits = [t for k, t in keyed if _same(k, want, None)]
        if not hits:
            raise ConversionError(
                f"no feynlag invariant with the field content of {term} "
                f"(the term may not be invariant: run the checks)")
        if len(hits) > 1:
            raise ConversionError(
                f"{term['fields']} has {len(hits)} independent contractions in "
                f"feynlag: {[h.label for h in hits]}. Say which one.")
        t = hits[0]
        coeff = P(term["coupling"]) * _num(term.get("factor", 1))
        if "Majorana" in t.label:
            # feynlag's Majorana invariant is 1/2 N^T C N + h.c.; HEPmate's
            # operator is the bare Weyl product N N.  Remove feynlag's 1/2.
            # (Normalisation of N N vs N^T C P_L N: TO VERIFY.)
            coeff = 2 * coeff
        if t.sector == "yukawa":
            coeff = HEPMATE_SU2_PRODUCT_SIGN * coeff
        # potential: V = sum c O and L = -V ; Yukawa: L = -sum c O.  Same sign.
        lag.add(-coeff * t.expr, sector=t.sector, name=term["coupling"])
        conv.matched.append((term["fields"], t.label, coeff))

    conv.model = fl.Model(name or spec.get("name", "hepmate_model"),
                          gauge_groups=G, discrete_groups=D,
                          fields=list(fields.values())
                          + [b for g in G for b in _bosons(g)],
                          parameters=list(params.values()) or None,
                          lagrangian=lag)
    return conv


if __name__ == "__main__":
    c = convert(sys.argv[1])
    for f_, lab, co in c.matched:
        print(f"{' '.join(f_):22s} -> {lab:28s} coeff = {co}")
    print(c.model.validate().summary())


def break_symmetry(conv: Conversion, vevs: dict, tadpole_params=()):
    """Register VEVs and set every other scalar component's VEV to zero.

    vevs: {"H": {"H0": "v"}} -> component H0 of field H gets VEV v.
    feynlag 0.5.2 kept a scalar with no registered VEV inside the tadpole
    equations, so this gives every other component an explicit 0. Once
    PR #67 (#64, #65) is merged the zeros are no longer needed.
    """
    out = {}
    for fname, fld in conv.fields.items():
        if not isinstance(fld, fl.Scalar):
            continue
        given = vevs.get(fname, {})
        vmap = {}
        for comp in fld.components:
            val = given.get(str(comp), 0)
            if isinstance(val, str):
                if val not in conv.params:
                    conv.params[val] = fl.ExternalParameter(
                        val, positive=True, unit_dim=1)
                val = conv.params[val]
            vmap[comp] = val
        fld.expand_vev(vmap)
        out[fname] = vmap
    sol = conv.model.solve_tadpoles([conv.params[p] for p in tadpole_params]) \
        if tadpole_params else None
    return sol
