"""Lagrangian assembly and the top-level Model object.

The :class:`Model` is a **lazy pipeline**: nothing is solved or diagonalized
at construction; every stage is a method/cached property invoked on demand
(this fixes the compute-at-import flaw of the DLRSM1 reference model).

Phase 1 provides declaration + invariance checking; the EWSB/tadpole/mass
/vertex stages are added by the vacuum and vertices packages.
"""

from dataclasses import dataclass, field as dc_field

import sympy as sp

from .fields import Scalar
from .groups.base import GaugeGroup
from .groups.discrete import DiscreteSymmetry
from .groups.global_symmetry import GlobalU1
from .invariance import (
    check_discrete_invariance, check_gauge_invariance, check_global_invariance,
    check_hermiticity, check_mass_dimension,
)
from .operators import PartialMu, to_momentum_space
from .parameters import ParameterSet
from .vacuum.ewsb import Vacuum
from .vacuum.masses import (
    charged_mass_matrix, gauge_mass_matrix, scalar_mass_matrix,
)
from .vacuum.tadpoles import extract_tadpoles, solve_tadpoles
from .vertices.extract import extract_interaction_coefficients, feynman_rule
from .vertices.vertex import Vertex

__all__ = ["LagrangianTerm", "Lagrangian", "Model", "InvarianceReport"]

SECTORS = ("kinetic", "gauge", "potential", "yukawa", "other")


@dataclass
class LagrangianTerm:
    """One term of the Lagrangian, tagged with its sector."""

    expr: sp.Expr
    sector: str = "other"
    name: str = ""

    def __post_init__(self):
        if self.sector not in SECTORS:
            raise ValueError(f"sector must be one of {SECTORS}, "
                             f"got {self.sector!r}")
        self.expr = sp.sympify(self.expr)


class Lagrangian:
    """Sector-tagged collection of Lagrangian terms."""

    def __init__(self):
        self.terms = []

    def add(self, expr, sector="other", name=""):
        """Add a term (a SymPy expression in field components)."""
        self.terms.append(LagrangianTerm(expr, sector=sector, name=name))
        return self

    def add_kinetic(self, *fields, index=None):
        """Add the canonical kinetic/gauge terms of ``fields``.

        ``(D_μφ)†(D^μφ)`` per complex scalar, ``½(D_μφ)(D^μφ)`` per real
        one (sector ``kinetic``), and the gauge
        current per charged fermion (sector ``yukawa``), via
        :func:`feynlag.terms.kinetic`.  Gauge bosons need no term here: their
        self-couplings come from the structure constants at extraction time.
        """
        from .terms import kinetic
        for expr, sector in kinetic(*fields, index=index):
            self.add(expr, sector=sector)
        return self

    def sector(self, name):
        """Sum of all terms in one sector."""
        return sp.Add(*[t.expr for t in self.terms if t.sector == name])

    @property
    def total(self):
        return sp.Add(*[t.expr for t in self.terms])

    def _repr_latex_(self):
        return f"$\\displaystyle \\mathcal{{L}} = {sp.latex(self.total)}$"

    def __iter__(self):
        return iter(self.terms)

    def __len__(self):
        return len(self.terms)


@dataclass
class InvarianceReport:
    """Result of :meth:`Model.check_invariance`."""

    #: list of (term, check_name, details)
    failures: list = dc_field(default_factory=list)
    checked: int = 0
    #: one plain-language explanation per failure, in the same order
    hints: list = dc_field(default_factory=list)

    @property
    def ok(self):
        return not self.failures

    def explain(self):
        """What failed and why, one paragraph per failure.

        For a U(1) it lists the monomials that carry a net charge; for a
        non-abelian group it says when the group's gauge bosons are simply
        missing from ``Model(fields=...)``; for hermiticity it names the
        sector that lacks its ``+ h.c.``.
        """
        if self.ok:
            return "all invariance checks passed"
        out = []
        for k, (term, name, _details) in enumerate(self.failures):
            label = term.name or f"<{term.sector} term>"
            hint = self.hints[k] if k < len(self.hints) else ""
            out.append(f"[{name}] {label}: {hint or 'not invariant'}")
        return "\n".join(out)

    def raise_on_failure(self):
        if not self.ok:
            lines = []
            for k, (term, name, details) in enumerate(self.failures):
                hint = self.hints[k] if k < len(self.hints) else ""
                lines.append(f"  [{name}] term {term.name or term.expr}: "
                             f"{hint + ' — ' if hint else ''}{details}")
            raise ValueError("invariance check failed:\n" + "\n".join(lines))
        return self

    def __repr__(self):
        status = "OK" if self.ok else f"{len(self.failures)} FAILURES"
        return f"InvarianceReport({self.checked} checks, {status})"


class ValidationReport:
    """Aggregate result of :meth:`Model.validate`.

    Holds the named sub-reports of every consistency check that ran (each an
    object with an ``.ok`` property and a ``raise_on_failure()`` method); a
    ``None`` entry marks a check that was not applicable and was skipped.
    """

    def __init__(self, checks):
        #: ``{name: sub-report or None}`` in run order
        self.checks = checks

    @property
    def ok(self):
        return all(r.ok for r in self.checks.values() if r is not None)

    def raise_on_failure(self):
        failed = [n for n, r in self.checks.items()
                  if r is not None and not r.ok]
        if failed:
            raise ValueError(
                "model validation failed: " + ", ".join(failed))
        return self

    def summary(self):
        """Multi-line human-readable rundown of every check."""
        lines = [f"ValidationReport [{'PASS' if self.ok else 'FAIL'}]"]
        for name, r in self.checks.items():
            if r is None:
                lines.append(f"  {name}: skipped")
            else:
                mark = "ok" if r.ok else "FAILED"
                lines.append(f"  {name}: {mark} — {r!r}")
        return "\n".join(lines)

    def __repr__(self):
        run = [r for r in self.checks.values() if r is not None]
        n_ok = sum(1 for r in run if r.ok)
        status = "PASS" if self.ok else "FAIL"
        return f"ValidationReport({n_ok}/{len(run)} checks passed, {status})"


class ParameterReport:
    """Result of :meth:`Model.check_parameters`.

    Attributes:
        undeclared: symbols used in the Lagrangian (or as a VEV) that are
            neither a declared parameter nor a field component.  Such a symbol
            silently counts as mass dimension 0 in the power-counting check and
            has no numeric value at export time.
        flavour_matrices: :class:`~sympy.IndexedBase` couplings (``Y[i,j]``).
            :class:`~feynlag.parameters.ParameterSet` is scalar-only, so these
            cannot be declared; they are listed for information and do not
            fail the check.
    """

    def __init__(self, undeclared, flavour_matrices):
        self.undeclared = list(undeclared)
        self.flavour_matrices = list(flavour_matrices)

    @property
    def ok(self):
        return not self.undeclared

    def raise_on_failure(self):
        if not self.ok:
            raise ValueError(
                "undeclared symbols in the Lagrangian: "
                + ", ".join(str(s) for s in self.undeclared)
                + " (declare each as an ExternalParameter/InternalParameter "
                "and pass it to Model(parameters=...))")
        return self

    def __repr__(self):
        status = "PASS" if self.ok else "FAIL"
        parts = [f"undeclared={[str(s) for s in self.undeclared]}"]
        if self.flavour_matrices:
            parts.append("flavour_matrices="
                         f"{[str(b) for b in self.flavour_matrices]}")
        return f"ParameterReport({', '.join(parts)}, {status})"


def _table(header, rows):
    """Left-aligned plain-text table."""
    widths = [max(len(str(r[k])) for r in [header] + rows)
              for k in range(len(header))]

    def line(row):
        return "  ".join(str(c).ljust(w) for c, w in zip(row, widths)).rstrip()

    return "\n".join([line(header), line(["-" * w for w in widths])]
                     + [line(r) for r in rows])


def _md_table(header, rows):
    def line(row):
        return "| " + " | ".join(str(c) or " " for c in row) + " |"

    return "\n".join([line(header), line(["---"] * len(header))]
                     + [line(r) for r in rows])


class ModelSummary:
    """The field-content and parameter tables of a model, as one would print
    them in a paper.  ``print()`` gives aligned text; a notebook renders the
    Markdown tables.  Built by :meth:`Model.summary`.
    """

    def __init__(self, name, field_header, field_rows, param_header,
                 param_rows):
        self.name = name
        self.field_header = field_header
        self.field_rows = field_rows
        self.param_header = param_header
        self.param_rows = param_rows

    def __str__(self):
        out = [f"Model: {self.name}", "", "Fields",
               _table(self.field_header, self.field_rows)]
        if self.param_rows:
            out += ["", "Parameters",
                    _table(self.param_header, self.param_rows)]
        return "\n".join(out)

    __repr__ = __str__

    def _repr_markdown_(self):
        out = [f"**Model: {self.name}**", "",
               _md_table(self.field_header, self.field_rows)]
        if self.param_rows:
            out += ["", _md_table(self.param_header, self.param_rows)]
        return "\n".join(out)


class Model:
    """A BSM model: symmetries + fields + parameters + Lagrangian.

    All pipeline stages are **lazy** — nothing is solved at construction.

    Pipeline surface:

    - :meth:`check_invariance` — gauge/discrete/global invariance of every
      term (``global_groups``: :class:`~feynlag.groups.GlobalU1` groups, e.g. a
      Froggatt–Nielsen U(1) with per-flavour charges),
      hermiticity per sector, mass-dimension power counting;
    - :attr:`potential`, :attr:`vacuum` — EWSB setup (``L ⊃ −V``);
    - :meth:`tadpoles`, :meth:`solve_tadpoles` — vacuum conditions;
    - :meth:`mass_matrix` — real or charged scalar blocks at the vacuum;
    - :meth:`rotate` — register weak → physical Rotations;
    - :meth:`physical_lagrangian` — shifted, tadpole-substituted, rotated L;
    - :meth:`interactions`, :meth:`feynman_rules` — vertex extraction.
    """

    def __init__(self, name, gauge_groups=(), discrete_groups=(), fields=(),
                 parameters=None, lagrangian=None, global_groups=()):
        self.name = name
        self.gauge_groups = list(gauge_groups)
        self.discrete_groups = list(discrete_groups)
        #: global continuous symmetries (:class:`GlobalU1`): checked by
        #: :meth:`check_invariance`, never gauged, no anomaly constraint
        self.global_groups = list(global_groups)
        self.fields = list(fields)
        if parameters is None:
            parameters = ParameterSet()
        elif not isinstance(parameters, ParameterSet):
            parameters = ParameterSet(*parameters)
        self.parameters = parameters
        self.lagrangian = lagrangian if lagrangian is not None else Lagrangian()

        for g in self.gauge_groups:
            if not isinstance(g, GaugeGroup):
                raise TypeError(f"{g!r} is not a GaugeGroup")
        for g in self.discrete_groups:
            if not isinstance(g, DiscreteSymmetry):
                raise TypeError(f"{g!r} is not a DiscreteSymmetry")
        for g in self.global_groups:
            if not isinstance(g, GlobalU1):
                raise TypeError(f"{g!r} is not a GlobalU1")

        #: registered weak → physical Rotations, in application order
        self.rotations = []
        self._tadpole_solutions = {}
        self._cache = {}

    @classmethod
    def most_general(cls, name, fields, gauge_groups=(), discrete_groups=(),
                     parameters=(), names=None, max_dim=4, **kwargs):
        """A model with the most general Lagrangian its symmetries allow.

        Every invariant operator of the scalars and fermions in ``fields``
        gets a named coupling (:func:`feynlag.general.most_general_lagrangian`),
        and the kinetic terms are added.  The result is an ordinary
        :class:`Model`; the generated operators and couplings are listed by
        ``model.general``.

        Args:
            fields: scalars and fermions (and optionally the gauge bosons;
                any group's bosons not listed are added).
            parameters: parameters that already exist (gauge couplings, VEVs);
                the generated couplings are appended.
            names: ``{operator label: coupling name}`` overrides.
            max_dim: ``4`` or ``5`` (Weinberg operator).
            **kwargs: forwarded to :class:`Model`; ``global_groups`` is also
                imposed on the generated operators.
        """
        from .general import most_general_lagrangian

        from .fields import GaugeBoson

        general = most_general_lagrangian(
            fields, gauge_groups, discrete_groups, names=names,
            max_dim=max_dim, global_groups=kwargs.get("global_groups", ()))
        # the kinetic terms contain the gauge bosons, which must be among the
        # model's fields for the invariance check: add any not listed
        fields = list(fields)
        for g in gauge_groups:
            if not any(isinstance(f, GaugeBoson) and f.group is g
                       for f in fields):
                fields.append(g.bosons())
        model = cls(name, gauge_groups=gauge_groups,
                    discrete_groups=discrete_groups, fields=fields,
                    parameters=list(parameters) + general.parameters,
                    lagrangian=general.lagrangian, **kwargs)
        model.general = general
        return model

    def term_coverage(self, max_dim=4):
        """Which invariants allowed by the declared symmetries this model's
        potential and Yukawa sector contain, which they leave out, and what
        they contain beyond them (:func:`feynlag.general.term_coverage`)."""
        from .general import term_coverage
        return term_coverage(self, max_dim=max_dim)

    def missing_terms(self, max_dim=4):
        """The allowed invariants this model does not contain, as
        :class:`~feynlag.suggest.SuggestedTerm` objects (see
        :meth:`term_coverage`)."""
        return self.term_coverage(max_dim=max_dim).missing

    def _invalidate(self):
        """Drop cached pipeline results after a state mutation."""
        self._cache.clear()

    def _vev_state(self):
        """The VEV registrations of every scalar, to detect a later
        ``Scalar.expand_vev`` (which mutates the field, not the model)."""
        return tuple((id(s), tuple(s.vev_expansions.items()))
                     for s in self.scalars)

    def _sync_vev_state(self):
        """Drop every cached result if a VEV was registered since they
        were computed; the vacuum, tadpoles and shifted Lagrangian all
        depend on it."""
        state = self._vev_state()
        if self._cache.get("_vev_state") != state:
            self._cache.clear()
            self._cache["_vev_state"] = state

    # ------------------------------------------------------------------ EWSB

    @property
    def scalars(self):
        return [f for f in self.fields if isinstance(f, Scalar)]

    @property
    def potential(self):
        """The scalar potential ``V`` (the Lagrangian stores ``−V``)."""
        return -self.lagrangian.sector("potential")

    @property
    def vacuum(self):
        self._sync_vev_state()
        if "vacuum" not in self._cache:
            self._cache["vacuum"] = Vacuum(self.scalars)
        return self._cache["vacuum"]

    def tadpoles(self):
        """Tadpole conditions ``{vev: ∂V/∂vev |_vacuum}``."""
        self._sync_vev_state()
        if "tadpoles" not in self._cache:
            self._cache["tadpoles"] = extract_tadpoles(self.potential,
                                                       self.vacuum)
        return self._cache["tadpoles"]

    def solve_tadpoles(self, for_params):
        """Solve tadpoles for ``for_params``; solutions are remembered and
        applied by :meth:`mass_matrix` / :meth:`physical_lagrangian`, and
        any :class:`InternalParameter` among them gets defined."""
        solution = solve_tadpoles(self.potential, self.vacuum, for_params)
        self._tadpole_solutions.update(solution)
        self._invalidate()
        return solution

    def mass_matrix(self, fields, charged=False):
        """Scalar mass matrix at the vacuum for a block of fields.

        Args:
            fields: real fluctuation symbols (CP-even/odd block) or complex
                weak components with ``charged=True``.
            charged: use the ``∂²V/∂φ̄∂φ`` complex-field derivative.
        """
        builder = charged_mass_matrix if charged else scalar_mass_matrix
        return builder(self.potential, self.vacuum, list(fields),
                       tadpole_subs=self._tadpole_solutions)

    def gauge_mass_matrix(self, gauge_components):
        """Gauge boson mass matrix from the (vacuum-evaluated) kinetic
        sector: ``M²_ab = ∂²L_kin,vac/∂A^a∂A^b``."""
        return gauge_mass_matrix(self.lagrangian.sector("kinetic"),
                                 self.vacuum, list(gauge_components),
                                 tadpole_subs=self._tadpole_solutions)

    # ------------------------------------------------------- physical basis

    def rotate(self, rotation):
        """Register a weak → physical :class:`~feynlag.vacuum.Rotation`."""
        self.rotations.append(rotation)
        self._invalidate()
        return rotation

    def mass_blocks(self, kind=None):
        """The blocks of fields that mix in the mass matrix at the vacuum.

        Scalars are partitioned by what actually mixes (so the CP-even/odd
        split appears when CP is conserved and not otherwise), tagged with
        the electric charge derived from the vacuum and with their Goldstone
        directions; gauge bosons are split into charge eigenstates and
        neutral blocks carrying the photon direction; Dirac fermion legs
        likewise.  See :func:`feynlag.vacuum.physical.mass_blocks`.

        Args:
            kind: ``"scalar"``, ``"gauge"``, ``"fermion"`` or ``None`` (all).
        """
        from .vacuum.physical import mass_blocks
        return mass_blocks(self, kind=kind)

    def diagonalize(self, block, names=None, **kwargs):
        """Rotate a :class:`~feynlag.vacuum.physical.MassBlock` to its mass
        eigenstates, register the rotation and record the new states in
        :attr:`physical`.  Arguments as
        :func:`feynlag.vacuum.physical.diagonalize_block`."""
        from .vacuum.physical import diagonalize_block
        return diagonalize_block(self, block, names=names, **kwargs)

    @property
    def physical(self):
        """The accumulated physical states
        (:class:`~feynlag.vacuum.physical.PhysicalRegistry`): ``bosons``,
        ``cmap``, ``conjugates``, ``charges``, ``goldstones``, ``masses``."""
        if getattr(self, "_physical", None) is None:
            from .vacuum.physical import PhysicalRegistry
            self._physical = PhysicalRegistry(self)
        return self._physical

    def physical_lagrangian(self, sector=None):
        """The Lagrangian in the physical basis: vacuum-shifted, tadpole
        solutions substituted, all registered rotations applied, expanded."""
        key = ("physical_lagrangian", sector)
        self._sync_vev_state()
        if key not in self._cache:
            L = (self.lagrangian.total if sector is None
                 else self.lagrangian.sector(sector))
            # a model with no VEV'd scalar (QED, scalar QED) has nothing to
            # shift: its physical Lagrangian is the one written
            if any(getattr(sc, "vev_expansions", None) for sc in self.scalars):
                L = self.vacuum.shift(L)
            if self._tadpole_solutions:
                L = L.subs(self._tadpole_solutions)
            for rot in self.rotations:
                L = L.xreplace(rot.substitution())
            self._cache[key] = sp.expand(L)
        return self._cache[key]

    # -------------------------------------------------------------- vertices

    def interactions(self, fields, sector=None, conjugate_map=None,
                     min_legs=3):
        """Extract interaction coefficients from the physical Lagrangian.

        Args:
            fields: physical field symbols to extract vertices for.
            sector: restrict to one Lagrangian sector (default: all).
            conjugate_map: optional ``{conjugate(φ): φ̄_symbol}`` dict
                normalizing conjugated complex fields into plain symbols
                (e.g. ``conjugate(Gp) → Gm``) before extraction.
            min_legs: drop monomials with fewer field legs (default 3 —
                vacuum/tadpole/mass terms are not interactions).

        Returns:
            ``{n_fields: {sorted-field-tuple: coefficient}}``.
        """
        L = self.physical_lagrangian(sector=sector)
        if L.has(PartialMu):
            # derivative couplings: Leibniz-expand and go to momentum space;
            # conjugated complex fields are dynamical too
            dynamical = list(fields)
            if conjugate_map:
                dynamical += list(conjugate_map.keys())
            L = to_momentum_space(L, dynamical)
        if conjugate_map:
            L = L.xreplace(conjugate_map)
        table = extract_interaction_coefficients(L, list(fields))
        return {n: terms for n, terms in table.items() if n >= min_legs}

    # ---------------------------------------------------------------- spins

    def gauge_vertices(self, groups=None, basis=None, simplifier=sp.simplify,
                       include=("VVV", "VVVV")):
        """VVV and VVVV :class:`Vertex` objects for the gauge self-couplings.

        The second extraction track for bosons: the Yang-Mills sector has no
        Lagrangian term (``-1/4 F F`` is never written), so these vertices
        come from the group's structure constants rotated into the physical
        basis by the registered :attr:`rotations`, and do **not** overlap
        :meth:`vertices` output.  See
        :func:`~feynlag.gauge_basis.gauge_self_couplings`.

        Couplings are in feynlag's own convention; the field->particle leg
        sign a UFO needs is applied at export by the writer
        (:mod:`feynlag.export.ufo.legs`).

        Note ``groups`` defaults to every non-abelian group on the model, and
        an **unbroken** one raises: its "physical" basis is its weak-basis
        adjoint components, whose couplings carry the group factor (use
        ``adjoint_vvv``/``adjoint_vvvv`` for those).  A model with both an
        electroweak and a colour group therefore needs an explicit
        ``groups=[SU2L]``.
        """
        from .gauge_basis import gauge_self_couplings
        key = ("gauge_vertices",
               None if groups is None else tuple(g.name for g in groups),
               None if basis is None else tuple(basis),
               tuple(include), getattr(simplifier, "__name__", repr(simplifier)))
        if key not in self._cache:
            self._cache[key] = gauge_self_couplings(
                self, groups=groups, basis=basis, simplifier=simplifier,
                include=include)
        return self._cache[key]

    def spin_map(self, conjugate_map=None):
        """``{symbol: spin}`` for every known component, fluctuation and
        rotated physical field (rotations propagate block spin; conjugate
        partners inherit the spin of the field they conjugate)."""
        spins = {}
        for f in self.fields:
            spin = getattr(f, "spin", None)
            for c in f.components:
                spins[c] = spin
            for comp, (vev, re, im) in getattr(f, "vev_expansions",
                                               {}).items():
                spins[re] = 0
                if im is not None:
                    spins[im] = 0
        for rot in self.rotations:
            block = {spins.get(o) for o in rot.old_fields}
            if len(block) == 1:
                spin = block.pop()
                for nf in rot.new_fields:
                    spins[nf] = spin
        if conjugate_map:
            for conj_node, partner in conjugate_map.items():
                base = conj_node.args[0] if conj_node.args else conj_node
                if base in spins:
                    spins[partner] = spins[base]
        return spins

    def vertices(self, fields, sector=None, conjugate_map=None, min_legs=3,
                 simplifier=None):
        """Extract :class:`~feynlag.vertices.vertex.Vertex` objects (typed by
        the closed Lorentz catalog) from the physical Lagrangian."""
        table = self.interactions(fields, sector=sector,
                                  conjugate_map=conjugate_map,
                                  min_legs=min_legs)
        spins = self.spin_map(conjugate_map=conjugate_map)
        out = []
        for terms in table.values():
            for field_tuple, coeff in terms.items():
                if simplifier is not None:
                    coeff = simplifier(coeff)
                if coeff == 0:
                    continue
                out.append(Vertex.from_coefficient(field_tuple, coeff,
                                                   spin_map=spins))
        return out

    def feynman_rules(self, fields, sector=None, conjugate_map=None,
                      min_legs=3, simplifier=None):
        """Feynman rules ``i × coefficient × ∏(multiplicity)!`` per vertex.

        Returns:
            flat dict ``{sorted-field-tuple: rule}``.
        """
        table = self.interactions(fields, sector=sector,
                                  conjugate_map=conjugate_map,
                                  min_legs=min_legs)
        rules = {}
        for terms in table.values():
            for field_tuple, coeff in terms.items():
                rule = feynman_rule(coeff, field_tuple)
                if simplifier is not None:
                    rule = simplifier(rule)
                if rule != 0:
                    rules[field_tuple] = rule
        return rules

    # ------------------------------------------------------------ invariance

    def check_invariance(self, hermiticity=True, dimension=True, max_dim=4,
                         raise_on_failure=False):
        """Check every Lagrangian term against every declared symmetry.

        Args:
            hermiticity: also check ``L = L*`` per sector.
            dimension: also check mass dimension ≤ ``max_dim`` per term.
            max_dim: the mass-dimension ceiling for the dimension check.
                Defaults to ``4`` (renormalisable); raise it to admit
                higher-dimension effective operators — e.g. ``6`` for the
                four-fermion (FFFF) operators, ``5`` for the Weinberg operator.
            raise_on_failure: raise ``ValueError`` instead of returning a
                failing report.

        Returns:
            :class:`InvarianceReport`.
        """
        from .fields import GaugeBoson
        from .invariance import u1_charge_breakdown

        report = InvarianceReport()

        def fail(term, name, details, hint):
            report.failures.append((term, name, details))
            report.hints.append(hint)

        def gauge_hint(term, group, violations):
            if group.abelian:
                charged = u1_charge_breakdown(term.expr, self.fields, group)
                if charged:
                    shown = "; ".join(f"{m} has charge {q}"
                                      for m, q in charged[:4])
                    more = (f" (and {len(charged) - 4} more)"
                            if len(charged) > 4 else "")
                    return (f"{group.name} charges do not cancel: "
                            f"{shown}{more}")
                return f"not invariant under {group.name}"
            listed = any(isinstance(f, GaugeBoson) and f.group is group
                         for f in self.fields)
            if not listed and term.expr.has(*group.bosons().components):
                return (f"the term contains {group.name} gauge bosons, but "
                        f"they are not in Model(fields=...); add "
                        f"{group.name}.bosons() to the model's fields so they "
                        f"transform in the adjoint")
            return (f"the {group.name} indices are not contracted to a "
                    f"singlet (generators violated: "
                    f"{[a for a, _c in violations]})")

        for term in self.lagrangian:
            for group in self.gauge_groups:
                ok, violations = check_gauge_invariance(
                    term.expr, self.fields, group)
                report.checked += 1
                if not ok:
                    fail(term, f"gauge:{group.name}", violations,
                         gauge_hint(term, group, violations))
            for group in self.discrete_groups:
                ok, violations = check_discrete_invariance(term.expr, group)
                report.checked += 1
                if not ok:
                    fail(term, f"discrete:{group.name}", violations,
                         f"changes under {group.name} generator(s) "
                         f"{[a for a, _r in violations]}")
            for group in self.global_groups:
                ok, violations = check_global_invariance(term.expr, group)
                report.checked += 1
                if not ok:
                    fail(term, f"global:{group.name}", violations,
                         f"carries a net {group.name} charge")
            if dimension:
                ok, worst = check_mass_dimension(
                    term.expr, self.fields, self.parameters, max_dim=max_dim)
                report.checked += 1
                if not ok:
                    fail(term, "mass-dimension",
                         f"dimension {worst} > {max_dim}",
                         f"mass dimension {worst} exceeds {max_dim}: declare "
                         f"the coupling's unit_dim, or raise max_dim for an "
                         f"effective operator")

        if hermiticity:
            for sector in SECTORS:
                expr = self.lagrangian.sector(sector)
                if expr == 0:
                    continue
                ok, residual = check_hermiticity(expr)
                report.checked += 1
                if not ok:
                    fake_term = LagrangianTerm(expr, sector=sector,
                                               name=f"<sector {sector}>")
                    fail(fake_term, "hermiticity", residual,
                         f"the {sector} sector is not hermitian: a term is "
                         f"missing its '+ h.c.' (or a coupling that should "
                         f"be real is complex)")

        if raise_on_failure:
            report.raise_on_failure()
        return report

    def check_anomalies(self, raise_on_failure=False):
        """Check that gauge anomalies cancel for the declared fermion content.

        Returns an :class:`~feynlag.anomalies.AnomalyReport`; see
        :mod:`feynlag.anomalies`.
        """
        from .anomalies import check_anomaly_free
        report = check_anomaly_free(self)
        if raise_on_failure:
            report.raise_on_failure()
        return report

    # --------------------------------------------------------- bookkeeping

    def check_parameters(self):
        """Report Lagrangian symbols that are not declared parameters.

        Scans every Lagrangian term and every VEV for free symbols and removes
        the declared parameters, the field components (and bar legs), and the
        integer index symbols (flavour and Lorentz).  What is left was most
        likely meant to be a parameter and was never passed to
        ``Model(parameters=...)``.

        Returns:
            :class:`ParameterReport` (``.ok`` iff nothing is undeclared).
        """
        from .fields import Fermion

        expr = self.lagrangian.total
        symbols = set(expr.free_symbols)
        known = {p.symbol for p in self.parameters}
        fermion_bases = set()
        for f in self.fields:
            for comp in f.components:
                if isinstance(comp, sp.IndexedBase):
                    known.add(comp.label)
                    fermion_bases.add(comp)
                else:
                    known.add(comp)
            if isinstance(f, Fermion):
                for bar in f.bar_components:
                    known.add(bar.label)
                    fermion_bases.add(bar)
            for vev, re, im in getattr(f, "vev_expansions", {}).values():
                symbols |= sp.sympify(vev).free_symbols
                known.add(re)
                if im is not None:
                    known.add(im)

        matrices = {a.base for a in expr.atoms(sp.Indexed)} - fermion_bases
        known |= {b.label for b in matrices}
        undeclared = [s for s in symbols
                      if isinstance(s, sp.Symbol) and not s.is_integer
                      and s not in known]
        return ParameterReport(sorted(undeclared, key=str),
                               sorted(matrices, key=str))

    def undeclared_symbols(self):
        """Symbols used in the Lagrangian that are neither a declared
        parameter nor a field (see :meth:`check_parameters`)."""
        return self.check_parameters().undeclared

    def summary(self):
        """Field-content and parameter tables (:class:`ModelSummary`).

        One row per field with its type, its representation under every gauge
        group (the charge for a U(1), the dimension label otherwise), its
        discrete irrep and global charge where assigned, the number of
        flavours and any VEV; then one row per parameter.  Read-only.
        """
        from .fields import Fermion, GaugeBoson, Scalar

        def kind(f):
            if isinstance(f, GaugeBoson):
                return "vector"
            if isinstance(f, Fermion):
                return f"fermion {f.chirality}" if f.chirality else "fermion"
            if isinstance(f, Scalar):
                return "real scalar" if f.real else "scalar"
            return type(f).__name__

        def gauge_rep(f, g):
            if isinstance(f, GaugeBoson):
                if getattr(f, "group", None) is g:
                    return "0" if getattr(g, "abelian", False) else "adj"
                return "0" if getattr(g, "abelian", False) else "1"
            if getattr(g, "abelian", False):
                return str(f.charge(g))
            return str(f.reps.get(g, 1))

        def discrete_rep(f, g):
            members = set(f.components) | {f}
            for irrep, multiplet in g.assignments:
                if any(m is f or m in members for m in multiplet):
                    return str(irrep)
            return ""

        def global_charge(f, g):
            for field, charge in g.assignments:
                if field is f:
                    return str(charge)
            return ""

        def vev(f):
            out = []
            for comp, (v, _re, im) in getattr(f, "vev_expansions",
                                              {}).items():
                out.append(f"⟨{comp}⟩ = {v}" if im is None
                           else f"⟨{comp}⟩ = {v}/√2")
            return ", ".join(out)

        header = (["field", "type"] + [g.name for g in self.gauge_groups]
                  + [g.name for g in self.discrete_groups]
                  + [g.name for g in self.global_groups]
                  + ["flavours", "components", "VEV"])
        rows = []
        for f in self.fields:
            rows.append(
                [f.name, kind(f)]
                + [gauge_rep(f, g) for g in self.gauge_groups]
                + [discrete_rep(f, g) for g in self.discrete_groups]
                + [global_charge(f, g) for g in self.global_groups]
                + [str(f.nflavors) if isinstance(f, Fermion) else "",
                   ", ".join(str(getattr(c, "label", c))
                             for c in f.components),
                   vev(f)])

        param_rows = []
        for p in self.parameters:
            value = getattr(p, "value", None) if p.nature == "external" \
                else getattr(p, "expr", None)
            param_rows.append([p.name, p.nature,
                               "" if value is None else str(value),
                               str(p.unit_dim)])
        return ModelSummary(self.name, header, rows,
                            ["parameter", "nature", "value / expression",
                             "mass dim"], param_rows)

    def validate(self, invariance=True, hermiticity=True, dimension=True,
                 max_dim=4, anomalies=True, ufo_path=None, external_values=None,
                 charges=None, fields=None, conjugate_map=None,
                 conjugates=None, fermion_table=None, raise_on_failure=False,
                 parameters=False):
        """Run every applicable consistency check and aggregate the results.

        The umbrella entry point: it runs the symmetry/hermiticity/dimension
        checks ({meth}`check_invariance`), the gauge-anomaly check
        ({meth}`check_anomalies`, skipped when the model has no charged
        fermions), and — if ``ufo_path`` names a written UFO directory — the
        numeric round-trip of the exported model
        ({func}`~feynlag.verify.verify_ufo_numeric`).

        When a declared ``charges`` map and the physical ``fields`` list are
        supplied it also runs the charge-based checks
        ({mod}`feynlag.charges`): per-vertex charge conservation, the
        declared-vs-vacuum-derived charge-consistency cross-check (only when
        the model has a vacuum), and vertex-level hermiticity pairing.

        Args:
            invariance / hermiticity / dimension: toggle and configure the
                :meth:`check_invariance` pass.
            max_dim: mass-dimension ceiling forwarded to
                :meth:`check_invariance` (default ``4``; set ``6`` for
                four-fermion EFT operators, ``5`` for the Weinberg operator).
            anomalies: run the gauge-anomaly check when applicable.
            ufo_path: directory written by ``write_ufo`` to round-trip; skip
                if ``None``.
            external_values: optional external-parameter overrides forwarded to
                the UFO round-trip.
            charges: declared ``{physical field: electric charge}`` map; enables
                the charge-based checks (needs ``fields`` too).
            fields: physical boson symbols to extract vertices from (as in
                :meth:`feynman_rules`).
            conjugate_map: ``{conjugate(sym): partner}`` for vertex extraction.
            conjugates: full antiparticle pairing ``{field: partner}`` (both
                directions) for hermiticity pairing; defaults to the pairs in
                ``conjugate_map``.
            fermion_table: optional ``extract_fermion_vertices`` output to add
                the fermionic vertices to the charge/hermiticity checks.
            raise_on_failure: raise ``ValueError`` if any check fails.
            parameters: also run :meth:`check_parameters` (every Lagrangian
                symbol is a declared parameter or a field).  Off by default.

        Returns:
            :class:`ValidationReport`.
        """
        from .fields import Fermion

        checks = {}
        if parameters:
            checks["parameters"] = self.check_parameters()
        if invariance:
            checks["invariance"] = self.check_invariance(
                hermiticity=hermiticity, dimension=dimension, max_dim=max_dim)
        if anomalies:
            has_charged_fermions = bool(self.gauge_groups) and any(
                isinstance(f, Fermion) and f.reps for f in self.fields)
            checks["anomalies"] = (self.check_anomalies()
                                   if has_charged_fermions else None)
        if ufo_path is not None:
            from .verify import verify_ufo_numeric
            checks["ufo_roundtrip"] = verify_ufo_numeric(
                ufo_path, external_values=external_values)
        if charges is not None and fields is not None:
            from .charges import (
                ChargeRegistry, check_charge_conservation,
                check_charge_consistency, check_hermiticity_pairing)
            registry = ChargeRegistry(charges, conjugate_map=conjugate_map)
            verts = self.vertices(fields, conjugate_map=conjugate_map,
                                  simplifier=sp.simplify)
            if conjugates is None:
                conjugates = {}
                for conj_node, partner in (conjugate_map or {}).items():
                    base = conj_node.args[0] if conj_node.args else conj_node
                    conjugates[base] = partner
                    conjugates[partner] = base
            checks["charge_conservation"] = check_charge_conservation(
                registry, bosonic_vertices=verts, fermion_table=fermion_table)
            has_vacuum = any(getattr(f, "vev_expansions", None)
                             for f in self.fields)
            checks["charge_consistency"] = (
                check_charge_consistency(self, registry)
                if has_vacuum and self.rotations else None)
            checks["hermiticity_pairing"] = check_hermiticity_pairing(
                bosonic_vertices=verts, conjugates=conjugates,
                fermion_table=fermion_table)

        report = ValidationReport(checks)
        if raise_on_failure:
            report.raise_on_failure()
        return report
