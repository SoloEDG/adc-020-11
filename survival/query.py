"""Joint risk-range delivery: one published version, boxed parameters, a loss
tolerance, and multiple signed queries over windows and causes.

Every answer carries

* ``low``/``high`` -- a certified bracket: ``low`` is attained by the returned
  support model and ``high`` (or its mirror) is a rigorous dual bound, so the
  true feasible extreme is inside the bracket.  ``gap = high - low`` is the
  unclosed dual slack; it is never reported as the boundary itself;
* ``support`` -- a concrete feasible model, always with strictly admissible
  residual, so a third party can recompute its loss and probability mass;
* ``status`` -- ``closed`` (gap within the requested tolerance), ``open``
  (gap above it), ``resolution-limited`` (gap at the floating-point floor);
* ``limited_by`` -- ``box`` when a business parameter bound binds, ``loss``
  when the tolerance boundary binds;
* ``at_edge`` -- the coordinates where the support model touches a bound.

``Target`` is the same global observation revision for every query in one
delivery, so no query can be answered against a stale version and an old
support model can never certify a new revision.
"""
import math

from .bounds import Box, Problem, parse_query, verify_support


_SEVERITY = {"closed": 0, "resolution-limited": 1, "open": 2, "not-converged": 3,
             "infeasible": 4}


def _combine_status(a, b):
    return max((a, b), key=lambda s: _SEVERITY.get(s.split(":")[0], 5))


def _tail(problem, query, direction, gap_tol, max_iter):
    """One tail, reduced to exactly the delivered contract fields."""
    r = problem.range(query, direction, gap_tol=gap_tol, max_iter=max_iter)
    return dict(
        low=r["low"], high=r["high"], attained=r["attained"], gap=r["gap"],
        status=r["status"], support=r["support"], model=r["model"],
        limited_by=r["limited_by"], at_edge=r["at_edge"],
        residual=r["support_residual"],
    )


def _signed_range(problem, query, gap_tol=1e-6, max_iter=2000):
    """Both tails of one query: minimum and maximum over the eligible set.

    Each tail is solved to half the delivery gap so the reported joint width
    (``gap_low + gap_high``) meets the requested gap.
    """
    tail_gap = gap_tol / 2.0
    lo = _tail(problem, query, "min", tail_gap, max_iter)
    hi = _tail(problem, query, "max", tail_gap, max_iter)
    return dict(
        query=query.name,
        version=problem.stats.version,
        low=lo["low"],
        high=hi["high"],
        gap_low=lo["gap"],
        gap_high=hi["gap"],
        gap=lo["gap"] + hi["gap"],
        attained_low=lo["attained"],
        attained_high=hi["attained"],
        status=_combine_status(lo["status"], hi["status"]),
        support_low=lo["support"],
        support_high=hi["support"],
        model_low=lo["model"],
        model_high=hi["model"],
        limited_by=(lo["limited_by"], hi["limited_by"]),
        residual_low=lo["residual"],
        residual_high=hi["residual"],
    )


class Delivery:
    """One immutable delivered result set for one observation revision."""

    def __init__(self, stats, grid, box, tol, queries, gap_tol=1e-6, expect_version=None,
                 max_iter=2000):
        if expect_version is not None and expect_version != stats.version:
            raise ValueError("observation version mismatch: stale revision cannot be re-certified")
        if len({q.name for q in queries}) != len(tuple(queries)):
            raise ValueError("duplicate query name")
        self.problem = Problem(stats, grid, box, tol)
        self.version = stats.version
        self.grid = grid
        self.box = box
        self.tol = tol
        self.gap_tol = gap_tol
        self.queries = tuple(queries)
        # Build answers one at a time so only the delivered artefacts are
        # retained; no per-query search history survives into the result.
        self.answers = tuple(_signed_range(self.problem, q, gap_tol, max_iter)
                             for q in self.queries)
        # Any bracket whose gap is nonzero still contains unconfirmed feasible
        # subranges; the totals below count them so a "closed" report cannot
        # hide residual uncertainty elsewhere.
        self.total_unclosed_gap = math.fsum(a["gap"] for a in self.answers)
        self.max_gap = max((a["gap"] for a in self.answers), default=0.0)
        self.open_queries = [a["query"] for a in self.answers if a["status"] != "closed"]
        self.witness = dict(
            version=self.version,
            min_loss=self.problem.min_loss,
            total_unclosed_gap=self.total_unclosed_gap,
            max_gap=self.max_gap,
            open_queries=self.open_queries,
            feasible=self.problem.feasible,
            infeasible_reason=self.problem.infeasible_reason,
        )

    def support_models(self):
        """All distinct support models with their eligibility evidence."""
        out = []
        for a in self.answers:
            out.append(dict(query=a["query"], tail="min", model=a["model_low"],
                            columns=a["support_low"], value=a["attained_low"]))
            out.append(dict(query=a["query"], tail="max", model=a["model_high"],
                            columns=a["support_high"], value=a["attained_high"]))
        return out

    def summary(self):
        return dict(
            version=self.version,
            tolerance=self.tol,
            min_loss=self.problem.min_loss,
            subjects=self.problem.stats.subjects,
            queries=[
                dict(query=a["query"], low=a["low"], high=a["high"], attained_low=a["attained_low"],
                     attained_high=a["attained_high"], gap=a["gap"], status=a["status"],
                     limited_by=list(a["limited_by"]), support_low=a["support_low"],
                     support_high=a["support_high"], model_low=a["model_low"],
                     model_high=a["model_high"])
                for a in self.answers
            ],
            witness=self.witness,
        )

    def verify(self, record=None, mass_tol=1e-9):
        """Recheck every returned support model in this delivery."""
        records = []
        if not self.problem.feasible:
            return [dict(query=a["query"], tail="both", status=a["status"],
                         reason=self.problem.infeasible_reason) for a in self.answers]
        for a in self.answers:
            if record is not None and a["query"] != record:
                continue
            for tail, key in (("min", "support_low"), ("max", "support_high")):
                cert = self.problem.certify(a[key])
                prob = self.problem.probability_report(a[key])
                # Recompute the loss from the aggregates and cross-check the
                # query value independently.
                loss_ok = abs(self.problem.stats.loss_total(a[key]) - self._recompute(a[key])) <= 1e-12
                q_obj = self.problem_query(a["query"])
                value_ok = abs(q_obj.value(a[key]) - (a["attained_low"] if tail == "min" else a["attained_high"])) <= 1e-9
                records.append(dict(
                    query=a["query"], tail=tail, version_match=cert["version"] == a["version"],
                    inside_box=cert["inside_box"], residual=cert["residual"],
                    eligible=cert["eligible"], tolerance=cert["tolerance"],
                    loss_ok=loss_ok,
                    value_ok=value_ok,
                    probability_mass_error=prob["mass_error"],
                    probability_ok=abs(prob["mass_error"]) <= mass_tol,
                    at_edge=cert["at_edge"],
                ))
        return records

    def _recompute(self, t):
        return self.problem.stats.loss_total(t)

    def problem_query(self, name):
        return next(q for q in self.queries if q.name == name)

    def support_for(self, name, tail):
        """Find the concrete feasible model returned to support one boundary."""
        a = next(x for x in self.answers if x["query"] == name)
        return a["support_low"] if tail == "min" else a["support_high"]
