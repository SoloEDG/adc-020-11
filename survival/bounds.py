"""Global loss-eligible level sets, certified two-sided query brackets and
independently checkable support models.

Model coordinate ``t[b][c]`` is the log-rate of bin ``b`` (interval
``(left, right]``) for cause ``c``.  With weighted exposure ``E_b`` and weighted
events ``n[b][c]``, accumulated from the same published observation revision,
the mean training loss is

    F(t) = (1/N) * sum_{b,c} (E_b * exp(t[b][c]) - n[b][c] * t[b][c]) .

``F`` is separable and strictly convex wherever exposure is positive.  Given a
business box ``[lo, hi]`` and tolerance ``tol`` the eligible set is
``S = {t in box : F(t) <= F* + tol}``, where ``F*`` is the box-constrained
minimum of ``F``.  ``S`` is convex, so every signed linear query form ``q.t``
(over windows and causes) has a convex range, and ``exp`` of a single-coordinate
query is a rigorous probability-ratio bound.

Both bracket sides are explicit.  For ``mu >= 0`` let ``t_mu`` minimise
``q.t + mu*(phi(t) - tol)`` on the box, with ``phi = F - F*``; the problem is
coordinate-separable with closed-form per-cause minimisers.  Then

    q.t >= q.t_mu + mu*(phi(t_mu) - tol)     for every feasible t,

because ``phi(t) <= tol`` on ``S``.  The multiplier root ``mu*`` of
``phi(t_mu) = tol`` makes ``t_mu*`` feasible and KKT-optimal, so bisection yields
a certified lower bound and an attained feasible upper bound.  The residual
``upper - lower`` is the unclosed gap; it is never reported as a global
boundary.  If the unconstrained box minimum is already eligible the range is
``box``-limited (exact, parameter edges bind before the loss does); if ``mu*``
diverges, the loss constraint is inactive over the whole box and the range is
also exact.
"""
import hashlib
import json
import math
from dataclasses import dataclass

from math import exp, log

from .prediction import predict


@dataclass(frozen=True)
class Box:
    lo: tuple
    hi: tuple

    def __post_init__(self):
        if not self.lo or len(self.lo) != len(self.hi):
            raise ValueError("box shape")
        for lo, hi in zip(self.lo, self.hi):
            if len(lo) != len(hi):
                raise ValueError("box shape")
            if any(not (math.isfinite(a) and math.isfinite(b)) for a, b in zip(lo, hi)):
                raise ValueError("finite box")
            if any(a > b for a, b in zip(lo, hi)):
                raise ValueError("box ordering")

    @property
    def bins(self):
        return len(self.lo)

    @property
    def causes(self):
        return len(self.lo[0])

    def contains(self, t):
        if len(t) != self.bins or any(len(r) != self.causes for r in t):
            return False
        return all(
            self.lo[b][c] <= t[b][c] <= self.hi[b][c]
            for b in range(self.bins) for c in range(self.causes)
        )

    def touches(self, t, rtol=1e-9):
        hits = []
        append = hits.append
        for b in range(self.bins):
            row_lo = self.lo[b]
            row_hi = self.hi[b]
            row_t = t[b]
            for c in range(self.causes):
                width = row_hi[c] - row_lo[c]
                reach = rtol * (1.0 if width < 1.0 else width)
                d_lo = row_t[c] - row_lo[c]
                if -reach <= d_lo <= reach:
                    append((b, c, "lo"))
                else:
                    d_hi = row_t[c] - row_hi[c]
                    if -reach <= d_hi <= reach:
                        append((b, c, "hi"))
        return tuple(hits)

    def as_dict(self):
        return dict(lo=[list(r) for r in self.lo], hi=[list(r) for r in self.hi])


def parse_query(name, terms, grid, causes):
    """``terms`` = iterable of ``(start, stop, cause, weight)``."""
    bins = len(grid.ends)
    weights = [[0.0] * causes for _ in range(bins)]
    left = 0.0
    for start, stop, cause, weight in terms:
        cause = int(cause)
        weight = float(weight)
        if not 0 <= cause < causes:
            raise ValueError("query cause")
        if not math.isfinite(weight) or weight == 0:
            raise ValueError("query weight")
        if not (math.isfinite(start) and math.isfinite(stop) and start < stop):
            raise ValueError("query window")
        if not (0 <= start < stop <= grid.ends[-1]):
            raise ValueError("query outside grid")
        left = 0.0
        for b, right in enumerate(grid.ends):
            if min(stop, right) - max(start, left) > 0:
                weights[b][cause] += weight
            left = right
    if not any(w for row in weights for w in row):
        raise ValueError("empty query")
    return Query(name, tuple((float(s), float(e), int(c), float(w)) for s, e, c, w in terms),
                 tuple(tuple(r) for r in weights))


class Query:
    __slots__ = ("name", "terms", "weights")

    def __init__(self, name, terms, weights):
        self.name = name
        self.terms = terms
        self.weights = weights

    def value(self, t):
        return q_value(self.weights, t)

    def nonempty(self):
        return any(w for row in self.weights for w in row)


def q_value(weights, t):
    if len(t) != len(weights) or any(len(r) != len(w) for r, w in zip(t, weights)):
        raise ValueError("query/model shape")
    return math.fsum(w * t[b][c] for b, row in enumerate(weights) for c, w in enumerate(row) if w)


def _reshape(flat, shape):
    bins, causes = shape
    return tuple(tuple(flat[b * causes:(b + 1) * causes]) for b in range(bins))


def _model_id(t, version):
    payload = json.dumps([[list(r) for r in t], version], sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()[:32]


class Problem:
    """One published observation revision, one box, one loss tolerance."""

    def __init__(self, stats, grid, box, tol):
        if stats.bins != len(grid.ends) or stats.causes != box.causes or stats.bins != box.bins:
            raise ValueError("stats/box/grid shape")
        if not math.isfinite(tol) or tol <= 0:
            raise ValueError("loss tolerance")
        self.stats = stats
        self.grid = grid
        self.box = box
        self.tol = tol
        self.opt, self.grad_opt = self._optimum()
        self.min_loss = self.stats.loss_mean(self.opt)
        self.gap_floor = 16.0 * math.ulp(max(abs(self.min_loss), 1.0))
        # A tolerance below the arithmetic resolution of the mean loss cannot
        # be resolved by any float model; that is a genuine infeasibility of
        # the requested problem, not a solver failure.  Identifiable rates also
        # require positive exposure somewhere.
        self.total_exposure = math.fsum(self.stats.exposures)
        self.feasible = bool(self.total_exposure > 0.0 and self.tol >= self.gap_floor)
        self.infeasible_reason = None if self.feasible else (
            "no exposure in any bin: rates are unidentified" if self.total_exposure <= 0.0
            else "loss tolerance below floating-point resolution of the mean loss")
        self._cmin = tuple(
            tuple(self._coord_loss(b, c, self.opt[b][c]) for c in range(self.stats.causes))
            for b in range(self.stats.bins)
        )

    def _optimum(self):
        t_rows, g_rows = [], []
        for b in range(self.stats.bins):
            t_row, g_row = [], []
            for c in range(self.stats.causes):
                n = self.stats.events[b][c]
                e = self.stats.exposures[b]
                lo, hi = self.box.lo[b][c], self.box.hi[b][c]
                raw = -math.inf if (n <= 0 or e <= 0) else math.log(n / e)
                t = lo if raw < lo else (hi if raw > hi else raw)
                t_row.append(t)
                g_row.append((e * math.exp(t) - n) / self.stats.mass)
            t_rows.append(tuple(t_row))
            g_rows.append(tuple(g_row))
        return tuple(t_rows), tuple(g_rows)

    def residual(self, t):
        """F(t) - F*: the only quantity that decides loss eligibility.

        Evaluated from the same aggregates and in the same separator form as
        ``min_loss`` so the reported residual is directly recomputable.
        """
        return self.stats.loss_mean(t) - self.min_loss

    @property
    def noise(self):
        """Floating-point resolution of the mean loss (absolute)."""
        return self.gap_floor

    def eligible(self, t):
        return self.residual(t) <= self.tol

    # ---- coordinate structure --------------------------------------------
    def _coord_loss(self, b, c, t):
        return self.stats.exposures[b] * math.exp(t) - self.stats.events[b][c] * t

    def _phi_corner(self):
        """Box corner that maximises the loss (phi is separable convex)."""
        out = []
        for b in range(self.stats.bins):
            row = []
            for c in range(self.stats.causes):
                l, h = self.box.lo[b][c], self.box.hi[b][c]
                row.append(l if self._coord_loss(b, c, l) >= self._coord_loss(b, c, h) else h)
            out.append(tuple(row))
        return tuple(out)

    def _min_radius(self):
        """Corner that minimises every coordinate's loss independently."""
        out = []
        for b in range(self.stats.bins):
            row = []
            for c in range(self.stats.causes):
                n = self.stats.events[b][c]
                lo, hi = self.box.lo[b][c], self.box.hi[b][c]
                raw = -math.inf if (n <= 0 or self.stats.exposures[b] <= 0) else math.log(n / self.stats.exposures[b])
                if raw < lo:
                    row.append(lo)
                elif raw > hi:
                    row.append(hi)
                else:
                    row.append(lo if raw == -math.inf else raw)
            out.append(tuple(row))
        return tuple(out)

    # ---- certified range -------------------------------------------------
    def range(self, query, direction="max", gap_tol=1e-6, max_iter=600):
        """Certified bracket for one signed query on the eligible set.

        ``direction='max'``: ``[low, high]`` encloses ``max_S q.t``; ``low`` is
        attained by the returned support model and ``high`` is a rigorous dual
        upper bound.  ``gap = high - low`` is the unclosed dual slack.  For
        ``direction='min'`` the roles mirror.  ``status`` is ``closed`` when the
        gap is within the requested tolerance, ``resolution-limited`` when the
        gap is within floating-point resolution, and ``open`` otherwise.
        """
        if direction not in ("min", "max"):
            raise ValueError("direction")
        if not math.isfinite(gap_tol) or gap_tol <= 0:
            raise ValueError("gap tolerance")
        floor = self.gap_floor
        sign = 1.0 if direction == "min" else -1.0
        if not query.nonempty():
            raise ValueError("empty query")
        q = tuple(tuple(sign * w for w in row) for row in query.weights)
        if not self.feasible:
            return self._record(query, direction, sign, math.nan, math.nan, math.nan, None,
                                "infeasible: " + str(self.infeasible_reason), (), "infeasible",
                                0, math.inf, self.gap_floor)

        # Box corner minimising q.t (free coordinates keep F*).
        t0 = tuple(
            tuple(
                (self.box.lo[b][c] if q[b][c] > 0 else self.box.hi[b][c]) if q[b][c] else self.opt[b][c]
                for c in range(self.stats.causes)
            )
            for b in range(self.stats.bins)
        )
        v0 = q_value(q, t0)
        phi0 = self.residual(t0)
        if phi0 <= self.tol:
            return self._record(query, direction, sign, v0, v0, phi0, t0,
                                "exact: box-limited (loss constraint inactive)", (),
                                "box", 0, 0.0, floor)

        # Feasibility certificate: the min-radius point minimises every
        # coordinate's loss, so its residual is exactly zero.  A nonzero value
        # means corrupt aggregates, not an empty feasible set.
        if self.residual(self._min_radius()) > 1e-6 * max(self.noise, self.tol):
            raise RuntimeError("min-radius model not minimal: inconsistent aggregates")

        # If the phi-maximising box corner is still eligible the loss
        # constraint never binds: the box alone determines the range.
        if self.residual(self._phi_corner()) <= self.tol:
            return self._record(query, direction, sign, v0, v0, phi0, t0,
                                "exact: box-limited (whole box eligible)", (),
                                "box", 0, 0.0, floor)

        # The tolerance is enforced on the numerator (total loss numerator)
        # so that the admissibility band does not round to a fraction of tol.
        # Any positive band would still be invisible in the mean loss.
        band = max(1e-11 * self.tol, self.gap_floor)
        target = self.tol - band

        # Pre-extract flat per-coordinate data once: the multiplier sweep is
        # the hot path, so keep a single reusable value buffer and return only
        # the floating-point query value and residual from each evaluation.
        e = self.stats.exposures
        n = self.stats.events
        mass = self.stats.mass
        lo = self.box.lo
        hi = self.box.hi
        cmin = self._cmin
        free0 = self.opt
        idx = [(b, c) for b in range(self.stats.bins) for c in range(self.stats.causes)]
        qf = [q[b][c] for b, c in idx]
        ef = [e[b] for b, c in idx]
        nf = [n[b][c] for b, c in idx]
        lof = [lo[b][c] for b, c in idx]
        hif = [hi[b][c] for b, c in idx]
        cf = [cmin[b][c] for b, c in idx]
        of = [free0[b][c] for b, c in idx]
        res_scale = 1.0 / mass
        buf = [0.0] * len(idx)

        def evaluate(mu):
            """Fill the reusable buffer and return (query value, residual)."""
            if mu == 0.0:
                for i, (w, l, h, o) in enumerate(zip(qf, lof, hif, of)):
                    buf[i] = l if w > 0 else h if w < 0 else o
            else:
                inv = mass / mu
                for i, (w, ee, nn, l, h, o) in enumerate(zip(qf, ef, nf, lof, hif, of)):
                    if w == 0.0:
                        buf[i] = o
                        continue
                    arg = nn - w * inv
                    if arg <= 0.0 or ee <= 0.0:
                        buf[i] = l if w > 0 else h
                    else:
                        tv = log(arg / ee)
                        buf[i] = l if tv < l else h if tv > h else tv
            acc = 0.0
            qv = 0.0
            for i, (ee, nn, c0, w) in enumerate(zip(ef, nf, cf, qf)):
                v = buf[i]
                acc += ee * exp(v) - nn * v - c0
                qv += w * v
            return qv, acc * res_scale

        def materialise():
            return _reshape(buf, (self.stats.bins, self.stats.causes))

        # The production result object retains only the delivered artefacts: the
        # working buffer is reused per evaluation and the support tuple is built
        # only when a candidate actually improves the bound, so peak state is
        # bounded by the delivery, not by the search history.

        # phi(t_mu) is nonincreasing in mu; scale the bracket from
        # mass/exposure so it starts near the natural loss scale.
        scale = self.stats.mass / min(x for x in e if x > 0)
        mu_lo = 0.0
        v_hi, phi_hi = evaluate(scale)
        mu_hi = scale
        while phi_hi > target:
            if mu_hi >= 1e14:
                raise RuntimeError("dual multiplier did not close; loss inactive or solver failure")
            mu_lo = mu_hi
            mu_hi *= 4.0
            v_hi, phi_hi = evaluate(mu_hi)

        # mu_lo is the last ineligible multiplier, mu_hi the first eligible one.
        # Every eligible probe is an attained candidate; every ineligible probe
        # still yields a rigorous dual bound.
        support = materialise()
        best_ub, support_phi = v_hi, phi_hi
        best_lb = evaluate(0.0)[0]  # mu = 0: pure box bound, no feasibility needed
        iterations = 0
        while iterations < max_iter:
            iterations += 1
            if mu_hi - mu_lo <= max(1e-15 * mu_hi, 1e-300):
                break
            mu_mid = 0.5 * (mu_lo + mu_hi)
            if mu_mid in (mu_lo, mu_hi):
                break
            v_m, phi_m = evaluate(mu_mid)
            cand = v_m + mu_mid * (phi_m - self.tol)
            if cand > best_lb:
                best_lb = cand
            if phi_m <= target:
                mu_hi = mu_mid
                if v_m < best_ub:
                    best_ub, support_phi, support = v_m, phi_m, materialise()
            else:
                mu_lo = mu_mid
            if best_ub - best_lb <= gap_tol:
                break

        # Explicit guarantee that support residual is within the band.
        if support_phi > target:
            support, support_phi = self.opt, self.residual(self.opt)
            best_ub = q_value(q, support)
            if support_phi > target:
                raise RuntimeError("no admissible support inside tolerance")

        if best_ub < best_lb - 1e-9 * max(1.0, abs(best_ub), abs(best_lb)):
            raise RuntimeError("dual bound above attained value; inconsistent bracket")
        best_lb = min(best_lb, best_ub)
        edges = self.box.touches(support)
        gap = best_ub - best_lb
        converged = mu_hi - mu_lo <= max(1e-15 * mu_hi, 1e-300)
        if gap <= gap_tol:
            status = "closed"
        elif gap <= max(floor, 1e-3 * gap_tol):
            status = "resolution-limited"
        elif converged:
            status = "open"
        else:
            status = "not-converged"
        # A coordinate touching a bound does not by itself mean the bound
        # binds: the optimum may itself sit on that bound.  The range is
        # box-limited only if the extremal support is AT the box while the
        # unconstrained optimum (F*) is strictly interior.
        interior_opt = all(
            self.box.lo[b][c] + 1e-9 * max(1.0, self.box.hi[b][c] - self.box.lo[b][c]) < self.opt[b][c] <
            self.box.hi[b][c] - 1e-9 * max(1.0, self.box.hi[b][c] - self.box.lo[b][c])
            for b in range(self.stats.bins) for c in range(self.stats.causes)
        )
        if edges and interior_opt:
            limited = "box"
        else:
            limited = "loss"
        return self._record(query, direction, sign, best_lb, best_ub, support_phi, support,
                            status, edges, limited, iterations, gap, floor)

    def _record(self, query, direction, sign, vlow, vhigh, residual, support, status, edges,
                limited, iterations, gap, floor=0.0):
        # q carries the sign flip for direction='max'.  Values of the original
        # query q_orig = sign*q, so the bracket maps back one-to-one.
        if support is None:
            return dict(
                query=query.name, direction=direction, version=self.stats.version,
                tolerance=self.tol, low=math.nan, high=math.nan, attained=math.nan,
                support=None, support_value=math.nan, support_loss=math.nan,
                support_residual=math.nan, support_eligible=False, at_edge=(),
                limited_by=limited, status=status, iterations=iterations,
                gap=math.inf, resolution=floor, min_loss=self.min_loss,
                subjects=self.stats.subjects, model=None,
            )
        orig_support = q_value(query.weights, support)
        if direction == "max":
            low, high = sign * vhigh, sign * vlow
        else:
            low, high = vlow, vhigh
        return dict(
            query=query.name, direction=direction, version=self.stats.version, tolerance=self.tol,
            low=low, high=high,
            attained=low if direction == "max" else high,
            support=support,

            support_value=orig_support,
            support_loss=self.stats.loss_total(support),
            support_residual=residual,
            support_eligible=residual <= self.tol,
            at_edge=edges, limited_by=limited, status=status, iterations=iterations,
            gap=high - low, resolution=floor, min_loss=self.min_loss,
            subjects=self.stats.subjects, model=_model_id(support, self.stats.version),
        )

    def certify(self, t):
        """Independent recheck of one support model."""
        t = tuple(tuple(r) for r in t)
        inside = self.box.contains(t)
        residual = self.residual(t) if inside else None
        return dict(
            version=self.stats.version,
            model=_model_id(t, self.stats.version),
            inside_box=inside,
            residual=residual,
            eligible=bool(inside and residual <= self.tol),
            resolution=self.noise,
            tolerance=self.tol,
            at_edge=self.box.touches(t) if inside else (),
            loss=self.stats.loss_total(t) if inside else None,
        )

    def probability_report(self, t, start=0.0, stop=None):
        """Joint survival/incidence report of a support model on this grid."""
        stop = self.grid.ends[-1] if stop is None else stop
        state = _StateLike(t)
        p = predict(state, self.grid, start, stop)
        total = p["survival"] + math.fsum(p["incidence"])
        return dict(start=start, stop=stop, survival=p["survival"],
                    incidence=list(p["incidence"]), mass=total, mass_error=total - 1.0)


class _StateLike:
    __slots__ = ("log_rates", "velocity", "step", "fingerprint")

    def __init__(self, t):
        self.log_rates = tuple(tuple(r) for r in t)
        self.velocity = tuple((0.0,) * len(r) for r in t)
        self.step = 0
        self.fingerprint = _model_id(self.log_rates, "")


def verify_support(problem, record, mass_tol=1e-9, rtol=1e-9):
    """Recheck a boundary record: same global version, box containment,
    loss eligibility, model-value reproduction, probability mass."""
    cert = problem.certify(record["support"])
    reproduced = abs(problem.stats.loss_total(record["support"]) - record["support_loss"]) <= rtol * max(1.0, abs(record["support_loss"]))
    prob = problem.probability_report(record["support"])
    return dict(
        version_match=cert["version"] == record["version"],
        model_match=cert["model"] == record["model"],
        inside_box=cert["inside_box"],
        eligible=cert["eligible"],
        residual=cert["residual"],
        tolerance=cert["tolerance"],
        value_reproduced=reproduced,
        support_value=record["support_value"],
        probability_mass_error=prob["mass_error"],
        probability_ok=abs(prob["mass_error"]) <= mass_tol,
        at_edge=cert["at_edge"],
    )
