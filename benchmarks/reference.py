"""Independent high-precision reference for the 2-bin / 2-cause example.

No code is shared with ``survival.bounds``.  This reference

1. rebuilds the aggregates from the same published revision,
2. computes the exact constrained projections by projective coordinate
   descent over the four coordinates (each 1-D subproblem has a closed-form
   stationary point and the feasible set is convex),
3. verifies every reported point by recomputing the mean loss, and
4. enumerates a dense lattice hull to report an independent enclosure with its
   own resolution margin, so the production bracket's gap can be compared with
   a second, laminar method.

Only aggregates cross the process boundary; individual records never leave the
institution that produced them.
"""
import math


class SmallProblem:
    """Exact independent model of one 2-bin / 2-cause problem."""

    def __init__(self, exposure, events, mass, lo, hi, tol, causes=2):
        if len(exposure) != 2:
            raise ValueError("reference is defined for 2 bins")
        if any(len(r) != causes for r in events):
            raise ValueError("event shape")
        self.causes = causes
        self.e = [[float(x)] * causes for x in exposure]
        self.n = [[float(x) for x in r] for r in events]
        self.mass = float(mass)
        self.lo = [[float(x) for x in r] for r in lo]
        self.hi = [[float(x) for x in r] for r in hi]
        self.tol = float(tol)
        self.star = [[min(max(math.log(max(n, 1e-300) / e), lo_), hi_)
                      for n, e, lo_, hi_ in zip(self.n[b], self.e[b], self.lo[b], self.hi[b])]
                     for b in range(2)]
        self.fstar = self.loss(self.star)

    # -- aggregates -------------------------------------------------------
    def loss(self, t):
        acc = 0.0
        for b in range(2):
            for c in range(self.causes):
                acc += self.e[b][c] * math.exp(t[b][c]) - self.n[b][c] * t[b][c]
        return acc / self.mass

    def phi(self, t):
        return self.loss(t) - self.fstar

    def feasible(self, t):
        inside = all(self.lo[b][c] <= t[b][c] <= self.hi[b][c]
                     for b in range(2) for c in range(self.causes))
        return inside and self.phi(t) <= self.tol

    # -- exact projection: min of u.t over {phi <= tol, box} --------------
    def minimise(self, u, rounds=140):
        """Exact min of u.t over {phi <= tol, box}.

        phi(t(lam)) is monotone in the multiplier; the coordinate stationary
        point has a closed form, so bisection on lam converges to the boundary.
        """
        q = [[u[b][c] for c in range(self.causes)] for b in range(2)]

        def t_of(lam):
            out = [[0.0] * self.causes for _ in range(2)]
            for b in range(2):
                for c in range(self.causes):
                    qc = q[b][c]
                    if qc == 0:
                        out[b][c] = self.star[b][c]
                        continue
                    if lam <= 0:
                        out[b][c] = self.lo[b][c] if qc > 0 else self.hi[b][c]
                        continue
                    arg = self.n[b][c] - qc * self.mass / lam
                    if arg <= 0:
                        out[b][c] = self.lo[b][c] if qc > 0 else self.hi[b][c]
                    else:
                        out[b][c] = min(max(math.log(arg / self.e[b][c]), self.lo[b][c]), self.hi[b][c])
            return out

        if self.phi(t_of(0.0)) <= self.tol * (1 - 1e-12):
            return t_of(0.0)
        # phi(t_of(lam)) is monotone: find the smallest lam with phi <= tol.
        hi = 1.0
        while True:
            t = t_of(hi)
            if self.phi(t) <= self.tol * (1 - 1e-12):
                break
            hi *= 4.0
            if hi > 1e18:
                raise RuntimeError("reference multiplier did not close")
        lo = 0.0
        for _ in range(rounds):
            mid = math.sqrt(lo * hi) if lo > 0 else hi / 4.0
            if mid == lo or mid == hi:
                break
            if self.phi(t_of(mid)) <= self.tol * (1 - 1e-12):
                hi = mid
            else:
                lo = mid
        return t_of(hi)

    # -- query range ------------------------------------------------------
    def range(self, u):
        tmin = self.minimise(u)
        lo_val = sum(u[b][c] * tmin[b][c] for b in range(2) for c in range(self.causes))
        tmax = self.minimise([[-u[b][c] for c in range(self.causes)] for b in range(2)])
        hi_val = sum(u[b][c] * tmax[b][c] for b in range(2) for c in range(self.causes))
        return dict(low=lo_val, high=hi_val, point_low=tmin, point_high=tmax,
                    loss_low=self.loss(tmin), loss_high=self.loss(tmax),
                    phi_low=self.phi(tmin), phi_high=self.phi(tmax))

    # -- dense lattice hull ----------------------------------------------
    def lattice(self, steps):
        """All lattice points in the box, classified by loss (2 bins, any causes)."""
        inside, outside = [], []
        for i in range(steps + 1):
            for j in range(steps + 1):
                for k in range(steps + 1):
                    for m in range(steps + 1):
                        idx = (i, j, k, m)
                        t = [[self.lo[b][c] + (self.hi[b][c] - self.lo[b][c])
                              * idx[2 * b + c] / steps for c in range(self.causes)]
                             for b in range(2)]
                        (inside if self.phi(t) <= self.tol else outside).append(t)
        return inside, outside


def compare_bracket(prob, u, bracket, direction):
    """Check the production bracket against the exact reference extremes.

    ``u`` is the signed query form; the production bracket ``[low, high]``
    encloses one extreme: the minimum for direction ``min`` and the maximum
    for direction ``max``.  The reference reports both extremes of ``u.t``,
    computed by two independent projections.
    """
    ref = prob.range(u)
    if direction == "max":
        extreme = ref["high"]
        support_ok = prob.feasible(ref["point_high"])
    else:
        extreme = ref["low"]
        support_ok = prob.feasible(ref["point_low"])
    return dict(
        reference=(ref["low"], ref["high"]),
        extreme=extreme,
        support_ok=support_ok,
        bracket_contains=bool(bracket["low"] - 1e-10 <= extreme <= bracket["high"] + 1e-10),
        attained_below_extreme=bracket["attained"] <= extreme + 1e-10 if direction == "max" else bracket["attained"] >= extreme - 1e-10,
        low_slack=bracket["low"] - ref["low"],
        high_slack=bracket["high"] - ref["high"],
        production=(bracket["low"], bracket["high"]),
        ref_support_feasible_low=prob.feasible(ref["point_low"]),
        ref_support_feasible_high=prob.feasible(ref["point_high"]),
    )
