"""Full-size, high-precision independent reference.

No code is imported from ``survival``.  Deliberately different from the
production bracket:

* all bins and causes are handled directly (no relaxation), so its bounds are
  on the same level set;
* the mean loss and every query value are evaluated in 50-digit ``decimal``
  arithmetic, independent of the production floating-point path;
* the multiplier root is found by 220 halvings per query tail, then the
  returned point is re-derived and re-verified at high precision;
* every support point is checked for box containment and level-set membership
  at high precision before it is reported.

It is therefore slower and heavier than the production solver by construction,
which is what the contract comparison needs.
"""
import decimal

decimal.getcontext().prec = 50
D = decimal.Decimal


class HighPrecisionReference:
    def __init__(self, exposure, events, mass, lo, hi, tol, causes):
        self.bins = len(exposure)
        self.causes = causes
        self.e = [[D(x)] * causes for x in exposure]
        self.n = [[D(x) for x in row] for row in events]
        self.mass = D(mass)
        self.lo = [[D(x) for x in row] for row in lo]
        self.hi = [[D(x) for x in row] for row in hi]
        self.tol = D(tol)
        self.star = self._box_optimum()
        self.fstar = self.loss(self.star)

    def _box_optimum(self):
        rows = []
        for b in range(self.bins):
            row = []
            for c in range(self.causes):
                n, e = self.n[b][c], self.e[b][c]
                if e <= 0:
                    row.append(self.lo[b][c])
                elif n <= 0:
                    row.append(self.lo[b][c])
                else:
                    row.append(min(max((n / e).ln(), self.lo[b][c]), self.hi[b][c]))
            rows.append(tuple(row))
        return tuple(rows)

    def loss(self, t):
        acc = D(0)
        for b in range(self.bins):
            for c in range(self.causes):
                acc += self.e[b][c] * t[b][c].exp() - self.n[b][c] * t[b][c]
        return acc / self.mass

    def phi(self, t):
        return self.loss(t) - self.fstar

    def feasible(self, t):
        inside = all(self.lo[b][c] <= t[b][c] <= self.hi[b][c]
                     for b in range(self.bins) for c in range(self.causes))
        return inside and self.phi(t) <= self.tol

    def _point(self, q, mu):
        out = []
        for b in range(self.bins):
            row = []
            for c in range(self.causes):
                qc = q[b][c]
                if qc == 0:
                    row.append(self.star[b][c])
                elif mu == 0:
                    row.append(self.lo[b][c] if qc > 0 else self.hi[b][c])
                else:
                    arg = self.n[b][c] - qc * self.mass / mu
                    if arg <= 0 or self.e[b][c] <= 0:
                        row.append(self.lo[b][c] if qc > 0 else self.hi[b][c])
                    else:
                        row.append(min(max((arg / self.e[b][c]).ln(),
                                           self.lo[b][c]), self.hi[b][c]))
            out.append(tuple(row))
        return tuple(out)

    def _value(self, q, t):
        return sum(q[b][c] * t[b][c] for b in range(self.bins) for c in range(self.causes))

    def _extreme(self, q, rounds=220):
        mu = D(1)
        for _ in range(400):
            if self.phi(self._point(q, mu)) <= self.tol:
                break
            mu *= D(4)
        else:
            raise RuntimeError("reference multiplier overflow")
        lo, hi = D(0), mu
        best = self._point(q, hi)
        best_val, best_phi = self._value(q, best), self.phi(best)
        for _ in range(rounds):
            mid = (lo + hi) / 2
            t = self._point(q, mid)
            ph = self.phi(t)
            if ph <= self.tol:
                hi = mid
                v = self._value(q, t)
                if v < best_val:
                    best, best_val, best_phi = t, v, ph
            else:
                lo = mid
        return best, best_val, best_phi

    def mass_report(self, t, start=0.0, stop=None):
        """High-precision survival and cumulative incidence of a point."""
        start = D(start)
        stop = D(self.bins) if stop is None else D(stop)
        survival = D(1)
        incidence = [D(0)] * self.causes
        left = D(0)
        for b in range(self.bins):
            right = D(b + 1)
            dt = max(D(0), min(stop, right) - max(start, left))
            left = right
            if dt <= 0:
                continue
            rates = [self.e[b][c] * D(0) + t[b][c].exp() for c in range(self.causes)]
            total = sum(rates, D(0))
            event_mass = survival * (D(1) - (-(total * dt)).exp())
            for c in range(self.causes):
                incidence[c] += event_mass * (rates[c] / total)
            survival *= (-(total * dt)).exp()
        total_mass = survival + sum(incidence, D(0))
        return dict(survival=survival, incidence=incidence, mass=total_mass,
                    error=total_mass - D(1))

    def range(self, u, rounds=220):
        q = tuple(tuple(D(x) for x in row) for row in u)
        tmin, vmin, phmin = self._extreme(q, rounds)
        qneg = tuple(tuple(-x for x in row) for row in q)
        tmax, _, phmax = self._extreme(qneg, rounds)
        vmax = self._value(q, tmax)
        return dict(low=vmin, high=vmax, point_low=tmin, point_high=tmax,
                    phi_low=phmin, phi_high=phmax,
                    feasible_low=self.feasible(tmin), feasible_high=self.feasible(tmax),
                    mass_low=self.mass_report(tmin), mass_high=self.mass_report(tmax),
                    loss_low=self.loss(tmin), loss_high=self.loss(tmax))


def reference_bounds(exposure, events, mass, lo, hi, tol, causes, queries,
                     rounds=220, digits=50):
    import decimal
    old = decimal.getcontext().prec
    decimal.getcontext().prec = int(digits)
    try:
        ref = HighPrecisionReference(exposure, events, mass, lo, hi, tol, causes)
        return {q.name: ref.range(q.weights, rounds) for q in queries}
    finally:
        decimal.getcontext().prec = old
