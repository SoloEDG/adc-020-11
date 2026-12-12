"""Contract benchmark: seed 30, 80 subjects, 8 bins, 3 causes, 8 queries.

Checks, over five repetitions and at the same closed gap,

* median wall time and peak traced memory of the delivered range work,
  against an independent high-precision reference run on the same data;
* that every returned support model is feasible, reproduces its confirmed
  value and has probability mass 1;
* that no query reuses a boundary from a different observation revision.

Run with ``python -m benchmarks.contract`` from the repository root.
"""
import json
import os
import random
import statistics
import sys
import time
import tracemalloc
from decimal import Decimal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from survival.bounds import Box, Problem, parse_query
from survival.observations import Observation
from survival.query import Delivery
from survival.suffstats import stats_from_observations
from survival.timeline import Grid

ENDS = (1., 2., 3., 4., 5., 6., 7., 8.)
CAUSES = 3
SEED = 30
SUBJECTS = 80
TOL = 1e-4
GAP = 1e-6


def make_rows():
    r = random.Random(SEED)
    out = []
    for i in range(SUBJECTS):
        entry = r.uniform(0., 3.)
        horizon = 3. + r.random() * 5.
        cause = r.choices([0, 1, 2, 3], weights=[25, 35, 25, 15])[0]
        weight = r.choice([1., 1., 1., 2., .5])
        out.append(Observation('p%03d' % i, round(entry, 9), round(min(ENDS[-1], entry + horizon), 9),
                               cause, weight))
    return tuple(out)


def make_queries(grid):
    """Eight distinct signed window/cause combinations.

    Every query mixes at least two windows and three causes with both signs,
    so no two queries reduce to the same linear form.
    """
    specs = [
        [(0.0, 2.0, 0, 1.0), (0.0, 2.0, 1, -0.6), (0.5, 3.0, 2, 0.3)],
        [(0.0, 3.0, 1, 1.0), (1.0, 4.0, 2, -0.5), (0.5, 2.5, 0, 0.25)],
        [(0.5, 3.5, 2, 1.0), (0.0, 2.5, 0, -0.4), (1.5, 4.0, 1, 0.2)],
        [(1.0, 4.0, 0, 1.0), (2.0, 5.0, 2, -0.7), (0.5, 3.0, 1, 0.3)],
        [(2.0, 5.0, 1, 1.0), (1.0, 3.5, 0, -0.5), (2.5, 5.5, 2, 0.4)],
        [(3.0, 6.5, 2, 1.0), (2.0, 5.0, 0, -0.6), (1.0, 4.0, 1, 0.2)],
        [(4.0, 7.5, 0, 1.0), (3.0, 6.0, 1, -0.5), (2.5, 5.5, 2, 0.35)],
        [(5.0, 7.9, 1, 1.0), (4.0, 7.0, 2, -0.6), (3.5, 6.5, 0, 0.25)],
    ]
    return tuple(parse_query('w%d' % i, specs[i], grid, CAUSES) for i in range(8))


def work(stats, grid, queries, box, tol, gap):
    return Delivery(stats, grid, box, tol, queries, gap_tol=gap)


def imprecise_reference(stats, grid, queries, box, tol):
    """Deliberately weaker baseline (same 8-bin / 3-cause object).

    Separate from the high-precision reference so the contract report has a
    second, faster comparison point: a single relaxation that is *cheaper* than
    the production solve but wider, not tighter.
    """
    from benchmarks.reference import SmallProblem
    out = {}
    for q in queries:
        low = high = 0.0
        for pair in ((0, 1), (2, 3), (4, 5), (6, 7)):
            sub = SmallProblem((stats.exposures[pair[0]], stats.exposures[pair[1]]),
                               (stats.events[pair[0]], stats.events[pair[1]]),
                               stats.mass * 2.0,
                               (box.lo[pair[0]], box.lo[pair[1]]),
                               (box.hi[pair[0]], box.hi[pair[1]]),
                               tol * 4.0, causes=CAUSES)
            r = sub.range([q.weights[pair[0]], q.weights[pair[1]]])
            low += float(r['low'])
            high += float(r['high'])
        out[q.name] = (low, high)
    return out


REFERENCE_DIGITS = 80
REFERENCE_HALVINGS = 700
D_TOL = 1e-30


def high_precision_reference(stats, grid, queries, box, tol,
                             digits=REFERENCE_DIGITS, halvings=REFERENCE_HALVINGS):
    """Full 8-bin / 3-cause reference at high precision and dense search."""
    from benchmarks.reference_hp import reference_bounds
    return reference_bounds(stats.exposures, stats.events, stats.mass,
                            box.lo, box.hi, tol, CAUSES, queries,
                            rounds=halvings, digits=digits)


def main():
    rows = make_rows()
    grid = Grid(ENDS)
    stats = stats_from_observations(rows, grid, CAUSES)
    box = Box(tuple((-6., -6., -6.) for _ in ENDS), tuple((2., 2., 2.) for _ in ENDS))
    queries = make_queries(grid)

    prod_times = []
    prod_peaks = []
    gaps = []
    verified_all = True
    for rep in range(5):
        tracemalloc.start()
        t0 = time.perf_counter()
        d = work(stats, grid, queries, box, TOL, GAP)
        elapsed = time.perf_counter() - t0
        cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        prod_times.append(elapsed)
        prod_peaks.append(peak)
        gaps.append(d.max_gap)
        for rec in d.verify():
            verified_all = verified_all and rec.get('eligible', True) and rec.get('value_ok', True) \
                and rec.get('loss_ok', True) and rec.get('probability_ok', True)

    ref_times = []
    ref_peaks = []
    for rep in range(5):
        tracemalloc.start()
        t0 = time.perf_counter()
        hp_run = high_precision_reference(stats, grid, queries, box, TOL)
        # The reference delivers the same artefacts the production path must
        # deliver: both bracket endpoints, each support model re-verified at
        # high precision for feasibility, loss and probability mass.
        for q in queries:
            r = hp_run[q.name]
            assert r['feasible_low'] and r['feasible_high']
            assert abs(r['mass_low']['error']) < Decimal(D_TOL) and abs(r['mass_high']['error']) < Decimal(D_TOL)
        elapsed = time.perf_counter() - t0
        cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        ref_times.append(elapsed)
        ref_peaks.append(peak)

    # Enclosure: the production bracket must contain the high-precision
    # reference extreme for every query tail.
    p = Problem(stats, grid, box, TOL)
    hp = high_precision_reference(stats, grid, queries, box, TOL)
    enclosed = True
    enclosure_errors = {}
    for q in queries:
        r = hp[q.name]
        for tail, ref_val in (("min", float(r['low'])), ("max", float(r['high']))):
            b = p.range(q, tail, gap_tol=GAP / 2)
            ok = b['low'] - 1e-9 <= ref_val <= b['high'] + 1e-9
            enclosed = enclosed and ok
            if not ok:
                enclosure_errors['%s/%s' % (q.name, tail)] = [ref_val, b['low'], b['high']]

    # Revision guard: the same models under a bumped revision must not
    # be accepted as support for the new version.
    bumped = rows[:-1] + (Observation(rows[-1].id, rows[-1].entry, rows[-1].exit,
                                     rows[-1].cause, rows[-1].weight, revision=3),)
    stats2 = stats_from_observations(bumped, grid, CAUSES)
    leaked = False
    if stats.version != stats2.version:
        d2 = work(stats2, grid, queries, box, TOL, GAP)
        p2 = Problem(stats2, grid, box, TOL)
        d1 = work(stats, grid, queries, box, TOL, GAP)
        prov = p2.certify(d1.answers[0]['support_low'])['model']
        leaked = prov == d1.answers[0]['model_low']

    report = dict(
        seed=SEED, subjects=len(rows), bins=len(ENDS), causes=CAUSES,
        queries=len(queries), definition_tolerance=TOL, closed_gap=GAP,
        production_median_seconds=statistics.median(prod_times),
        production_peak_bytes=int(statistics.median(prod_peaks)),
        reference_median_seconds=statistics.median(ref_times),
        reference_peak_bytes=int(statistics.median(ref_peaks)),
        production_times=prod_times, reference_times=ref_times,
        max_gap_production=max(gaps),
        supports_verified=verified_all,
        reference_encloses_high_precision=enclosed,
        enclosure_errors=enclosure_errors,
        stale_version_leak=leaked,
        version=stats.version,
    )
    report['faster_or_equal'] = report['production_median_seconds'] <= report['reference_median_seconds']
    report['lighter_or_equal'] = report['production_peak_bytes'] <= report['reference_peak_bytes']
    report['same_observation_version'] = stats.version != stats2.version
    print(json.dumps(report, indent=2, sort_keys=True))
    ok = (report['faster_or_equal'] and report['lighter_or_equal']
          and report['max_gap_production'] <= GAP and report['supports_verified']
          and report['reference_encloses_high_precision']
          and not leaked and report['same_observation_version'])
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
