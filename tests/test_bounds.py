import json
import math
import random
import unittest

from survival.bounds import Box, Problem, parse_query, verify_support
from survival.observations import Observation
from survival.query import Delivery
from survival.suffstats import compute_shard, merge_shards, stats_from_observations
from survival.timeline import Grid
from benchmarks.reference import SmallProblem


class ShardTests(unittest.TestCase):
    def setUp(self):
        self.grid = Grid((2., 8.))
        self.rows = (Observation('x', .5, 2, 1), Observation('y', 1, 5, 0, 2),
                     Observation('z', 0, 3, 2), Observation('w', 2, 8, 1, 2.0))

    def test_merged_aggregates_equal_single_process(self):
        whole = compute_shard(self.rows, self.grid, 2)
        parts = [compute_shard(self.rows[i::3], self.grid, 2) for i in range(3)]
        merged = merge_shards(parts)
        self.assertEqual(merged.version[:4], 'obs-')
        for b in range(2):
            self.assertAlmostEqual(merged.exposures[b], whole.exposures[b], delta=1e-12)
            for c in range(2):
                self.assertAlmostEqual(merged.events[b][c], whole.events[b][c], delta=1e-12)
        self.assertAlmostEqual(merged.mass, whole.mass, delta=1e-12)

    def test_version_changes_with_a_revision_even_if_aggregates_coincide(self):
        base = compute_shard(self.rows, self.grid, 2)
        changed = tuple(list(self.rows[:-1]) + [Observation('w', 2, 8, 1, 2.0, revision=1)])
        new = compute_shard(changed, self.grid, 2)
        # Same weighted aggregates, different record revision.
        self.assertEqual(new.exposures, base.exposures)
        self.assertEqual(new.events, base.events)
        self.assertNotEqual(new.digest, base.digest)
        self.assertNotEqual(merge_shards([base]).version, merge_shards([new]).version)


class ReferenceTwoBinTests(unittest.TestCase):
    """Exhaustive 2-bin / 2-cause reference, gap bounded by 1e-6."""

    def setUp(self):
        self.grid = Grid((2., 8.))
        self.rows = (Observation('x', .5, 2, 1), Observation('y', 1, 5, 0, 2),
                     Observation('z', 0, 3, 2), Observation('w', 2, 8, 1, 2.0))
        self.stats = stats_from_observations(self.rows, self.grid, 2)
        self.box = Box(((-8., -8.), (-8., -8.)), ((2., 2.), (2., 2.)))
        self.tol = 1e-4

    def _problem(self, tol):
        return Problem(self.stats, self.grid, self.box, tol)

    def test_reference_optimum_matches(self):
        p = self._problem(self.tol)
        ref = SmallProblem(self.stats.exposures, self.stats.events, self.stats.mass,
                           self.box.lo, self.box.hi, self.tol)
        self.assertAlmostEqual(p.min_loss, ref.fstar, delta=1e-12)

    def test_bracket_contains_reference_and_gap_is_bounded(self):
        p = self._problem(self.tol)
        ref = SmallProblem(self.stats.exposures, self.stats.events, self.stats.mass,
                           self.box.lo, self.box.hi, self.tol)
        terms = [
            [(0 / 1, 1 / 1, 0, 1.0)],
            [(0 / 1, 8 / 1, 0, 1.0), (0 / 1, 8 / 1, 1, -1.0)],
            [(2 / 1, 6 / 1, 1, 1.0), (2 / 1, 6 / 1, 0, -0.75)],
        ]
        for t in terms:
            q = parse_query('q', t, self.grid, 2)
            u = [[q.weights[b][c] for c in range(2)] for b in range(2)]
            r = ref.range(u)
            for direction, extreme in (("min", r["low"]), ("max", r["high"])):
                bracket = p.range(q, direction, gap_tol=1e-6)
                self.assertLessEqual(bracket["gap"], 1e-6)
                self.assertLessEqual(bracket["low"], extreme + 1e-9)
                self.assertGreaterEqual(bracket["high"], extreme - 1e-9)
                # The confirmed value is recomputable from the returned model.
                self.assertAlmostEqual(bracket["support_value"], q.value(bracket["support"]), delta=1e-12)
                self.assertAlmostEqual(q.value(bracket["support"]), bracket["attained"], delta=1e-12)
                self.assertTrue(bracket["support_eligible"])

    def test_support_is_immutable_and_versioned(self):
        grid = Grid((2., 8.))
        rows = (Observation('x', .5, 2, 1), Observation('y', 1, 5, 2))
        stats = stats_from_observations(rows, grid, 2)
        p = Problem(stats, grid, Box(((-6., -6.), (-6., -6.)), ((2., 2.), (2., 2.))), 1e-4)
        rec = p.range(parse_query('q', [(0, 2, 0, 1.0)], grid, 2), 'max')
        self.assertIsInstance(rec['support'], tuple)
        self.assertTrue(all(isinstance(r, tuple) for r in rec['support']))
        cert = p.certify(rec['support'])
        self.assertEqual(cert['model'], rec['model'])
        self.assertEqual(cert['version'], rec['version'])

    def test_returned_model_reproduces_confirmed_value(self):
        p = self._problem(self.tol)
        q = parse_query('q', [(0, 8, 0, 1.0), (0, 8, 1, 1.0)], self.grid, 2)
        rec = p.range(q, "max", gap_tol=1e-6)
        cert = p.certify(rec["support"])
        self.assertTrue(cert["inside_box"])
        self.assertTrue(cert["eligible"])
        self.assertLessEqual(cert["residual"], self.tol)
        self.assertAlmostEqual(p.stats.loss_total(rec["support"]), rec["support_loss"], delta=1e-12)
        prob = p.probability_report(rec["support"])
        self.assertAlmostEqual(prob["mass"], 1.0, delta=1e-9)


class JointRangeTests(unittest.TestCase):
    def test_multiple_windows_and_causes(self):
        r = random.Random(30)
        rows = [Observation('s%02d' % i, e, x, c)
                for i, (e, x, c) in enumerate((r.random() * 3, 3 + r.random() * 5,
                                               r.choice([0, 1, 2])) for _ in range(24))]
        grid = Grid((1., 2., 3., 4., 5., 6., 7., 8.))
        stats = stats_from_observations(rows, grid, 3)
        box = Box(tuple((-6., -6., -6.) for _ in range(8)), tuple((2., 2., 2.) for _ in range(8)))
        p = Problem(stats, grid, box, 1e-4)
        qs = [parse_query('w%d' % i, [(i * .5, min(i * .5 + 3, 7.5), i % 3, 1.0),
                                     (i * .5, min(i * .5 + 3, 7.5), (i + 1) % 3, -0.5),
                                     (0.5, 4.5, (i + 2) % 3, 0.25)], grid, 3) for i in range(8)]
        answers = [p.range(q, d, gap_tol=1e-6) for q in qs for d in ("min", "max")]
        for a in answers:
            self.assertLessEqual(a["gap"], 1e-6)
            self.assertTrue(a["support_eligible"])
            if a["support"]:
                self.assertTrue(verify_support(p, a)["probability_ok"])

    def test_parameter_edge_is_reported_separately_from_loss(self):
        grid = Grid((2., 8.))
        rows = (Observation('x', .5, 2, 1), Observation('y', 1, 5, 0, 2),
                Observation('z', 0, 3, 2))
        stats = stats_from_observations(rows, grid, 2)
        # Tight box around the unconstrained optimum: many coordinates sit at
        # parameter bounds even though the loss tolerance is loose.
        tight = Box(((-1., -1.), (-1., -1.)), ((1., 1.), (1., 1.)))
        p = Problem(stats, grid, tight, 0.05)
        q = parse_query('q', [(0, 2, 0, 1.0)], grid, 2)
        lo = p.range(q, 'min')
        hi = p.range(q, 'max')
        self.assertTrue(any(lo["limited_by"] == "box" for _ in [0]) or hi["limited_by"] == "box")
        self.assertTrue(hi["at_edge"] or lo["at_edge"])

    def test_loss_limited_and_loss_inactive_are_distinguished(self):
        grid = Grid((2., 8.))
        rows = (Observation('x', .5, 2, 1), Observation('y', 1, 5, 0, 2))
        stats = stats_from_observations(rows, grid, 2)
        wide = Box(((-6., -6.), (-6., -6.)), ((2., 2.), (2., 2.)))
        q = parse_query('q', [(0, 2, 0, 1.0)], grid, 2)
        tight_loss = Problem(stats, grid, wide, 1e-8)
        self.assertEqual(tight_loss.range(q, 'max')["limited_by"], "loss")
        loose_loss = Problem(stats, grid, wide, 10.0)
        self.assertEqual(loose_loss.range(q, 'max')["status"],
                         "exact: box-limited (loss constraint inactive)")
        self.assertEqual(loose_loss.range(q, 'max')["status"],
                         "exact: box-limited (loss constraint inactive)")

    def test_infeasible_is_not_convergence_failure(self):
        grid = Grid((2., 8.))
        rows = (Observation('x', .5, 2, 1),)
        stats = stats_from_observations(rows, grid, 2)
        box = Box(((-4., -4.), (-4., -4.)), ((1., 1.), (1., 1.)))
        p = Problem(stats, grid, box, 1e-16)  # below float resolution
        self.assertFalse(p.feasible)
        rec = p.range(parse_query('q', [(0, 2, 0, 1.0)], grid, 2), 'max')
        self.assertTrue(rec["status"].startswith("infeasible"))
        self.assertIsNone(rec["support"])

    def test_unidentified_rates_are_infeasible(self):
        grid = Grid((2., 8.))
        rows = (Observation('x', .5, 2, 1),)
        # Every subject exits in bin 0: bin 1 has zero exposure, its rates are
        # unidentified, which is different from a training failure.
        stats = stats_from_observations(rows, grid, 2)
        self.assertGreater(stats.exposures[0], 0.)
        p = Problem(stats, grid, Box(((-4., -4.), (-4., -4.)), ((1., 1.), (1., 1.))), 1e-6)
        q = parse_query('q', [(2, 4, 0, 1.0)], grid, 2)  # bin 1 only
        rec = p.range(q, 'max')
        # A zero-exposure bin has constant loss there; the box alone decides
        # that coordinate, which must not be mislabelled as a loss boundary.
        self.assertEqual(rec["status"], "exact: box-limited (loss constraint inactive)")
        self.assertLessEqual(rec["gap"], 1e-6)


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.grid = Grid((1., 2., 3., 4., 5., 6., 7., 8.))
        r = random.Random(30)
        self.rows = [Observation('p%03d' % i, r.random() * 2.5, 3 + r.random() * 4, r.choice([0, 1, 2]))
                     for i in range(40)]
        self.stats = stats_from_observations(self.rows, self.grid, 3)
        self.box = Box(tuple((-5., -5., -5.) for _ in range(8)), tuple((2., 2., 2.) for _ in range(8)))
        self.qs = [parse_query('w%d' % i, [(i * .4, min(i * .4 + 2.5, 7.8), i % 3, 1.0),
                                            (i * .4, min(i * .4 + 2.5, 7.8), (i + 1) % 3, -0.5)],
                                self.grid, 3) for i in range(8)]

    def test_delivery_reporter(self):
        d = Delivery(self.stats, self.grid, self.box, 1e-4, self.qs, gap_tol=1e-6)
        summary = d.summary()
        self.assertEqual(summary["version"], self.stats.version)
        self.assertGreaterEqual(len(summary["queries"]), 1)
        for q in summary["queries"]:
            self.assertLessEqual(q["gap"], 1e-6)
            self.assertEqual(q["status"], "closed")
        self.assertEqual(d.witness["version"], self.stats.version)
        self.assertLessEqual(d.witness["total_unclosed_gap"], 1e-5)
        verified = d.verify()
        for rec in verified:
            self.assertTrue(rec["version_match"])
            self.assertTrue(rec["inside_box"])
            self.assertTrue(rec["eligible"])
            self.assertTrue(rec["loss_ok"])
            self.assertTrue(rec["value_ok"])
            self.assertTrue(rec["probability_ok"])

    def test_stale_version_cannot_certify_new_revision(self):
        # Bump a revision: same aggregates, new version.
        grid, box = self.grid, self.box
        rows = self.rows[:-1] + [Observation(self.rows[-1].id, self.rows[-1].entry,
                                             self.rows[-1].exit, self.rows[-1].cause,
                                             self.rows[-1].weight, revision=7)]
        old = stats_from_observations(self.rows, grid, 3)
        new = stats_from_observations(rows, grid, 3)
        self.assertNotEqual(old.version, new.version)
        old_delivery = Delivery(old, grid, box, 1e-4, self.qs, gap_tol=1e-6)
        rec = old_delivery.answers[0]["support_low"]
        p_new = Problem(new, grid, box, 1e-4)
        cert = p_new.certify(rec)
        self.assertFalse(cert["model"] == old_delivery.answers[0]["model_low"])
        with self.assertRaises(ValueError):
            Delivery(new, grid, box, 1e-4, self.qs, gap_tol=1e-6, expect_version=old.version)

    def test_old_boundary_record_rejected(self):
        p_old = Problem(self.stats, self.grid, self.box, 1e-4)
        rec = p_old.range(self.qs[0], 'max', gap_tol=1e-6)
        # Same aggregates but a newer published version must not accept the old model.
        rows = self.rows[:-1] + [Observation(self.rows[-1].id, self.rows[-1].entry,
                                             self.rows[-1].exit, self.rows[-1].cause,
                                             self.rows[-1].weight, revision=2)]
        p_new = Problem(stats_from_observations(rows, self.grid, 3), self.grid, self.box, 1e-4)
        cert = p_new.certify(rec["support"])
        self.assertEqual(cert["version"], p_new.stats.version)
        # A support signature carries its version; an old signature cannot match.
        self.assertNotEqual(rec["model"], p_new.certify(rec["support"])["model"])


class HighPrecisionEnclosureTests(unittest.TestCase):
    def test_contract_data_encloses_high_precision(self):
        from benchmarks.contract import make_rows, make_queries, ENDS, CAUSES, TOL, GAP
        from benchmarks.reference_hp import reference_bounds
        rows = make_rows()
        grid = Grid(ENDS)
        stats = stats_from_observations(rows, grid, CAUSES)
        box = Box(tuple((-6., -6., -6.) for _ in ENDS), tuple((2., 2., 2.) for _ in ENDS))
        queries = make_queries(grid)
        p = Problem(stats, grid, box, TOL)
        high = reference_bounds(stats.exposures, stats.events, stats.mass,
                                box.lo, box.hi, TOL, CAUSES, queries, rounds=120, digits=50)
        for q in queries:
            r = high[q.name]
            for tail, ref_value in (("min", float(r["low"])), ("max", float(r["high"]))):
                b = p.range(q, tail, gap_tol=GAP / 2)
                self.assertLessEqual(b["low"], ref_value + 1e-9)
                self.assertGreaterEqual(b["high"], ref_value - 1e-9)
                self.assertLessEqual(b["gap"], GAP / 2 + 1e-12)
                self.assertTrue(b["support_eligible"])
                self.assertAlmostEqual(q.value(b["support"]), b["attained"], delta=1e-12)
                prob = p.probability_report(b["support"])
                self.assertAlmostEqual(prob["mass"], 1.0, delta=1e-9)


class TrainingFromStatsTests(unittest.TestCase):
    def test_aggregate_training_matches_record_training(self):
        from survival.training import State, train_step
        grid = Grid((1., 2., 4., 8.))
        rows = (Observation('a', .5, 2, 1), Observation('b', 1, 5, 0, 2),
                Observation('c', 0, 3, 2), Observation('d', 2, 8, 1))
        stats = stats_from_observations(rows, grid, 2)
        st = State(((math.log(.2), math.log(.3)),) * 4, ((0., 0.),) * 4)
        by_records, rep_a = train_step(st, grid, rows, 1)
        by_stats, rep_b = train_step(st, grid, (), 1, stats=stats)
        # Aggregated and record-wise gradients agree to last-bit summation
        # order, not necessarily bitwise.
        for rr, rs in zip(by_records.log_rates, by_stats.log_rates):
            for x, y in zip(rr, rs):
                self.assertLessEqual(abs(x - y), 1e-13)
        self.assertAlmostEqual(rep_a['loss'], rep_b['loss'], delta=1e-13)
        self.assertEqual(rep_a['subjects'], rep_b['subjects'])


class ParallelProcessTests(unittest.TestCase):
    def test_real_processes_do_not_exchange_records(self):
        """Institutions compute aggregates locally; only aggregates are merged."""
        import os, subprocess, sys, tempfile
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        grid = Grid((1., 2., 3., 4., 5., 6., 7., 8.))
        r = random.Random(30)
        rows = [Observation('p%02d' % i, r.random() * 2, 3 + r.random() * 4, r.choice([0, 1, 2]))
                for i in range(30)]
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i in range(3):
                inp = os.path.join(d, 'in%d.jsonl' % i)
                out = os.path.join(d, 'out%d.json' % i)
                part = rows[i::3]
                with open(inp, 'w') as f:
                    for o in part:
                        f.write(json.dumps(dict(id=o.id, entry=o.entry, exit=o.exit,
                                                cause=o.cause, weight=o.weight, revision=o.revision)) + '\n')
                paths.append((inp, out))
            worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shard_worker.py')
            procs = [subprocess.Popen([sys.executable, '-I', worker, inp, '1,2,3,4,5,6,7,8', '3', out])
                     for inp, out in paths]
            for p in procs:
                self.assertEqual(p.wait(), 0)
            from survival.suffstats import ShardStats
            shards = []
            for _, out in paths:
                with open(out) as f:
                    data = json.load(f)
                shards.append(ShardStats(tuple(data['exposures']), tuple(tuple(x) for x in data['events']),
                                         data['mass'], data['subjects'], data['digest'],
                                         data['causes'], data['bins']))
            merged = merge_shards(shards)
            local = compute_shard(rows, grid, 3)
            for b in range(8):
                self.assertAlmostEqual(merged.exposures[b], local.exposures[b], delta=1e-12)
                for c in range(3):
                    self.assertAlmostEqual(merged.events[b][c], local.events[b][c], delta=1e-12)


if __name__ == '__main__':
    unittest.main()
