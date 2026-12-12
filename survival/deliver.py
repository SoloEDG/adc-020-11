"""Delivery CLI: publish one observation version, answer joint queries.

Usage:
    python -m survival.deliver --source DIR --ends 1,2,4,8 --causes 3 \
        --box -5:2,-5:2,... --tol 1e-4 --terms "0/3:1+1,2-0.5" ...
"""
import argparse
import json
import math
import sys

from .bounds import Box, parse_query
from .query import Delivery
from .observations import Observation
from .suffstats import compute_shard, publish
from .timeline import Grid


def _load(rows_paths, causes):
    shards = []
    for path in rows_paths:
        rows = []
        with open(path, "rb") as f:
            for line in f.read().splitlines():
                if not line.strip():
                    continue
                rows.append(json.loads(line))
        shards.append(rows)
    return shards


def _box_from(text, bins, causes):
    if text is None:
        lo = [[-6.0] * causes for _ in range(bins)]
        hi = [[2.0] * causes for _ in range(bins)]
        return Box(tuple(map(tuple, lo)), tuple(map(tuple, hi)))
    lo = [[0.0] * causes for _ in range(bins)]
    hi = [[0.0] * causes for _ in range(bins)]
    for b, pair in enumerate(text.split(",")):
        a, z = pair.split(":")
        for c in range(causes):
            lo[b][c], hi[b][c] = float(a), float(z)
    return Box(tuple(map(tuple, lo)), tuple(map(tuple, hi)))


def _parse_terms(spec, causes):
    window, _, terms = spec.partition(":")
    start, stop = (float(x) for x in window.split("/"))
    out = []
    for term in terms.split(","):
        term = term.strip()
        out.append((start, stop, int(term[0]) - 1, float(term[1:])))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--source", action="append", required=True,
                   help="one NDJSON file per institution (repeat)")
    p.add_argument("--ends", default="1,2,4,8")
    p.add_argument("--causes", type=int, default=2)
    p.add_argument("--box")
    p.add_argument("--tol", type=float, required=True)
    p.add_argument("--gap", type=float, default=1e-6)
    p.add_argument("--terms", action="append", default=[],
                   help='e.g. "0/3:1+1,2-0.5" = window 0..3 cause 1 +1, cause 2 -0.5')
    p.add_argument("--verify", action="store_true")
    p.add_argument("--expect-version", default=None,
                   help="refuse to answer if the published revision differs")
    a = p.parse_args(argv)
    ends = tuple(float(x) for x in a.ends.split(","))
    grid = Grid(ends)
    files = _load(a.source, a.causes)
    shards = tuple(compute_shard(tuple(Observation.parse(r, a.causes) for r in raw), grid, a.causes)
                   for raw in files)
    stats = publish(shards)
    box = _box_from(a.box, len(ends), a.causes)
    queries = []
    for i, spec in enumerate(a.terms):
        queries.append(parse_query("q%d" % i, _parse_terms(spec, a.causes), grid, a.causes))
    if not queries:
        raise SystemExit("at least one --terms query required")
    out = Delivery(stats, grid, box, a.tol, queries, gap_tol=a.gap,
                   expect_version=a.expect_version)
    summary = out.summary()
    if a.verify:
        summary["verification"] = out.verify()
    print(json.dumps(summary, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
