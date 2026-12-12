"""Institution-side worker: returns only merged sufficient statistics."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from survival.observations import Observation
from survival.suffstats import compute_shard
from survival.timeline import Grid


def main(argv):
    inp, ends, causes, out = argv[1], argv[2], int(argv[3]), argv[4]
    with open(inp, 'rb') as f:
        raw = f.read()
    rows = []
    for line in raw.splitlines():
        if line.strip():
            rows.append(json.loads(line))
    rows = [Observation.parse(r, causes) for r in rows]
    shard = compute_shard(rows, Grid(tuple(float(x) for x in ends.split(','))), causes)
    with open(out, 'w') as f:
        json.dump(shard.as_dict(), f)
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
