"""Global sufficient statistics for the piecewise-exponential competing-risk loss.

The loss is separable over (bin, cause): for a model with log-rates ``theta``

    L(theta) = sum_{b,c} (E_b * exp(theta[b][c]) - n[b][c] * theta[b][c])

where ``E_b`` is the total weighted exposure accumulated in bin ``b`` and
``n[b][c]`` is the total weighted number of events of cause ``c`` in bin ``b``.
Nothing else about the individual records is needed to evaluate the loss or a
loss-eligibility predicate, so institutions can keep their raw records local
and exchange only these aggregates plus a content digest.
"""
import hashlib
import math
from dataclasses import dataclass

from .timeline import Grid


def _hex(x):
    return float(x).hex()


@dataclass(frozen=True)
class ShardStats:
    """Aggregates computed inside one institution process; no raw records leave it."""

    exposures: tuple
    events: tuple
    mass: float
    subjects: int
    digest: str
    causes: int
    bins: int

    def as_dict(self):
        return dict(
            exposures=list(self.exposures),
            events=[list(r) for r in self.events],
            mass=self.mass,
            subjects=self.subjects,
            digest=self.digest,
            causes=self.causes,
            bins=self.bins,
        )


@dataclass(frozen=True)
class GlobalStats:
    exposures: tuple
    events: tuple
    mass: float
    subjects: int
    causes: int
    bins: int
    shard_digests: tuple
    version: str

    def loss_total(self, log_rates):
        j, k = self.bins, self.causes
        if len(log_rates) != j or any(len(row) != k for row in log_rates):
            raise ValueError("rate shape")
        acc = []
        for b in range(j):
            row = log_rates[b]
            acc.append(self.exposures[b] * math.fsum(math.exp(x) for x in row))
            for c in range(k):
                acc.append(-self.events[b][c] * row[c])
        return math.fsum(acc)

    def loss_mean(self, log_rates):
        if self.mass <= 0:
            raise ValueError("empty cohort")
        return self.loss_total(log_rates) / self.mass


def compute_shard(observations, grid, causes):
    """Compute aggregates from records that stay inside the calling institution."""
    if len(grid.ends) < 1 or causes < 1:
        raise ValueError("grid/causes")
    compiled = grid.compile(observations)
    exposures = []
    for b in range(len(grid.ends)):
        exposures.append(
            math.fsum(o.weight * dt[b] for o, dt, _ in compiled)
        )
    events = []
    for b in range(len(grid.ends)):
        events.append(
            [
                math.fsum(
                    o.weight for o, _, eb in compiled if eb == b and o.cause == c + 1
                )
                for c in range(causes)
            ]
        )
    mass = math.fsum(o.weight for o, _, _ in compiled)
    if mass <= 0:
        raise ValueError("empty shard")
    canonical = "\n".join(
        "%s|%s|%s|%d|%s|%d" % (o.id, _hex(o.entry), _hex(o.exit), o.cause, _hex(o.weight), o.revision)
        for o, _, _ in sorted(compiled, key=lambda item: item[0].id)
    ).encode("utf-8")
    # Include the full record content, not only the aggregates: a revised exit or
    # cause must invalidate level sets even if E_b and n[b][c] happen to coincide.
    digest = hashlib.sha256(canonical).hexdigest()
    return ShardStats(
        tuple(exposures), tuple(tuple(r) for r in events), mass, len(compiled), digest, causes, len(grid.ends)
    )


def merge_shards(shards):
    """Combine institution aggregates into one versioned global observation."""
    shards = tuple(shards)
    if not shards:
        raise ValueError("no shards")
    j, k = shards[0].bins, shards[0].causes
    for s in shards:
        if (s.bins, s.causes) != (j, k):
            raise ValueError("shard/grid shape")
    exposures = tuple(
        math.fsum(s.exposures[b] for s in shards) for b in range(j)
    )
    events = tuple(
        tuple(math.fsum(s.events[b][c] for s in shards) for c in range(k)) for b in range(j)
    )
    mass = math.fsum(s.mass for s in shards)
    subjects = sum(s.subjects for s in shards)
    if mass <= 0:
        raise ValueError("empty global cohort")
    # Digest order is the institution order, which the caller fixes; a revision
    # anywhere changes the combined version even when aggregate floats coincide.
    combined = hashlib.sha256(
        ("|".join(s.digest for s in shards) + "|%d|%d" % (j, k)).encode()
    ).hexdigest()
    version = "obs-" + combined[:32]
    return GlobalStats(exposures, events, mass, subjects, k, j, tuple(s.digest for s in shards), version)


def stats_from_observations(observations, grid, causes):
    """Single-process convenience path; same aggregates as the merged path."""
    return merge_shards((compute_shard(observations, grid, causes),))


def publish(shards):
    """Merge institutional shards and publish the immutable global version."""
    return merge_shards(tuple(shards))
