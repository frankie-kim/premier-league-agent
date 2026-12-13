"""Is a change more than a team's usual ups and downs? Answered by shuffling the matches."""
import random
from math import sqrt
from statistics import pstdev

SHUFFLES = 2000
MIN_SIDE = 3        # matches needed on each side of a split
LUCK_UNLIKELY = 10  # percent: at or below this, ordinary ups and downs are an unlikely explanation


def _strength(values: list[float], split: int) -> float:
    """Size of the change at a split, scaled so uneven splits compare fairly."""
    n, left = len(values), sum(values[:split])
    right = sum(values) - left
    return abs(right / (n - split) - left / split) * sqrt(split * (n - split) / n)


def check(metrics: dict[str, list[float]], split: int | None = None) -> dict[str, tuple[int, float]]:
    """For each metric: where its change is strongest (or the split given), and the percent of
    shuffled seasons that show a change at least this strong.

    Each shuffle takes its strongest change at ANY split in ANY of the metrics. The split and
    the metric are both picked after looking at the data, so comparing with only the one picked
    would make ordinary noise look unusual. Whole matches are shuffled, so metrics that move
    together still do."""
    n = len(next(iter(metrics.values())))
    splits = range(MIN_SIDE, n - MIN_SIDE + 1)
    if not splits or (split is not None and split not in splits):
        raise ValueError(f"Need at least {MIN_SIDE} matches on each side of the split.")
    # Divide by the spread, so goals and points can be compared on one scale
    scaled = {}
    for name, values in metrics.items():
        spread = pstdev(values) or 1
        scaled[name] = [v / spread for v in values]
    found = {name: split or max(splits, key=lambda k: _strength(values, k))
             for name, values in scaled.items()}
    seen = {name: _strength(values, found[name]) for name, values in scaled.items()}
    hits, rng, order = dict.fromkeys(metrics, 0), random.Random(0), list(range(n))
    for _ in range(SHUFFLES):
        rng.shuffle(order)
        strongest = 0.0
        for values in scaled.values():
            shuffled = [values[i] for i in order]
            strongest = max(strongest, max(_strength(shuffled, k) for k in splits))
        for name in hits:
            hits[name] += strongest >= seen[name] - 1e-9
    return {name: (found[name], round(100 * hits[name] / SHUFFLES, 1)) for name in metrics}
