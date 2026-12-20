"""Exact upper bounds for weighted rectangles on finite product grids."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import prod
from typing import Iterable, Sequence

__all__ = ["Head", "Tail", "ScoreBand", "UpperBound", "evaluate"]

Scalar = int | Fraction
_ZERO = Fraction(0)


@dataclass(frozen=True, slots=True)
class Head:
    """Nonnegative weight and per-axis widths measured among surviving points."""

    weight: Scalar
    widths: Sequence[int]


@dataclass(frozen=True, slots=True)
class Tail:
    """Support axes and a nonnegative upper bound on its full-grid mean."""

    support: Sequence[int]
    cap: Scalar


@dataclass(frozen=True, slots=True)
class ScoreBand:
    """One aligned score and its multiplicity among surviving points."""

    score: Fraction
    points: int


@dataclass(frozen=True, slots=True)
class UpperBound:
    """Exact components of an upper bound, with full-grid normalization."""

    grid_points: int
    surviving_points: int
    selector_mass: Fraction
    baseline_mass: Fraction
    aligned_head_mass: Fraction
    discounted_tail_mass: Fraction
    score_bands: tuple[ScoreBand, ...]

    @property
    def upper_bound(self) -> Fraction:
        """Baseline plus the aligned head estimate and discounted tails."""
        return self.baseline_mass + self.aligned_head_mass + self.discounted_tail_mass


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def _nonnegative(value: Scalar, name: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError(f"{name} must be an int or Fraction")
    value = Fraction(value)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _axis_masks(size: int, widths: Iterable[int], start: int) -> dict[int, int]:
    """Each endpoint clears bits of rectangles ending there."""
    endpoints: dict[int, int] = {size: 0}
    for j, width in enumerate(widths):
        endpoints[width] = endpoints.get(width, 0) | (1 << j)
    masks: dict[int, int] = {}
    low = 0
    active = start
    for high, stop in sorted(endpoints.items()):
        if high > low:
            masks[active] = high - low
        active &= ~stop
        low = high
    return masks


def _score_bands(live: tuple[int, ...], heads: list[tuple[Fraction, tuple[int, ...]]]
                 ) -> tuple[ScoreBand, ...]:
    surviving = prod(live)
    if surviving == 0:
        return ()
    if not heads:
        return (ScoreBand(_ZERO, surviving),)

    start = (1 << len(heads)) - 1
    axes = [_axis_masks(size, (widths[i] for _, widths in heads), start)
            for i, size in enumerate(live)]
    states = {start: 1}
    for axis in sorted(axes, key=len):
        updated: dict[int, int] = defaultdict(int)
        for active, count in states.items():
            for mask, width in axis.items():
                updated[active & mask] += count * width
        states = updated

    histogram: dict[Fraction, int] = defaultdict(int)
    for mask, count in states.items():
        score = _ZERO
        while mask:
            bit = mask & -mask
            score += heads[bit.bit_length() - 1][0]
            mask ^= bit
        histogram[score] += count
    return tuple(ScoreBand(score, count)
                 for score, count in sorted(histogram.items(), reverse=True))


def _top_mass(bands: tuple[ScoreBand, ...], grid: int, mass: Fraction) -> Fraction:
    # Accounting in full-grid points allows a fractional final point.
    left = mass * grid
    weighted_points = _ZERO
    for band in bands:
        if not left or not band.score:
            break
        take = min(left, band.points)
        weighted_points += take * band.score
        left -= take
    return weighted_points / grid


def evaluate(
    sizes: Sequence[int],
    baseline_counts: Sequence[int],
    heads: Iterable[Head],
    selector_mass: Scalar,
    tails: Iterable[Tail] = (),
) -> UpperBound:
    """Bound baseline + selected head scores + all surviving tail scores.

    Use positive axis sizes, baseline counts between 0 and each axis size,
    nonnegative weights, and head widths between 0 and the corresponding
    surviving size. The widths can be upper bounds. The selector has mass
    given as a proportion of the *full* grid. Each tail is a nonnegative
    function of only its named axes; its cap bounds its full-grid mean.
    The empty grid product has one point.
    """
    sizes = tuple(_integer(q, "size") for q in sizes)
    blocked = tuple(_integer(b, "baseline count") for b in baseline_counts)
    if len(blocked) != len(sizes):
        raise ValueError("sizes and baseline_counts must have equal lengths")
    if any(q <= 0 for q in sizes):
        raise ValueError("axis sizes must be positive")
    if any(not 0 <= b <= q for b, q in zip(blocked, sizes)):
        raise ValueError("baseline count must be between 0 and its axis size")

    live = tuple(q - b for q, b in zip(sizes, blocked))
    grid, surviving = prod(sizes), prod(live)
    survivor_mass = Fraction(surviving, grid)
    mass = _nonnegative(selector_mass, "selector_mass")
    if mass > survivor_mass:
        raise ValueError("selector_mass cannot exceed the surviving grid mass")

    active: list[tuple[Fraction, tuple[int, ...]]] = []
    for head in heads:
        if not isinstance(head, Head):
            raise TypeError("heads must contain Head instances")
        weight = _nonnegative(head.weight, "head weight")
        widths = tuple(_integer(w, "head width") for w in head.widths)
        if len(widths) != len(live):
            raise ValueError("a head needs one width per axis")
        if any(not 0 <= w <= n for w, n in zip(widths, live)):
            raise ValueError("head width must be between 0 and its surviving axis size")
        if weight and all(widths):
            active.append((weight, widths))

    discounts: dict[frozenset[int], Fraction] = {}
    ratios = tuple(Fraction(n, q) for n, q in zip(live, sizes))
    discounted = _ZERO
    for tail in tails:
        if not isinstance(tail, Tail):
            raise TypeError("tails must contain Tail instances")
        cap = _nonnegative(tail.cap, "tail cap")
        support = tuple(_integer(i, "tail axis") for i in tail.support)
        if len(frozenset(support)) != len(support):
            raise ValueError("tail support must not repeat an axis")
        if any(not 0 <= i < len(live) for i in support):
            raise ValueError("tail axis out of range")
        if not surviving or not cap:
            continue
        key = frozenset(support)
        if key not in discounts:
            discounts[key] = prod((ratio for i, ratio in enumerate(ratios) if i not in key),
                                  start=Fraction(1))
        discounted += cap * discounts[key]

    bands = _score_bands(live, active)
    return UpperBound(grid, surviving, mass, 1 - survivor_mass,
                      _top_mass(bands, grid, mass), discounted, bands)
