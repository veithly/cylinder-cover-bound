# Cylinder Cover Bound

Compute an exact rational **upper bound** for weighted coverage on a finite
product grid. The input gives baseline block counts, rectangle widths and
weights, and mean caps for functions of selected axes. The tool works on
counts and breakpoints, not individual grid points. It is not an exact solver
for an arbitrary fixed placement or for a general covering problem.

Python 3.10 or later. No runtime dependencies.

## Example

    from fractions import Fraction as F
    from cylinder_cover_bound import Head, Tail, evaluate

    result = evaluate(
        sizes=(3, 5),
        baseline_counts=(1, 1),
        heads=(Head(F(1, 2), (2, 2)), Head(F(3, 4), (1, 3))),
        selector_mass=F(1, 6),
        tails=(Tail((0,), F(1, 20)),),
    )
    assert result.baseline_mass == F(7, 15)
    assert result.aligned_head_mass == F(23, 120)
    assert result.discounted_tail_mass == F(1, 25)
    assert result.upper_bound == F(419, 600)

## What it bounds

The full grid is the product of axes of sizes q_i, with the uniform measure.
On each axis the baseline blocks b_i points, so the baseline event is their
union and has mass 1 - product_i((q_i - b_i) / q_i). The complementary
rectangle is the surviving grid. The weights, masses and caps must be
nonnegative integers or fractions.Fraction instances (not floats).

A head is a weighted rectangle on the surviving grid. Its widths are measured
**after** discarding baseline points and can be upper bounds. A selector is
any function with values in [0, 1] on the surviving grid; its full-grid
mean is selector_mass, not its conditional mean given survival. For example,
a subset of k points has selector mass k / product_i(q_i). A head score is
the sum of the weights of its active rectangles at a point.

A tail is a nonnegative function of the support axes listed in Tail. The
caller supplies a cap on the average of that function over the **full**
support grid. A function of all axes is allowed but receives no automatic
discount when the surviving grid is nonempty. Each tail is bounded on all
surviving points, whether or not they are selected. An empty support gives
a constant function. Caps are assumptions to supply or certify separately;
the code cannot verify caps from counts.

The bound is the sum of the baseline mass, an upper bound on the mean of the
head score times the selector, and upper bounds on the means of the tails
restricted to survival. It may exceed 1 if contributions overlap or weights
are large. If separate reasoning proves that the target is a probability,
1 is also a valid cap. No claim is made about nonuniform grids. For modular
data, uniform independent coordinates apply to a full period of positive
pairwise-coprime moduli by CRT, not automatically to shorter intervals or
noncoprime moduli.

## How it works

* Fix the other coordinates and one axis. Among scores from nonnegative
  weighted subsets with specified maximum widths, first-k nested prefixes
  maximize every top-k sum. Indeed the sum on any k points is at most the
  sum over heads of weight times min(k, width); nested prefixes attain that
  bound simultaneously. Therefore alignment increases the sum of every
  positive-part threshold function over that axis. Aligning each axis in
  turn increases these threshold sums over the whole grid.
* The evaluator constructs the distribution of the aligned score. Between
  consecutive width endpoints the active-head set on an axis is constant.
  It intersects those sets across axes via bit masks and multiplies their
  multiplicities, merging identical states. Equal final scores are grouped
  into descending ScoreBand records, normalized by the number of full-grid
  points. Taking the top specified selector mass, fractionally at the last
  score band if needed, is equivalent to minimizing the positive-part
  threshold bound. The result is exact for the aligned head relaxation.
* Removing baseline-blocked points on support axes can only reduce a
  nonnegative tail mean. Each axis outside the support independently
  multiplies its contribution by the proportion of surviving points there.
  If the surviving grid is empty all surviving contributions are zero.

The cost does not require visiting the points of the grid; arithmetic uses
unbounded integers and exact fractions. If H heads remain after dropping zero
weights and empty rectangles, there are at most H+1 intervals per axis and
up to 2^H mask states; the implementation does not promise polynomial scaling
in the number of heads. Empty axes lists use the usual one-point empty product.

## Development

    python -m unittest discover -s tests -v

Tests cover independent literal grids and threshold minimization, exhaustive
small placements, fractional selectors, support-dependent tails, and axes
that are thousands of bits wide.
