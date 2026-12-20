from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import prod
from random import Random
import unittest

from cylinder_cover_bound import Head, ScoreBand, Tail, evaluate


def raw_scores(points, rectangles):
    return [
        sum((weight for weight, sides in rectangles
             if all(x in side for x, side in zip(point, sides))), F(0))
        for point in points
    ]


def threshold_oracle(scores, mass, grid):
    # Distinct thresholds suffice for this finite piecewise-linear expression.
    return min(mass * cutoff +
               sum((max(F(0), score - cutoff) for score in scores), F(0)) / grid
               for cutoff in set(scores) | {F(0)})


class CylinderCoverBoundTest(unittest.TestCase):
    def test_readme_example_and_explicit_bands(self):
        result = evaluate((3, 5), (1, 1),
                          (Head(F(1, 2), (2, 2)), Head(F(3, 4), (1, 3))),
                          F(1, 6), (Tail((0,), F(1, 20)),))
        self.assertEqual(result.grid_points, 15)
        self.assertEqual(result.surviving_points, 8)
        self.assertEqual(result.selector_mass, F(1, 6))
        self.assertEqual(result.baseline_mass, F(7, 15))
        self.assertEqual(result.aligned_head_mass, F(23, 120))
        self.assertEqual(result.discounted_tail_mass, F(1, 25))
        self.assertEqual(result.upper_bound, F(419, 600))
        self.assertEqual(result.score_bands,
                         (ScoreBand(F(5, 4), 2), ScoreBand(F(3, 4), 1),
                          ScoreBand(F(1, 2), 2), ScoreBand(F(0), 3)))

    def test_random_literal_full_grids(self):
        rng = Random(273814)
        for _ in range(512):
            sizes = tuple(rng.randrange(1, 5) for _ in range(rng.randrange(5)))
            grid = tuple(product(*(range(q) for q in sizes)))
            blocked = tuple(rng.randrange(q + 1) for q in sizes)
            gates = [set(rng.sample(range(q), b)) for q, b in zip(sizes, blocked)]
            live = [tuple(x for x in range(q) if x not in gate)
                    for q, gate in zip(sizes, gates)]
            surviving = [point for point in grid
                         if all(x not in g for x, g in zip(point, gates))]
            aligned_points = tuple(product(*(range(len(a)) for a in live)))
            total_points = len(grid)
            mass = F(rng.randrange(2 * len(surviving) + 1), 2 * total_points)

            heads, actual, aligned = [], [], []
            for _ in range(rng.randrange(8)):
                weight = F(rng.randrange(10), rng.randrange(1, 7))
                widths = tuple(rng.randrange(len(a) + 1) for a in live)
                sets = [set(rng.sample(a, rng.randrange(w + 1)))
                        for a, w in zip(live, widths)]
                heads.append(Head(weight, widths))
                actual.append((weight, sets))
                aligned.append((weight, [range(w) for w in widths]))

            tails = []
            actual_tail = expected_discount = F(0)
            for _ in range(rng.randrange(5)):
                support = tuple(rng.sample(range(len(sizes)), rng.randrange(len(sizes) + 1)))
                support_points = tuple(product(*(range(sizes[i]) for i in support)))
                table = {row: F(rng.randrange(8), rng.randrange(1, 10))
                         for row in support_points}
                cap = sum(table.values(), F(0)) / len(table) + F(rng.randrange(3), 21)
                actual_tail += sum((table[tuple(p[i] for i in support)]
                                    for p in surviving), F(0)) / total_points
                outside = tuple(i for i in range(len(sizes)) if i not in support)
                outside_grid = tuple(product(*(range(sizes[i]) for i in outside)))
                outside_pass = sum(all(x in live[i] for x, i in zip(p, outside))
                                   for p in outside_grid)
                if surviving:
                    expected_discount += cap * outside_pass / len(outside_grid)
                tails.append(Tail(support, cap))

            result = evaluate(sizes, blocked, iter(heads), mass, iter(tails))
            aligned_scores = raw_scores(aligned_points, aligned)
            actual_values = raw_scores(surviving, actual)
            histogram = Counter(aligned_scores)
            optimum = threshold_oracle(aligned_scores, mass, total_points)
            literal_optimum = threshold_oracle(actual_values, mass, total_points)
            base = F(total_points - len(surviving), total_points)
            self.assertEqual(result.surviving_points, len(surviving))
            self.assertEqual(result.baseline_mass, base)
            self.assertEqual(result.aligned_head_mass, optimum)
            self.assertEqual(result.discounted_tail_mass, expected_discount)
            self.assertEqual(result.score_bands,
                             tuple(ScoreBand(s, histogram[s])
                                   for s in sorted(histogram, reverse=True)))
            self.assertGreaterEqual(optimum, literal_optimum)
            self.assertGreaterEqual(expected_discount, actual_tail)
            self.assertGreaterEqual(result.upper_bound, base + literal_optimum + actual_tail)

    def test_exhaustive_fixed_width_placements_and_fractional_selectors(self):
        sizes = (3, 3)
        points = tuple(product(range(3), repeat=2))
        heads = (Head(F(1, 3), (1, 2)), Head(F(3, 4), (2, 1)), Head(F(7, 5), (2, 2)))
        possibilities = [
            [(head.weight, (x, y)) for x in combinations(range(3), head.widths[0])
             for y in combinations(range(3), head.widths[1])] for head in heads
        ]
        masses = tuple(F(i, 18) for i in range(19))
        bound = [evaluate(sizes, (0, 0), heads, mass).aligned_head_mass for mass in masses]
        best = [F(0)] * len(masses)
        cases = 0
        for placement in product(*possibilities):
            scores = raw_scores(points, placement)
            row = [threshold_oracle(scores, mass, len(points)) for mass in masses]
            self.assertTrue(all(x <= y for x, y in zip(row, bound)))
            best = [max(x, y) for x, y in zip(best, row)]
            cases += 1
        self.assertEqual(cases, 729)
        self.assertEqual(best, bound)

    def test_joint_tail_supports_and_non_probability_result(self):
        r = evaluate((2, 3, 4), (1, 0, 2), (), 0,
                     (Tail((), 2), Tail((2, 0), F(3, 2)),
                      Tail((1,), F(3, 5)), Tail((0, 2), F(9, 7))))
        self.assertEqual(r.baseline_mass, F(3, 4))
        self.assertEqual(r.aligned_head_mass, 0)
        self.assertEqual(r.discounted_tail_mass, F(1, 2) + F(3, 2) + F(3, 20) + F(9, 7))
        self.assertGreater(r.upper_bound, 1)

    def test_empty_product_full_gate_zero_heads_and_zero_mass(self):
        empty = evaluate((), (), (Head(F(2, 3), ()),), F(7, 11), (Tail((), 1),))
        self.assertEqual(empty.score_bands, (ScoreBand(F(2, 3), 1),))
        self.assertEqual(empty.upper_bound, F(14, 33) + 1)
        zero_heads = evaluate((5, 7), (0, 1), (Head(42, (0, 6)), Head(0, (5, 6))), 0)
        self.assertEqual(zero_heads.score_bands, (ScoreBand(F(0), 30),))
        self.assertEqual(zero_heads.upper_bound, F(1, 7))
        full_gate = evaluate((8, 3), (8, 0), (Head(1, (0, 3)),), 0,
                             (Tail((0,), 9), Tail((1,), 11)))
        self.assertEqual(full_gate.surviving_points, 0)
        self.assertEqual(full_gate.score_bands, ())
        self.assertEqual(full_gate.upper_bound, 1)

    def test_large_integer_and_exact_fraction_controls(self):
        a, b, c = (1 << 4097) + 11, (1 << 4111) + 7, (1 << 4133) + 23
        size = prod((a, b, c))
        live = prod((a - 1, b - 2, c - 3))
        heavy = F((1 << 4551) + 1, (1 << 4201) + 3)
        small = F(1, (1 << 4507) + 9)
        # Four points have both head scores. The selector uses 4.5 points.
        mass = F(9, 2 * size)
        result = evaluate((a, b, c), (1, 2, 3),
                          (Head(heavy, (a - 1, b - 2, c - 3)), Head(small, (1, 2, 2)),
                           Head(heavy, (0, 2, 2))), mass, (Tail((0, 2), heavy),))
        self.assertEqual(result.grid_points, size)
        self.assertEqual(result.surviving_points, live)
        self.assertEqual(result.score_bands,
                         (ScoreBand(heavy + small, 4), ScoreBand(heavy, live - 4)))
        self.assertEqual(result.aligned_head_mass, mass * heavy + 4 * small / size)
        self.assertEqual(result.discounted_tail_mass, heavy * F(b - 2, b))
        self.assertEqual(result.baseline_mass, F(size - live, size))
        all_live = evaluate((a, b, c), (1, 2, 3),
                            (Head(heavy, (a - 1, b - 2, c - 3)),), F(live, size))
        self.assertEqual(all_live.aligned_head_mass, heavy * F(live, size))

    def test_bad_inputs_fail_closed_even_in_degenerate_cases(self):
        valid = ((4,), (1,), (), 0, ())
        cases = [
            (TypeError, ((True,), (0,), (), 0, ())),
            (TypeError, ((4,), (False,), (), 0, ())),
            (ValueError, ((0,), (0,), (), 0, ())),
            (ValueError, ((4,), (5,), (), 0, ())),
            (ValueError, ((4,), (), (), 0, ())),
            (TypeError, (*valid[:3], 0.5, ())),
            (TypeError, (*valid[:3], True, ())),
            (ValueError, (*valid[:3], F(-1, 7), ())),
            (ValueError, (*valid[:3], F(4, 5), ())),
            (TypeError, ((4,), (1,), ((1, (1,)),), 0, ())),
            (ValueError, ((4,), (1,), (Head(-1, (2,)),), 0, ())),
            (ValueError, ((4,), (1,), (Head(0, (4,)),), 0, ())),
            (ValueError, ((4,), (1,), (Head(1, (1, 1)),), 0, ())),
            (TypeError, ((4,), (1,), (Head(1, (True,)),), 0, ())),
            (TypeError, (*valid[:4], (((), 1),))),
            (TypeError, (*valid[:4], (Tail((False,), 1),))),
            (ValueError, (*valid[:4], (Tail((1,), 0),))),
            (ValueError, (*valid[:4], (Tail((0, 0), 1),))),
            (ValueError, ((4,), (4,), (), 0, (Tail((0,), -1),))),
        ]
        for error, args in cases:
            with self.subTest(error=error, args=args), self.assertRaises(error):
                evaluate(*args)
