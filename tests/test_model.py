import unittest
from collections import Counter
from fractions import Fraction
from itertools import product

from subgauss import (
    KINDS,
    census_moments,
    census_total,
    charpoly,
    column_scaled_prob_smax_gt,
    correlated_row_census,
    duplicated_rows_prob_smax_gt,
    entry_moments,
    expected_det_formula,
    expected_lambda_max_bracket,
    expected_lambda_min_bracket,
    expected_trace_sq_formula,
    gram_census,
    kappa_relation_exact,
    prob_kappa_gt,
    prob_net_ratio_ge,
    prob_orthogonal_columns,
    prob_rank_one,
    prob_singular,
    prob_smax_gt,
    prob_smin_lt,
    sign_net_max,
)
from subgauss.model import SpectrumExact, det_bareiss


class TestEntriesAndCensus(unittest.TestCase):
    def test_entry_moments(self):
        expected_kurtosis = {
            "rademacher": Fraction(1),
            "sparse": Fraction(2),
            "three_point": Fraction(3),
            "skew": Fraction(13, 4),
        }
        for kind in KINDS:
            mean, var, fourth = entry_moments(kind)
            self.assertEqual(mean, 0)
            self.assertEqual(var, 1)
            self.assertEqual(fourth, expected_kurtosis[kind])

    def test_census_totals(self):
        self.assertEqual(sum(gram_census(5, 3).values()), 2 ** 15)
        self.assertEqual(census_total(4, 3, "sparse"), 4 ** 12)
        self.assertEqual(sum(gram_census(4, 3, "sparse").values()), 4 ** 12)

    def test_census_matches_brute_force(self):
        m, n = 3, 2
        brute = Counter()
        for entries in product((-1, 1), repeat=m * n):
            rows = [entries[i * n:(i + 1) * n] for i in range(m)]
            g = tuple(
                sum(row[i] * row[j] for row in rows)
                for i in range(n) for j in range(i, n)
            )
            brute[g] += 1
        self.assertEqual(dict(gram_census(m, n)), dict(brute))


class TestSpectrum(unittest.TestCase):
    def test_charpoly(self):
        mat = [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(2)]]
        # (x-1)(x-3) = x^2 - 4x + 3, ascending coefficients.
        self.assertEqual(charpoly(mat),
                         [Fraction(3), Fraction(-4), Fraction(1)])

    def test_roots_with_multiplicity(self):
        mat = [[Fraction(2) if i == j else Fraction(0) for j in range(3)]
               for i in range(3)]
        sp = SpectrumExact(mat)
        self.assertEqual(sp.roots_greater(Fraction(1)), 3)
        self.assertEqual(sp.roots_greater(Fraction(2)), 0)
        self.assertEqual(sp.roots_less(Fraction(3)), 3)
        self.assertEqual(sp.roots_less(Fraction(2)), 0)

    def test_det_bareiss(self):
        self.assertEqual(det_bareiss([[0, 1], [1, 0]]), -1)
        self.assertEqual(det_bareiss([[2, 1], [1, 2]]), 3)
        self.assertEqual(det_bareiss([[1, 2], [2, 4]]), 0)
        self.assertEqual(
            det_bareiss([[2, 0, 1], [1, 3, 2], [0, 1, 1]]), 3)


class TestTails(unittest.TestCase):
    def test_upper_tail_values(self):
        self.assertEqual(prob_smax_gt(6, 3, 4), Fraction(1, 1024))
        self.assertEqual(prob_smax_gt(6, 3, Fraction(9, 2)), 0)
        self.assertEqual(prob_smax_gt(9, 3, 5), Fraction(1, 65536))

    def test_lower_tail_plateau_is_singularity(self):
        # For Rademacher 9x3, s_min is either 0 or > 1: the lower tail
        # is flat on (0, 1] and equals the singularity probability.
        sing = prob_singular(9, 3)
        for c in (Fraction(1, 4), Fraction(1, 2), Fraction(1)):
            self.assertEqual(prob_smin_lt(9, 3, c), sing)
        self.assertEqual(prob_smin_lt(6, 3, 1), Fraction(47, 512))

    def test_tail_monotonicity(self):
        probs = [prob_smax_gt(9, 3, Fraction(k, 2)) for k in range(6, 12)]
        self.assertEqual(probs, sorted(probs, reverse=True))

    def test_distribution_ordering_by_kurtosis(self):
        rad = prob_smax_gt(6, 3, 4, "rademacher")
        skew = prob_smax_gt(6, 3, 4, "skew")
        self.assertLess(rad, skew)
        self.assertGreater(prob_singular(6, 3, "skew"),
                           prob_singular(6, 3, "rademacher"))


class TestSingularityAndStructure(unittest.TestCase):
    def test_square_singularity(self):
        self.assertEqual(prob_singular(2, 2), Fraction(1, 2))
        self.assertEqual(prob_singular(3, 3), Fraction(5, 8))
        self.assertEqual(prob_singular(4, 4), Fraction(169, 256))
        self.assertEqual(prob_singular(5, 5), Fraction(1343, 2048))

    def test_orthogonal_columns(self):
        self.assertEqual(prob_orthogonal_columns(4, 4), Fraction(3, 256))
        # Three mutually orthogonal sign columns need 4 | m here.
        self.assertEqual(prob_orthogonal_columns(6, 3), 0)
        self.assertEqual(prob_orthogonal_columns(9, 3), 0)
        self.assertGreater(prob_orthogonal_columns(12, 3), 0)

    def test_rank_one(self):
        self.assertEqual(prob_rank_one(6, 3), Fraction(1, 1024))
        self.assertEqual(prob_rank_one(4, 4), Fraction(1, 512))

    def test_sign_net(self):
        identity_gram = (1, 0, 0, 1, 0, 1)  # upper triangle of I_3
        self.assertEqual(sign_net_max(identity_gram, 3), 1)
        # The sign net always captures >= 3/4 of lambda_max for n = 3.
        self.assertEqual(prob_net_ratio_ge(6, 3, Fraction(3, 4)), 1)
        self.assertLess(prob_net_ratio_ge(6, 3, Fraction(15, 16)), 1)


class TestKappa(unittest.TestCase):
    def test_kappa_atom_at_two(self):
        gt, eq = prob_kappa_gt(9, 3, 2)
        self.assertEqual(gt, Fraction(5569, 16384))
        self.assertEqual(eq, Fraction(105, 4096))

    def test_kappa_square(self):
        gt, eq = prob_kappa_gt(3, 3, 2)
        self.assertEqual((gt, eq), (Fraction(5, 8), Fraction(3, 8)))

    def test_kappa_relation_exact(self):
        def diag(*vals):
            return [[Fraction(vals[i]) if i == j else Fraction(0)
                     for j in range(len(vals))] for i in range(len(vals))]
        self.assertEqual(kappa_relation_exact(SpectrumExact(diag(4, 1, 1)), 2), 0)
        self.assertEqual(kappa_relation_exact(SpectrumExact(diag(5, 1)), 2), 1)
        self.assertEqual(kappa_relation_exact(SpectrumExact(diag(3, 1)), 2), -1)


class TestMomentsAndExpectations(unittest.TestCase):
    def test_moment_formulas_all_kinds(self):
        for kind in KINDS:
            tr, tr2, det = census_moments(4, 3, kind)
            self.assertEqual(tr, 12)
            self.assertEqual(tr2, expected_trace_sq_formula(4, 3, kind))
            self.assertEqual(det, expected_det_formula(4, 3))

    def test_expected_lambda_inside_edge(self):
        lo, hi = expected_lambda_max_bracket(9, 3)
        self.assertLess(hi - lo, Fraction(1, 1000))
        # (sqrt(9)+sqrt(3))^2 = 12 + 6 sqrt(3) > 22; E lambda_max ~ 13.9.
        self.assertLess(hi, 22)
        lo_min, _ = expected_lambda_min_bracket(9, 3)
        # (sqrt(9)-sqrt(3))^2 = 12 - 6 sqrt(3) < 1.61; E lambda_min ~ 4.49.
        self.assertGreater(lo_min, Fraction(8, 5))


class TestDependence(unittest.TestCase):
    def test_correlated_rows(self):
        self.assertEqual(correlated_row_census(6, 3),
                         (Fraction(1), Fraction(1)))

    def test_duplicated_rows_fatten_tail(self):
        dup = duplicated_rows_prob_smax_gt(3, 3, 4)
        self.assertEqual(dup, Fraction(1, 16))
        self.assertGreater(dup, prob_smax_gt(6, 3, 4))

    def test_column_scaling(self):
        self.assertEqual(column_scaled_prob_smax_gt(6, (1, 1, 2), 6), 0)
        self.assertEqual(column_scaled_prob_smax_gt(6, (1, 1, 2), 5),
                         Fraction(39, 64))
        self.assertEqual(column_scaled_prob_smax_gt(6, (1, 1, 2), 4), 1)


if __name__ == "__main__":
    unittest.main()
