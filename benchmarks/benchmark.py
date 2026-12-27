"""Exact benchmark tables for subgauss-lab (standard library only).

Every probability is an exact Fraction from the Gram-matrix census;
decimals and edge values involving square roots are printed only as
reading aids.  Run: python3 benchmarks/benchmark.py
"""

import math
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from subgauss import (  # noqa: E402
    KINDS,
    census_moments,
    column_scaled_prob_smax_gt,
    correlated_row_census,
    duplicated_rows_prob_smax_gt,
    entry_moments,
    expected_det_formula,
    expected_lambda_max_bracket,
    expected_lambda_min_bracket,
    expected_trace_sq_formula,
    gram_census,
    prob_kappa_gt,
    prob_net_ratio_ge,
    prob_orthogonal_columns,
    prob_rank_one,
    prob_singular,
    prob_smax_gt,
    prob_smin_lt,
)


def fmt(p):
    return f"{p} = {float(p):.6f}"


def table1_census():
    print("== 1. Census sizes (distinct Gram matrices vs matrices) ==")
    for m, n in [(6, 3), (9, 3), (12, 3), (16, 3), (8, 4), (5, 5)]:
        print(f"  {m}x{n}: {len(gram_census(m, n))} Gram states, "
              f"{2 ** (m * n)} matrices")


def table2_upper_tail():
    print("== 2. Upper tail P(s_max > c), Rademacher n=3 ==")
    print("   edge = sqrt(m)+sqrt(n) (K=1 normalisation); "
          "reference exp(-t^2/2), t = c-edge")
    for m in (6, 9, 12, 16):
        edge = math.sqrt(m) + math.sqrt(3)
        cells = []
        for c in (Fraction(7, 2), Fraction(4), Fraction(9, 2),
                  Fraction(5), Fraction(11, 2), Fraction(6)):
            p = prob_smax_gt(m, 3, c)
            cells.append(f"c={float(c):.1f}: {float(p):.6f}")
        print(f"  m={m:2d} edge={edge:.3f}  " + "  ".join(cells))
    print("  exact at the first grid point past the edge:")
    for m, c in [(9, 5), (12, Fraction(11, 2)), (16, 6)]:
        print(f"    m={m}: P(s_max > {c}) = {fmt(prob_smax_gt(m, 3, c))}")


def table3_lower_tail():
    print("== 3. Lower tail P(s_min < c), Rademacher n=3 ==")
    for m in (6, 9, 12, 16):
        elo = math.sqrt(m) - math.sqrt(3)
        cells = []
        for c in (Fraction(1, 2), Fraction(1), Fraction(3, 2),
                  Fraction(2), Fraction(5, 2)):
            cells.append(f"c={float(c):.1f}: {float(prob_smin_lt(m, 3, c)):.6f}")
        print(f"  m={m:2d} edge_lo={elo:.3f} sing={float(prob_singular(m, 3)):.6f}"
              "  " + "  ".join(cells))


def table4_kappa():
    print("== 4. Condition number vs aspect ratio, Rademacher n=3 ==")
    for m in (3, 4, 6, 9, 12, 16):
        gt2, eq2 = prob_kappa_gt(m, 3, 2)
        gt3, _ = prob_kappa_gt(m, 3, 3)
        print(f"  m={m:2d} (m/n={m / 3:.2f}): P(k>2)={float(gt2):.6f} "
              f"P(k=2)={float(eq2):.6f} P(k>3)={float(gt3):.6f}")


def table5_distributions():
    print("== 5. Same variance, different kurtosis: 6x3 ==")
    for kind in KINDS:
        kurt = entry_moments(kind)[2]
        print(f"  {kind:12s} kurt={float(kurt):.2f} "
              f"P(s_max>4)={float(prob_smax_gt(6, 3, 4, kind)):.6f} "
              f"P(s_max>4.5)={float(prob_smax_gt(6, 3, Fraction(9, 2), kind)):.6f} "
              f"P(s_min<1)={float(prob_smin_lt(6, 3, 1, kind)):.6f} "
              f"sing={float(prob_singular(6, 3, kind)):.6f}")


def table6_singularity():
    print("== 6. Singularity probability, Rademacher ==")
    for n in (2, 3, 4, 5):
        print(f"  square {n}x{n}: {fmt(prob_singular(n, n))}")
    for m, n in [(4, 3), (5, 3), (6, 3), (9, 3), (12, 3),
                  (5, 4), (6, 4), (8, 4)]:
        print(f"  {m}x{n}: {float(prob_singular(m, n)):.6f}")


def table7_structure():
    print("== 7. Orthogonal columns and rank one, Rademacher ==")
    for m, n in [(4, 3), (6, 3), (9, 3), (12, 3), (4, 4), (8, 4)]:
        print(f"  {m}x{n}: P(G=mI)={fmt(prob_orthogonal_columns(m, n))} "
              f"P(rank 1)={prob_rank_one(m, n)}")


def table8_sign_net():
    print("== 8. Sign net captures lambda_max: P(net >= r * lambda_max) ==")
    for m in (6, 9, 12):
        cells = []
        for r in (Fraction(3, 4), Fraction(7, 8), Fraction(15, 16)):
            cells.append(f"r={r}: {float(prob_net_ratio_ge(m, 3, r)):.6f}")
        print(f"  {m}x3: " + "  ".join(cells))


def table9_moments():
    print("== 9. Exact moments and mean extreme eigenvalues ==")
    for kind in KINDS:
        tr, tr2, det = census_moments(4, 3, kind)
        print(f"  {kind:12s} 4x3: E tr G={tr} E tr G^2={tr2} "
              f"(formula {expected_trace_sq_formula(4, 3, kind)}) "
              f"E det G={det} (formula {expected_det_formula(4, 3)})")
    for m in (6, 9, 12, 16):
        lo, hi = expected_lambda_max_bracket(m, 3)
        lo2, _ = expected_lambda_min_bracket(m, 3)
        print(f"  {m}x3: E lambda_max in [{float(lo):.4f}, {float(hi):.4f}] "
              f"edge^2={(math.sqrt(m) + math.sqrt(3)) ** 2:.4f}; "
              f"E lambda_min>={float(lo2):.4f} "
              f"edge_lo^2={(math.sqrt(m) - math.sqrt(3)) ** 2:.4f}")


def table10_dependence():
    print("== 10. Dependence and anisotropy break the picture ==")
    print(f"  perfectly correlated rows 6x3: "
          f"P(rank 1), P(singular) = {correlated_row_census(6, 3)}")
    print(f"  duplicated rows (3 rows x2) P(s_max>4) = "
          f"{fmt(duplicated_rows_prob_smax_gt(3, 3, 4))} vs independent "
          f"{fmt(prob_smax_gt(6, 3, 4))}")
    for scales in [(1, 1, 2), (1, 2, 3)]:
        cells = [f"c={c}: {float(column_scaled_prob_smax_gt(6, scales, c)):.6f}"
                 for c in (4, 5, 6, 7, 8)]
        print(f"  column scales {scales} 6x3: " + "  ".join(cells))


def main():
    start = time.time()
    for table in (table1_census, table2_upper_tail, table3_lower_tail,
                  table4_kappa, table5_distributions, table6_singularity,
                  table7_structure, table8_sign_net, table9_moments,
                  table10_dependence):
        table()
    print(f"total {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
