"""Exact small-scale census of extreme singular values of random matrices.

Motivated by the abstract of arXiv:2612.40048 (sharp tail bounds for the
extreme singular values of sub-Gaussian matrices: thresholds
sqrt(m) +- K sqrt(n), corrections of order K log(eK), fluctuations of
order K sqrt(log(eK)), each tail failing with probability at most
exp(-t^2/2), condition numbers eventually bounded when liminf m/n > K^2).
Only the abstract was read; nothing here reproduces the proof, the exact
correction terms, or the Lean formalisation.

Model: m x n matrices whose entries are i.i.d. from a centred,
unit-variance discrete distribution (Rademacher, sparse, three-point
with Gaussian kurtosis, or a skewed two-point law), represented exactly
by integer row types with integer weights and a rational Gram scale.
The census runs over distinct Gram matrices G = A^T A by dynamic
programming over rows (counts are exact integers), and eigenvalues of
G are handled through its exact characteristic polynomial (Faddeev-
LeVerrier over Fraction) plus a Sturm sequence, so tail counts at
rational thresholds and eigenvalue brackets are exact.  Standard
library only.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb, factorial

# ---------------------------------------------------------------- entries
# Each kind: (integer values, integer weights, gram_scale) where the true
# entry is value * sqrt(gram_scale) up to the weighting, i.e.
# G_true = gram_scale * G_integer.  All four laws are centred with
# variance 1; they differ in kurtosis / sub-Gaussian norm.
KINDS = {
    # +-1 with probability 1/2 each; kurtosis 1.
    "rademacher": ((-1, 1), (1, 1), Fraction(1)),
    # 0 w.p. 1/2, +-sqrt(2) w.p. 1/4 each; kurtosis 2.
    "sparse": ((-1, 0, 1), (1, 2, 1), Fraction(2)),
    # 0 w.p. 2/3, +-sqrt(3) w.p. 1/6 each; kurtosis 3 (Gaussian-like).
    "three_point": ((-1, 0, 1), (1, 4, 1), Fraction(3)),
    # 2 w.p. 1/5, -1/2 w.p. 4/5 (integer form 4 / -1, scale 1/4);
    # kurtosis 13/4, skewed.
    "skew": ((4, -1), (1, 4), Fraction(1, 4)),
}


def entry_moments(kind):
    """Exact (mean, variance, fourth moment) of one entry."""
    values, weights, scale = KINDS[kind]
    total = sum(weights)
    # entry = value * sqrt(scale); even moments are rational.
    mean_sq = sum(w * v * v for v, w in zip(values, weights)) * scale / total
    fourth = sum(w * v ** 4 for v, w in zip(values, weights)) * scale ** 2 / total
    # mean is 0 for every kind here (checked in tests via signed sums
    # for the symmetric kinds and the 4*1 + (-1)*4 = 0 skew balance).
    signed = sum(w * v for v, w in zip(values, weights))
    assert signed == 0, kind
    return Fraction(0), mean_sq, fourth


def row_types(n, kind="rademacher"):
    """All integer row types with integer weights."""
    values, weights, _ = KINDS[kind]
    wmap = dict(zip(values, weights))
    rows = []
    for row in product(values, repeat=n):
        w = 1
        for v in row:
            w *= wmap[v]
        rows.append((row, w))
    return rows


# ---------------------------------------------------------------- census
def _upper_index(n):
    return [(i, j) for i in range(n) for j in range(i, n)]


@lru_cache(maxsize=None)
def gram_census(m, n, kind="rademacher"):
    """Dict mapping upper-triangular integer Gram tuple -> exact count.

    Dynamic programming over rows: adding a row r updates G += r r^T.
    The number of distinct Gram matrices is far smaller than the number
    of matrices, which is what makes m up to 16 (n=3) / 12 (n=4)
    feasible exactly.
    """
    idx = _upper_index(n)
    updates = [
        (tuple(row[i] * row[j] for i, j in idx), w)
        for row, w in row_types(n, kind)
    ]
    states = {tuple([0] * len(idx)): 1}
    for _ in range(m):
        new = {}
        for g, cnt in states.items():
            for u, w in updates:
                ng = tuple(a + b for a, b in zip(g, u))
                new[ng] = new.get(ng, 0) + cnt * w
        states = new
    return states


def census_total(m, n, kind="rademacher"):
    values, weights, _ = KINDS[kind]
    return sum(weights) ** (m * n)


def gram_matrix(g, n, kind="rademacher"):
    """Full Gram matrix as Fractions (true scale)."""
    _, _, scale = KINDS[kind]
    idx = _upper_index(n)
    pos = {pair: k for k, pair in enumerate(idx)}
    return [
        [scale * g[pos[(min(i, j), max(i, j))]] for j in range(n)]
        for i in range(n)
    ]


# ------------------------------------------------- characteristic polynomial
def charpoly(mat):
    """Coefficients (ascending) of det(xI - mat), exact, Faddeev-LeVerrier."""
    n = len(mat)
    # M_0 = 0; c_k from traces; p(x) = x^n + c_1 x^(n-1) + ... + c_n.
    coeffs = [Fraction(1)]  # c_0
    mk = [[Fraction(0)] * n for _ in range(n)]
    for k in range(1, n + 1):
        # M_k = A (M_{k-1} + c_{k-1} I)
        shifted = [
            [mk[i][j] + (coeffs[-1] if i == j else Fraction(0)) for j in range(n)]
            for i in range(n)
        ]
        mk = [
            [sum(mat[i][t] * shifted[t][j] for t in range(n)) for j in range(n)]
            for i in range(n)
        ]
        trace = sum(mk[i][i] for i in range(n))
        coeffs.append(-trace / k)
    # ascending order: c_n, ..., c_1, 1
    return list(reversed(coeffs))


def _poly_trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def _poly_deriv(p):
    return _poly_trim([i * p[i] for i in range(1, len(p))] or [Fraction(0)])


def _poly_mod(a, b):
    """Remainder of a modulo b (ascending coefficients, exact)."""
    a = _poly_trim(a)
    b = _poly_trim(b)
    if len(b) == 1 and b[0] == 0:
        raise ZeroDivisionError
    while len(a) >= len(b) and not (len(a) == 1 and a[0] == 0):
        factor = a[-1] / b[-1]
        shift = len(a) - len(b)
        for i in range(len(b)):
            a[shift + i] -= factor * b[i]
        a = _poly_trim(a)
    return a


def sturm_sequence(p):
    seq = [_poly_trim(p), _poly_deriv(p)]
    while True:
        r = _poly_mod(seq[-2], seq[-1])
        r = _poly_trim([-c for c in r])
        if len(r) == 1 and r[0] == 0:
            break
        seq.append(r)
        if len(r) == 1:
            break
    return seq


def _poly_eval(p, x):
    acc = Fraction(0)
    for c in reversed(p):
        acc = acc * x + c
    return acc


def _sign_variations(seq, x):
    signs = []
    for p in seq:
        v = _poly_eval(p, x)
        if v > 0:
            signs.append(1)
        elif v < 0:
            signs.append(-1)
    return sum(1 for a, b in zip(signs, signs[1:]) if a != b)


def _poly_gcd(a, b):
    a, b = _poly_trim(a), _poly_trim(b)
    while not (len(b) == 1 and b[0] == 0):
        a, b = b, _poly_mod(a, b)
    lead = a[-1]
    return [c / lead for c in a]


def _poly_div_exact(a, b):
    a = _poly_trim(a)
    b = _poly_trim(b)
    q = [Fraction(0)] * max(1, len(a) - len(b) + 1)
    while len(a) >= len(b) and not (len(a) == 1 and a[0] == 0):
        factor = a[-1] / b[-1]
        shift = len(a) - len(b)
        q[shift] = factor
        for i in range(len(b)):
            a[shift + i] -= factor * b[i]
        a = _poly_trim(a)
    return _poly_trim(q)


def squarefree_factors(p):
    """Yun's squarefree factorisation: list of (factor, multiplicity).

    Each factor is squarefree, factors are pairwise coprime, and
    p = prod factor**multiplicity up to a constant.
    """
    p = _poly_trim(p)
    lead = p[-1]
    p = [c / lead for c in p]
    if len(p) == 1:
        return []
    a0 = _poly_gcd(p, _poly_deriv(p))
    b = _poly_div_exact(p, a0)
    c = _poly_div_exact(_poly_deriv(p), a0)
    d = _poly_trim([x - y for x, y in zip(
        c + [Fraction(0)] * len(b), _poly_deriv(b) + [Fraction(0)] * len(c))])
    out = []
    mult = 1
    while len(b) > 1:
        a = _poly_gcd(b, d)
        if len(a) > 1:
            out.append((a, mult))
        b = _poly_div_exact(b, a)
        c = _poly_div_exact(d, a)
        d = _poly_trim([x - y for x, y in zip(
            c + [Fraction(0)] * len(b),
            _poly_deriv(b) + [Fraction(0)] * len(c))])
        mult += 1
    return out


class SpectrumExact:
    """Eigenvalue counting with multiplicity, exact."""

    def __init__(self, mat):
        self.n = len(mat)
        self.poly = charpoly(mat)
        self.trace = sum(mat[i][i] for i in range(self.n))
        self.max_diag = max(mat[i][i] for i in range(self.n))
        self.parts = []  # (factor, sturm seq, multiplicity)
        for factor, mult in squarefree_factors(self.poly):
            self.parts.append((factor, sturm_sequence(factor), mult))

    def _distinct_greater(self, seq, x):
        big = self.trace + 1
        return _sign_variations(seq, x) - _sign_variations(seq, big)

    def _distinct_less(self, seq, x):
        big = self.trace + 1
        return _sign_variations(seq, -big) - _sign_variations(seq, x)

    def roots_greater(self, x):
        return sum(mult * self._distinct_greater(seq, x)
                   for _factor, seq, mult in self.parts)

    def roots_equal(self, x):
        return sum(mult for factor, _seq, mult in self.parts
                   if _poly_eval(factor, x) == 0)

    def roots_less(self, x):
        # Sturm variations at a root count it as <= x; subtract the
        # exact multiplicity at x to get the strict count.
        return sum(mult * self._distinct_less(seq, x)
                   for _factor, seq, mult in self.parts) - self.roots_equal(x)

    def lambda_max_bracket(self, steps=30):
        lo = self.max_diag  # lmax >= max diagonal entry
        hi = self.trace     # lmax <= trace (PSD)
        if self.roots_greater(hi) > 0:
            hi = hi + 1
        for _ in range(steps):
            mid = (lo + hi) / 2
            if self.roots_greater(mid) >= 1:
                lo = mid
            else:
                hi = mid
        return lo, hi

    def lambda_min_bracket(self, steps=30):
        lo = Fraction(0)
        hi = self.trace / self.n  # lmin <= mean eigenvalue
        for _ in range(steps):
            mid = (lo + hi) / 2
            if self.roots_less(mid) >= 1:
                hi = mid
            else:
                lo = mid
        return lo, hi


@lru_cache(maxsize=None)
def _spectra(m, n, kind):
    """List of (count, SpectrumExact, gram tuple) for the census."""
    out = []
    for g, cnt in gram_census(m, n, kind).items():
        out.append((cnt, SpectrumExact(gram_matrix(g, n, kind)), g))
    return tuple(out)


# ---------------------------------------------------------------- tails
def prob_smax_gt(m, n, c, kind="rademacher"):
    """Exact P(s_max > c) for rational c >= 0."""
    c = Fraction(c)
    total = census_total(m, n, kind)
    bad = sum(cnt for cnt, sp, _ in _spectra(m, n, kind)
              if sp.roots_greater(c * c) >= 1)
    return Fraction(bad, total)


def prob_smin_lt(m, n, c, kind="rademacher"):
    """Exact P(s_min < c) for rational c > 0."""
    c = Fraction(c)
    total = census_total(m, n, kind)
    bad = sum(cnt for cnt, sp, _ in _spectra(m, n, kind)
              if sp.roots_less(c * c) >= 1)
    return Fraction(bad, total)


def det_bareiss(mat):
    """Exact integer determinant (Bareiss fraction-free elimination)."""
    n = len(mat)
    a = [row[:] for row in mat]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if a[k][k] == 0:
            swap = next((i for i in range(k + 1, n) if a[i][k] != 0), None)
            if swap is None:
                return 0
            a[k], a[swap] = a[swap], a[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                a[i][j] = (a[i][j] * a[k][k] - a[i][k] * a[k][j]) // prev
        prev = a[k][k]
        for i in range(k + 1, n):
            a[i][k] = 0
    return sign * a[n - 1][n - 1]


def gram_int_matrix(g, n):
    idx = _upper_index(n)
    pos = {pair: k for k, pair in enumerate(idx)}
    return [[g[pos[(min(i, j), max(i, j))]] for j in range(n)]
            for i in range(n)]


def prob_singular(m, n, kind="rademacher"):
    """P(det G = 0) via integer Bareiss determinant of the Gram matrix."""
    total = census_total(m, n, kind)
    bad = sum(cnt for g, cnt in gram_census(m, n, kind).items()
              if det_bareiss(gram_int_matrix(g, n)) == 0)
    return Fraction(bad, total)


def expected_lambda_max_bracket(m, n, kind="rademacher", steps=26):
    total = census_total(m, n, kind)
    lo = hi = Fraction(0)
    for cnt, sp, _ in _spectra(m, n, kind):
        a, b = sp.lambda_max_bracket(steps)
        lo += cnt * a
        hi += cnt * b
    return lo / total, hi / total


def expected_lambda_min_bracket(m, n, kind="rademacher", steps=26):
    total = census_total(m, n, kind)
    lo = hi = Fraction(0)
    for cnt, sp, _ in _spectra(m, n, kind):
        a, b = sp.lambda_min_bracket(steps)
        lo += cnt * a
        hi += cnt * b
    return lo / total, hi / total


def prob_kappa_gt(m, n, c, kind="rademacher", steps=24):
    """(exact P(kappa > c), exact P(kappa == c)).

    kappa > c iff lambda_max > c^2 lambda_min.  Bisection brackets
    decide almost every state; the remaining ones (typically exact
    equality, an atom of the discrete distribution) are decided by
    the resultant test ``kappa_relation_exact``.
    """
    c = Fraction(c)
    total = census_total(m, n, kind)
    yes = eq = 0
    for cnt, sp, _ in _spectra(m, n, kind):
        if sp.poly[0] == 0:
            yes += cnt  # singular: kappa = infinity > c
            continue
        lmax_lo, lmax_hi = sp.lambda_max_bracket(steps)
        lmin_lo, lmin_hi = sp.lambda_min_bracket(steps)
        if lmax_lo > c * c * lmin_hi:
            yes += cnt
        elif lmax_hi < c * c * lmin_lo:
            pass
        else:
            rel = kappa_relation_exact(sp, c)
            if rel > 0:
                yes += cnt
            elif rel == 0:
                eq += cnt
    return Fraction(yes, total), Fraction(eq, total)


def _det_fraction(mat):
    n = len(mat)
    a = [row[:] for row in mat]
    det = Fraction(1)
    for k in range(n):
        piv = next((i for i in range(k, n) if a[i][k] != 0), None)
        if piv is None:
            return Fraction(0)
        if piv != k:
            a[k], a[piv] = a[piv], a[k]
            det = -det
        det *= a[k][k]
        for i in range(k + 1, n):
            factor = a[i][k] / a[k][k]
            for j in range(k, n):
                a[i][j] -= factor * a[k][j]
    return det


def poly_resultant(a, b):
    """Resultant of two polynomials (ascending coefficients), exact."""
    a, b = _poly_trim(a), _poly_trim(b)
    da, db = len(a) - 1, len(b) - 1
    if da == 0:
        return a[0] ** db
    if db == 0:
        return b[0] ** da
    size = da + db
    rows = []
    for shift in range(db):
        row = [Fraction(0)] * size
        for i, coeff in enumerate(a):
            row[shift + i] = coeff
        rows.append(row)
    for shift in range(da):
        row = [Fraction(0)] * size
        for i, coeff in enumerate(b):
            row[shift + i] = coeff
        rows.append(row)
    return _det_fraction(rows)


def _interpolate(points):
    """Coefficients (ascending) of the polynomial through (x, y) points."""
    n = len(points)
    # Vandermonde solve, exact.
    mat = [[Fraction(x) ** j for j in range(n)] + [y] for x, y in points]
    for k in range(n):
        piv = next(i for i in range(k, n) if mat[i][k] != 0)
        mat[k], mat[piv] = mat[piv], mat[k]
        for i in range(n):
            if i != k and mat[i][k] != 0:
                factor = mat[i][k] / mat[k][k]
                for j in range(k, n + 1):
                    mat[i][j] -= factor * mat[k][j]
    return _poly_trim([mat[i][n] / mat[i][i] for i in range(n)])


def kappa_relation_exact(sp, c):
    """Return 1 if kappa > c, 0 if kappa == c, -1 if kappa < c.  Exact.

    R(x) = prod_{i,j} (x - (lambda_i - c^2 lambda_j)) is computed by
    interpolation of resultant_y(p(y), p(x + c^2 y)); kappa > c iff R
    has a positive root, kappa == c iff 0 is its largest root.
    Assumes G nonsingular.
    """
    c = Fraction(c)
    c2 = c * c
    p = sp.poly
    n = sp.n
    points = []
    for x in range(n * n + 1):
        # q(y) = p(x + c2 y)
        q = [Fraction(0)] * (n + 1)
        for j in range(n + 1):
            for k in range(j + 1):
                q[k] += p[j] * comb(j, k) * Fraction(x) ** (j - k) * c2 ** k
        points.append((x, poly_resultant(p, q)))
    r = _interpolate(points)
    big = sp.trace + c2 * sp.trace + 1
    positive = 0
    for factor, _mult in squarefree_factors(r):
        seq = sturm_sequence(factor)
        positive += (_sign_variations(seq, Fraction(0))
                     - _sign_variations(seq, big))
    if positive > 0:
        return 1
    if _poly_eval(r, Fraction(0)) == 0:
        return 0
    return -1


# ---------------------------------------------------------------- moments
def census_moments(m, n, kind="rademacher"):
    """Exact E[trace G], E[trace G^2], E[det G] from the census."""
    total = census_total(m, n, kind)
    _, _, scale = KINDS[kind]
    tr = tr2 = det = Fraction(0)
    for g, cnt in gram_census(m, n, kind).items():
        mat = gram_matrix(g, n, kind)
        tr += cnt * sum(mat[i][i] for i in range(n))
        tr2 += cnt * sum(mat[i][j] ** 2 for i in range(n) for j in range(n))
        det += cnt * scale ** n * det_bareiss(gram_int_matrix(g, n))
    return tr / total, tr2 / total, det / total


def expected_det_formula(m, n):
    """E det(A^T A) = m! / (m-n)! for centred unit-variance i.i.d. entries."""
    if m < n:
        return Fraction(0)
    return Fraction(factorial(m), factorial(m - n))


def expected_trace_sq_formula(m, n, kind="rademacher"):
    """E trace(G^2) = sum_ij E[G_ij^2].

    Diagonal: G_ii = sum_k a_ki^2, E[G_ii^2] = m*mu4 + m(m-1).
    Off-diagonal: E[G_ij^2] = m (only same-row terms survive).
    """
    _, _, mu4 = entry_moments(kind)
    diag = m * mu4 + m * (m - 1)
    return n * diag + n * (n - 1) * m


# ------------------------------------------------------------- structure
def prob_orthogonal_columns(m, n):
    """P(G = m I) for Rademacher (columns pairwise orthogonal)."""
    total = census_total(m, n)
    idx = _upper_index(n)
    target = tuple(m if i == j else 0 for i, j in idx)
    return Fraction(gram_census(m, n).get(target, 0), total)


def prob_rank_one(m, n):
    """P(lambda_max = m n) for Rademacher: all rows equal up to sign.

    lambda_max = trace iff G^2 = (trace) G for PSD G; checked exactly.
    """
    total = census_total(m, n)
    good = 0
    for g, cnt in gram_census(m, n).items():
        mat = gram_matrix(g, n)
        tr = sum(mat[i][i] for i in range(n))
        sq = [[sum(mat[i][t] * mat[t][j] for t in range(n))
               for j in range(n)] for i in range(n)]
        if all(sq[i][j] == tr * mat[i][j] for i in range(n) for j in range(n)):
            good += cnt
    return Fraction(good, total)


def sign_net_max(g, n, kind="rademacher"):
    """max over x in {+-1}^n of x^T G x / n (exact Fraction)."""
    mat = gram_matrix(g, n, kind)
    best = None
    for x in product((-1, 1), repeat=n):
        val = sum(x[i] * mat[i][j] * x[j] for i in range(n) for j in range(n))
        if best is None or val > best:
            best = val
    return best / n


def prob_net_ratio_ge(m, n, r, kind="rademacher"):
    """P(sign-net value >= r * lambda_max), exact.

    net >= r*lmax iff lmax <= net/r iff no eigenvalue exceeds net/r.
    """
    r = Fraction(r)
    total = census_total(m, n, kind)
    good = 0
    for cnt, sp, g in _spectra(m, n, kind):
        net = sign_net_max(g, n, kind)
        if sp.roots_greater(net / r) == 0:
            good += cnt
    return Fraction(good, total)


# ------------------------------------------------- dependence / anisotropy
def correlated_row_census(m, n):
    """Rows are eps*(1,...,1): rank one, s_max = sqrt(m n), s_min = 0.

    Returns (prob_smax_eq_sqrt_mn, prob_singular) computed by census
    over the 2^m sign choices rather than asserted.
    """
    idx = _upper_index(n)
    states = {tuple([0] * len(idx)): 1}
    for _ in range(m):
        new = {}
        for g, cnt in states.items():
            # row = (+1,...) or (-1,...): outer product is all-ones either way
            ng = tuple(a + 1 for a in g)
            new[ng] = new.get(ng, 0) + 2 * cnt
        states = new
    total = 2 ** m
    sing = 0
    rank_one = 0
    for g, cnt in states.items():
        mat = gram_matrix(g, n)
        sp = SpectrumExact(mat)
        if sp.poly[0] == 0:
            sing += cnt
        tr = sp.trace
        sq = [[sum(mat[i][t] * mat[t][j] for t in range(n))
               for j in range(n)] for i in range(n)]
        if all(sq[i][j] == tr * mat[i][j] for i in range(n) for j in range(n)):
            rank_one += cnt
    return Fraction(rank_one, total), Fraction(sing, total)


def duplicated_rows_prob_smax_gt(k, n, c):
    """m = 2k rows formed by duplicating k Rademacher rows.

    G_dup = 2 G_k, so s_max scales by sqrt(2): P(s_max > c) equals
    P(s_max(k rows) > c/sqrt(2)); computed exactly by comparing
    eigenvalues of G_k against c^2/2.
    """
    c = Fraction(c)
    total = census_total(k, n)
    bad = sum(cnt for cnt, sp, _ in _spectra(k, n, "rademacher")
              if sp.roots_greater(c * c / 2) >= 1)
    return Fraction(bad, total)


def column_scaled_prob_smax_gt(m, scales, c):
    """Rademacher entries with column j scaled by scales[j] (integers).

    Census over row types (eps_1*s_1, ..., eps_n*s_n); exact tail.
    """
    n = len(scales)
    idx = _upper_index(n)
    updates = []
    for eps in product((-1, 1), repeat=n):
        row = tuple(e * s for e, s in zip(eps, scales))
        updates.append(tuple(row[i] * row[j] for i, j in idx))
    states = {tuple([0] * len(idx)): 1}
    for _ in range(m):
        new = {}
        for g, cnt in states.items():
            for u in updates:
                ng = tuple(a + b for a, b in zip(g, u))
                new[ng] = new.get(ng, 0) + cnt
        states = new
    c = Fraction(c)
    bad = 0
    for g, cnt in states.items():
        sp = SpectrumExact(gram_matrix(g, n))
        if sp.roots_greater(c * c) >= 1:
            bad += cnt
    return Fraction(bad, 2 ** (m * n))
