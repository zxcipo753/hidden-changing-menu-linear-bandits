#!/usr/bin/env python3
"""Standalone reproducible checks and a counted oracle for the manuscript.

Python 3.8+, standard library only. Run python3 verify.py, optionally with --demo.
No numerical simulation is used to infer a universal bound.
"""

import argparse
import math
import random
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import exp, fsum, isclose, log, pi, sqrt


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def close(x, y, message):
    check(math.isclose(x, y, abs_tol=2e-11, rel_tol=2e-11), f"{message}: {x} != {y}")


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def norm(x):
    m = max((abs(a) for a in x), default=0.0)
    if not m:
        return 0.0
    return float(m) * math.hypot(*(a / m for a in x))


def unit(x):
    """Return L2 unit direction, rescaled by max |x_i| to avoid overflow."""
    m = max((abs(a) for a in x), default=0.0)
    if not m:
        return (1.0,) + (0.0,) * (len(x) - 1)
    s = tuple(a / m for a in x)
    n = math.hypot(*s)
    return tuple(a / n for a in s)


def parameters(d, T, B):
    if d < 2 or T < d * d or B < T:
        raise ValueError("Require d >= 2, T >= d^2, B >= T")
    # Stable even for d much larger than log B. At very small d the
    # floating-point radius can round to one. Exact checks below avoid this.
    rho = math.sqrt(-math.expm1(-2 * math.log(128 * B) / (d - 1)))
    s = min(1.0, d / (rho * math.sqrt(T))) / 8
    return rho, s


def upper_factor(P):
    """Positive upper triangular C with P = C^T C."""
    d = len(P)
    C = [[0.0] * d for _ in P]
    for i in range(d):
        for j in range(i, d):
            b = P[i][j] - sum(C[k][i] * C[k][j] for k in range(i))
            C[i][j] = math.sqrt(b) if j == i else b / C[i][i]
    return C


def solve(C, b, transpose=False):
    d = len(b)
    y = [0.0] * d
    for i in range(d) if transpose else reversed(range(d)):
        t = (
            sum(C[j][i] * y[j] for j in range(i))
            if transpose
            else sum(C[i][j] * y[j] for j in range(i + 1, d))
        )
        y[i] = (b[i] - t) / C[i][i]
    return tuple(y)


def update(P, b, x, reward):
    for i, xi in enumerate(x):
        b[i] += xi * reward
        for j, xj in enumerate(x):
            P[i][j] += xi * xj


def append_row(C, x):
    """In-place Givens QR update: new C^T C = old C^T C + x x^T."""
    row = list(x)
    for i in range(len(row)):
        length = math.hypot(C[i][i], row[i])
        co, si = C[i][i] / length, row[i] / length
        C[i][i] = length
        for j in range(i + 1, len(row)):
            a, b = C[i][j], row[j]
            C[i][j], row[j] = co * a + si * b, co * b - si * a


def _is_exact(x):
    return isinstance(x, (int, F)) and not isinstance(x, bool)


def selector(u, v, rho):
    """Half-space menu selector maximizing <u, x> over {rho B_2} union {v}.

    Rescales any nonzero query u by max_i |u_i| before the dot product and norm
    so extreme finite vectors (such as 1.4e308) neither overflow nor underflow.
    When u, v, and rho are exact integers or Fractions, evaluates the strict
    half-space condition with an exact rational polynomial test; in floating-
    point mode, exact boundary ties follow IEEE-754 rounding of rho and u/||u||_inf.
    """
    m = max((abs(a) for a in u), default=0)
    if not m:
        return tuple(float(rho) * w for w in unit(u))
    if all(_is_exact(a) for a in u) and all(_is_exact(b) for b in v) and _is_exact(rho):
        uv = sum(F(a) * F(b) for a, b in zip(u, v))
        uu = sum(F(a) * F(a) for a in u)
        r = F(rho)
        hit = (uv > 0 and uv * uv > r * r * uu) if r >= 0 else (uv >= 0 or uv * uv < r * r * uu)
    else:
        s = tuple(a / m for a in u)
        hit = dot(s, v) > float(rho) * math.hypot(*s)
    if hit:
        return v
    return tuple(float(rho) * w for w in unit(u))


class HiddenGame:
    """Test harness for the reward-adaptive spike with triangular whitening.

    Give a policy only query(u) and play(i). The latter accepts a zero-based
    index into this round's replies and returns only the noisy reward.
    A fresh menu is fixed on initialization and immediately after each play.
    Other attributes are for post-run diagnostics. This is a floating-point
    reference implementation, recomputing the factor for readability.
    """

    def __init__(self, theta, T, B=None, seed=0):
        self.theta = tuple(theta)
        if not norm(theta) <= 1:
            raise ValueError("Parameter outside the unit ball")
        self.d = d = len(theta)
        self.T, self.B = T, T if B is None else B
        self.rho, self.s = parameters(d, T, self.B)
        self.P = [[(d / self.s**2 if i == j else 0.0) for j in range(d)] for i in range(d)]
        self.b = [0.0] * d
        self.rng = random.Random(seed)
        self.rounds = self.calls = self.hits = 0
        self.regret = 0.0
        self._begin()

    def _begin(self):
        self._replies = []
        if self.rounds == self.T:
            return
        C = upper_factor(self.P)
        # C(theta - m) = C theta - C^{-T} b.
        offset = solve(C, self.b, transpose=True)
        self._v = unit(tuple(dot(row, self.theta) - a for row, a in zip(C, offset)))

    def query(self, u):
        if self.rounds >= self.T or self.calls >= self.B - (self.T - self.rounds - 1):
            raise RuntimeError("No further query available this round")
        if len(u) != self.d or not all(map(math.isfinite, u)):
            raise ValueError("Invalid direction")
        x = selector(u, self._v, self.rho)
        self.calls += 1
        self.hits += int(x is self._v)
        self._replies.append(x)
        return x

    def play(self, i=0):
        if not 0 <= i < len(self._replies):
            raise RuntimeError("Play must be a current reply")
        x = self._replies[i]
        mean = dot(x, self.theta)
        y = mean + self.rng.gauss(0, 1)
        self.regret += max(self.rho * norm(self.theta), dot(self._v, self.theta)) - mean
        self.rounds += 1
        update(self.P, self.b, x, y)
        self._begin()
        return y


def sample_policy(d, T, B, query, play, seed=1):
    """Gaussian batch policy using only callbacks. O(q*d^2) work per round."""
    rng = random.Random(seed)
    q = B // T
    C = [[float(i == j) for j in range(d)] for i in range(d)]
    b = [0.0] * d
    beta = 1 + math.sqrt(d * math.log1p(T / d) + 2 * math.log(T))
    scale = beta / math.sqrt(1 + math.log(q))
    widths, logdet = 0.0, 0.0
    for _ in range(T):
        mean = solve(C, solve(C, b, transpose=True))
        score = -math.inf
        for j in range(q):
            eps = solve(C, tuple(rng.gauss(0, 1) for _ in range(d)))
            u = tuple(h + scale * g for h, g in zip(mean, eps))
            x = query(u)
            if dot(u, x) > score:
                score, chosen, index = dot(u, x), x, j
        y = play(index)
        w2 = norm(solve(C, chosen, transpose=True)) ** 2
        check(0 <= w2 <= 1 + 1e-12, "leverage")
        widths += w2
        logdet += math.log1p(w2)
        append_row(C, chosen)
        for i in range(d):
            b[i] += chosen[i] * y
    close(logdet, 2 * sum(math.log(C[i][i]) for i in range(d)), "log determinant")
    check(widths <= 2 * logdet + 1e-10 <= 2 * d * math.log1p(T / d) + 1e-9, "potential")


def exact_numerics():
    # Integrated transfer, using pi < 22/7 and squaring nonnegative rational quantities.
    c = F(79, 100)
    check(c * c < F(7, 11), "lower bound on sqrt(2/pi)")
    check(
        (c - F(1, 8)) ** 2 > F(65, 64) * (F(1, 4) + F(1, 8) + F(1, 4)) ** 2,
        "strict integrated transfer margin",
    )
    check(2 * F(1, 16) == F(1, 8) and F(1, 8) * F(1, 4) == F(1, 32), "charges")
    check((F(1, 4) - F(1, 8)) ** 2 / 4 == F(1, 256), "probability corollary")
    # For odd d=2k+3, the coordinate density is proportional to (1-x^2)^k.
    # Antiderivative evaluated in exact arithmetic, including both endpoints.
    count = 0
    for k in range(12):

        def integral(r, k=k):
            return sum(
                (-1) ** j * math.comb(k, j) * r ** (2 * j + 1) / F(2 * j + 1)
                for j in range(k + 1)
            )

        full = integral(F(1))
        for r in [F(j, 32) for j in range(33)] + [F(99999, 100000)]:
            cap = (full - integral(r)) / (2 * full)
            bound = (1 - r * r) ** (k + 1) / 2
            check(0 <= cap <= bound, "exact cap integral")
            check((cap == bound) == (r in (0, 1)), "cap endpoint equality")
            count += 1
        # Exact exponent at the prescribed radius when 128B is a perfect power.
        h = F(1, 128**2)
        B = 128 ** (2 * k + 1)
        check(h ** (k + 1) / 2 == F(1, 256 * B), "exact cap budget")
    for i in range(201):
        r = i / 200
        check(math.acos(r) / math.pi <= math.sqrt(1 - r * r) / 2 + 1e-15, "circle cap")
    margin = (math.sqrt(2 / math.pi) - 1 / 8) / math.sqrt(65 / 64) - 3 / 8
    print(f"PASS cap integrals ({count} exact), circle and transfer: {margin:.10f} > 0.25")


def exact_posterior():
    # A non-diagonal rational example. A single row x added to I gives
    # positive triangular C with rational entries. Swapping C and C^T fails.
    x = (F(5, 12), F(65, 144))
    c, h = F(13, 12), F(25, 144)
    P = ((1 + x[0] ** 2, x[0] * x[1]), (x[0] * x[1], 1 + x[1] ** 2))
    check(P == ((c * c, c * h), (c * h, c * c + h * h)), "factor orientation")
    det = P[0][0] * P[1][1] - P[0][1] ** 2
    check(det == c**4 == 1 + dot(x, x), "rank-one determinant")
    y = F(-7, 5)
    m = tuple(xi * y / det for xi in x)
    check(all(dot(row, m) == xi * y for row, xi in zip(P, x)), "normal equations")

    def quad(b):
        return dot(b, b) + (y - dot(b, x)) ** 2

    for b in product((F(-1, 3), F(0), F(1, 2)), repeat=2):
        r, t = b[0] - m[0], b[1] - m[1]
        check(
            quad(b) - quad(m) == (c * r + h * t) ** 2 + (c * t) ** 2,
            "Gaussian square completion",
        )
    C = upper_factor(P)
    close(C[0][1], float(h), "numeric triangular factor")
    R = [[1.0, 0.0], [0.0, 1.0]]
    append_row(R, x)
    for i, j in product(range(2), repeat=2):
        close(R[i][j], C[i][j], "QR update with known rational factor")
    for z, target in zip(solve(C, solve(C, [float(t * y) for t in x], True)), m):
        close(z, float(target), "numeric posterior mean")
    # Exhaust the integer triangular factors on this grid. Both trace bounds
    # become equalities exactly for isotropic precision.
    count = 0
    for i, j, k in product(range(1, 10), range(1, 10), range(-6, 7)):
        tr = i * i + j * j + k * k
        lhs = ((F(1, i) + F(1, j)) / 2) ** 2
        invtrace = F(tr, i * i * j * j)
        check(lhs >= F(1, i * j) >= F(2, tr), "triangular AM-GM")
        check(invtrace >= F(4, tr), "inverse trace")
        check(
            (lhs == F(2, tr)) == (invtrace == F(4, tr)) == (i == j and k == 0),
            "isotropic equality",
        )
        count += 1
    print(f"PASS exact Gaussian completion and {count} precision factors")


class ZeroNoise:
    @staticmethod
    def gauss(mu, sigma):
        return 0.0


def axis_run(coeff, policy, q):
    """Exact reference versus floating-point actual game, through first hit.

    d=3, T=9, B=9q, theta=rho*coeff. Reference plays are signed axes
    of length rho. Thus P is diagonal and the natural parameter is rho*h.
    Squared z coordinates divided by rho^2 and all rewards are rational.
    The q=2 policy chooses its second query from the first response.
    """
    T, B = 9, 9 * q
    r2 = 1 - F(1, 128 * B)
    r = math.sqrt(r2)
    game = HiddenGame([r * float(c) for c in coeff], T, B)
    game.rng = ZeroNoise()
    close(game.rho, r, "radius")
    close(game.s, 1 / 8, "linear regime")
    P = [F(192)] * 3
    h = [F(0)] * 3
    last = F(0)
    for t in range(T):
        score = [p * c - y for p, c, y in zip(P, coeff, h)]
        z2 = [b * b / p for b, p in zip(score, P)]
        total = sum(z2)
        if not total:  # convention at exactly zero
            score, z2, total = (1, 0, 0), (1, 0, 0), 1
        for k, v in enumerate(game._v):
            close(v * v, float(z2[k] / total), "conditional direction")
            check(abs(v) < 1e-12 or v * score[k] > 0, "sign of direction")
        action = policy[t % 3] * (-1 if last < 0 else 1)
        replies = []
        for j in range(q):
            i = max(0, abs(action) - 1)
            sign = -1 if action < 0 else 1
            direction = tuple((int(action != 0) * sign if k == i else 0) for k in range(3))
            hit = bool(action and sign * score[i] > 0 and z2[i] > r2 * total)
            reply = game.query(direction)
            check(game.calls == t * q + j + 1, "call counter at first difference")
            check(game.hits == int(hit), "exact first-hit decision")
            if hit:
                close(norm(reply), 1.0, "exposed vertex norm")
                return (t, j)
            for k, v in enumerate(reply):
                close(v, r * sign if i == k else 0.0, "identical decoy responses")
            replies.append((i, sign))
            action = (1 + (i + 1) % 3) * (-1 if reply[i] < 0 else 1)
        idx = (t + int(last > 0)) % q
        i, sign = replies[idx]
        last = sign * r2 * coeff[i]
        close(game.play(idx), float(last), "identical reward")
        P[i] += r2
        h[i] += sign * last
        check(sum(P) == 3 * 192 + (t + 1) * r2, "exact trace budget")
    check(game.rounds == T and game.calls == B, "complete coupled transcript")
    if policy == (-1, -1, -1) and q == 1 and coeff == (F(1, 4), 0, 0):
        # v=e1 forever. Playing -rho e1 attains the worst loss in this menu.
        close(game.regret, T * (r + float(r2)) / 4, "exact worst play in every round")
    return None


def check_transcripts():
    # Critical equality with a rational unit vector, both sides of the boundary,
    # and the zero query. All values in the comparison are rational.
    for u in [
        (F(3), F(4)),
        (F(3) - F(1, 10**6), F(4)),
        (F(3) + F(1, 10**6), F(4)),
        (F(0), F(0)),
        (F(-3), F(4)),
    ]:
        v, r = (1, 0), F(3, 5)
        is_hit = u[0] > 0 and u[0] ** 2 > r * r * dot(u, u)
        x = selector(u, v, float(r))
        check((x is v) == is_hit, "strict comparison and tie")
        close(float(dot(u, x)), max(float(dot(u, v)), float(r) * norm(u)), "support")
    # Exact boundary tie on Pythagorean triple 29^2 + 420^2 = 421^2 (rational exact test),
    # and extreme-magnitude finite query stability without float overflow.
    check(
        selector((29, 420), (1, 0), F(29, 421)) != (1, 0),
        "exact Pythagorean tie returns ball point",
    )
    check(
        selector((F(29) + F(1, 10**9), F(420)), (1, 0), F(29, 421)) == (1, 0),
        "strict Pythagorean crossing",
    )
    extreme = HiddenGame((-1.0, 0.0), 4).query((1.4e308, 1.4e308))
    check(all(math.isfinite(val) for val in extreme), "extreme query must not overflow")
    close(norm(extreme), parameters(2, 4, 4)[0], "extreme query norm equals rho")
    extreme_hit = HiddenGame((1.0, 0.0), 4).query((1.4e308, 1.0))
    check(extreme_hit == (1.0, 0.0), "extreme query alignment still detects exposed spike")
    patterns = [
        (F(1, 4), 0, 0),
        (0, F(-1, 3), 0),
        (0, 0, 0),
        (F(1, 3), F(-1, 4), F(1, 5)),
        (F(1, 3), F(1, 102), 0),
    ]
    # Exact replay over every period-three axis rule in this finite family.
    totals = [0, 0, 0]
    for q in (1, 2):
        for coeff in patterns:
            for p in product(range(-3, 4), repeat=3):
                where = axis_run(coeff, p, q)
                totals[0 if where is None else 1 + where[1]] += 1
    check(all(totals), "exercise miss, first and second query discoveries")
    print(
        "PASS {} axis histories: {} no hit, {} first-call hits, {} second-call hits".format(
            sum(totals), *totals
        )
    )


def exact_comparison():
    # Exhaust all nonempty submenus of a small diamond plus its center.
    # Taking a convex hull preserves all support scores. The two comparisons
    # use different maximizing directions, with first-index tie resolution.
    pts = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)]
    queries = list(product((-1, 0, 1), repeat=2))
    tested = tight = 0
    for n in range(1, len(pts) + 1):
        for K in combinations(pts, n):
            answers = [(u, max(K, key=lambda x: dot(u, x))) for u in queries]
            for theta in pts:
                optimum = max(dot(theta, x) for x in K)
                # Exact finite-law analogue of the independent-copy inequality, taking V=diag(2,3).
                optimistic = [(u, x) for u, x in answers if dot(u, x) >= optimum]
                gaps = a2 = w2 = 0
                for u, x in answers:
                    gap = optimum - dot(theta, x)
                    gaps += gap
                    a2 += 2 * (u[0] - theta[0]) ** 2 + 3 * (u[1] - theta[1]) ** 2
                    w2 += F(x[0] ** 2, 2) + F(x[1] ** 2, 3)
                    for g, y in optimistic:
                        first = dot(g, y) - dot(theta, x)
                        second = dot(g, y) - dot(u, y) + dot(u, x) - dot(theta, x)
                        check(0 <= gap <= first <= second, "independent copy inequality")
                        tested += 1
                        tight += int(gap == first == second and gap > 0)
                check(
                    (len(optimistic) * gaps) ** 2 <= 9 * a2 * w2 * len(answers) ** 2,
                    "averaged finite-law inequality",
                )
    check(tight > 0, "positive-gap equality cases")
    print(f"PASS {tested} exact optimistic comparisons, {tight} positive-gap equalities")


def numerical_bounds():
    tail = lambda x: math.erfc(x / math.sqrt(2)) / 2
    p0 = -math.expm1(-tail(1))
    check(0.146 < p0 < 0.147, "optimism constant")
    previous = 0.0
    for q in list(range(1, 512)) + [10**k for k in (3, 5, 10, 30, 60, 100, 200)]:
        z = math.sqrt(1 + math.log(q))
        p = tail(z)
        check(q * p >= previous, "scaled Gaussian upper tail")
        previous = q * p
        check(-math.expm1(q * math.log1p(-p)) >= p0, "batch probability")
        check(
            p >= z / (1 + z * z) * math.exp(-z * z / 2) / math.sqrt(2 * math.pi), "Mills bound"
        )
    regimes = set()
    count = 0
    for d in (2, 3, 5, 8, 31, 64, 128, 1000, 10000, 10**8):
        for T in (d * d, d**3, d**4, d**7):
            for B in (T, 2 * T - 1, 2 * T, T**3, T * 2 ** min(2048, 2 * d)):
                rho, s = parameters(d, T, B)
                gamma = s * s * rho * rho * T / (d * d)
                check(0 < rho <= 1 and 0 < s <= 1 / 8, "parameter support")
                check(gamma <= 1 / 64 + 1e-14, "precision budget")
                check(
                    1 / rho + 1e-12 >= max(1, math.sqrt((d - 1) / (2 * math.log(128 * B)))),
                    "log simplification",
                )
                regimes.add(s == 1 / 8)
                check(
                    math.log(128 * B) <= math.log(256 * T) + math.log(B // T) + 1e-12,
                    "floor in budget",
                )
                if s < 1 / 8:
                    close(gamma, 1 / 64, "tight precision budget")
                count += 1
    check(regimes == {False, True}, "both rate regimes")
    print(f"PASS {count} budget cases, Gaussian optimism p0={p0:.10f}")


def test_policy(d, T, B, seed):
    _, s = parameters(d, T, B)
    theta = tuple((-1) ** i * s / math.sqrt(d) for i in range(d))
    game = HiddenGame(theta, T, B, seed)
    sample_policy(d, T, B, game.query, game.play, seed + 1)
    check(game.calls == T * (B // T) <= B and game.rounds == T, "algorithm query count")
    check(-1e-10 <= game.regret <= 2 * T * s + 1e-10, "regret range")
    return game


def check_interface():
    g = HiddenGame((0.5, 0.0), 4)

    def must_fail(fn):
        try:
            fn()
        except RuntimeError:
            return
        raise AssertionError("Invalid play or call accepted")

    must_fail(lambda: g.play())
    for k in range(4):
        g.query((1.0, 0.0))
        must_fail(lambda: g.query((0.0, 1.0)))
        must_fail(lambda: g.play(1))
        g.play()
    must_fail(lambda: g.query((1.0, 0.0)))
    check(g.calls == 4 and g.hits == 4, "repeated hit and enforced budget")
    for d, T, B in [(2, 4, 4), (3, 16, 37), (7, 49, 49), (9, 90, 360), (15, 225, 225)]:
        test_policy(d, T, B, 97)
    print("PASS query/play restrictions, multi-query sampling and determinant updates")


def toy(d, rho, horizon=3, s=0.8):
    """Uniform sign cube, aligned spike, ball. Discrete symmetric query set.
    Finite game tree evaluated in double precision. A hit identifies the state.
    """
    states = tuple(tuple(a / sqrt(d) for a in z) for z in product((-1, 1), repeat=d))
    queries = [
        tuple(a / sqrt(sum(b * b for b in z)) for a in z)
        for z in product((-1, 0, 1), repeat=d)
        if any(z)
    ]
    table = [tuple(dot(u, v) for v in states) for u in queries]
    n = len(states)

    @lru_cache(None)
    def solve(t, p):
        if t == 0 or max(p) == 1.0:
            return 0.0, 0, 0.0, 0.0
        best = (float("inf"),)
        seen = set()
        for row, u in zip(table, queries):
            k = sum(x != 0 for x in u)
            if t == horizon and k in seen:
                continue
            seen.add(k)
            miss = [i for i in range(n) if row[i] <= rho + 1e-12 and p[i] > 0]
            gap = s * fsum(p[i] * (1 - rho * row[i]) for i in miss)
            value, hit, info = gap, 1 - fsum(p[i] for i in miss), 0.0
            info -= fsum(p[i] * log(p[i]) for i in range(n) if i not in miss and p[i] > 0)
            for y in (-1, 1):
                joint = [0.0] * n
                for i in miss:
                    joint[i] = 0.5 * p[i] * (1 + y * s * rho * row[i])
                mass = fsum(joint)
                if mass > 0:
                    info += fsum(joint[i] * log(joint[i] / (mass * p[i])) for i in miss)
                    if t > 1:
                        value += mass * solve(t - 1, tuple(x / mass for x in joint))[0]
            if value < best[0] - 1e-12:
                best = (
                    value,
                    sum(x != 0 for x in u),
                    hit,
                    gap**2 / info if info > 0 else float("inf"),
                )
        return best

    return solve(horizon, (1.0 / n,) * n)


def finite_games():
    print("aligned cube, T=3: d radius  minimax  probe_support  P(hit)  first_gap^2/MI")
    for d in (2, 3, 4):
        for r in (0.40, 0.62, 0.76, 0.90):
            regret, k, hit, ratio = toy(d, r)
            print(f"{d} {r:.2f} {regret:9.5f} {k:5d} {hit:13.4f} {ratio:10.5f}")
            reference = {
                2: [(1, 0.51314), (1, 0.57536), (2, 1.38093), (2, 1.41218)],
                3: [(1, 0.49238), (2, 1.31643), (2, 1.34272), (3, 1.84374)],
                4: [(1, 0.48000), (2, 1.30083), (3, 1.83998), (4, 2.05361)],
            }
            expect_k, expect_r = reference[d][(0.40, 0.62, 0.76, 0.90).index(r)]
            assert (
                k == expect_k
                and abs(regret - expect_r) < 0.000006
                and abs(hit - 2.0 ** (-k)) < 1.0e-12
                and ratio > 0
            )
            if d == 4 and r == 0.4:
                # One missed axis reveals its sign and the opposite axis wins.
                # First-round gap conditional on a miss = .8 * (1+.4/2).
                assert isclose(regret, 0.48)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def times(s, u):
    return tuple(s * x for x in u)


def sub(a, b):
    return add(a, times(-1, b))


def n2(u):
    return dot(u, u)


def residual(b, basis):
    for v in basis:
        b = sub(b, times(dot(b, v) / n2(v), v))
    return b


def rounded_checks():
    r, alpha = F(1, 12), F(2, 5)
    eta = r / 8
    directions = [
        (F(1), F(0), F(0)),
        (F(0), F(1), F(0)),
        (F(0), F(0), F(1)),
        (F(3, 5), F(4, 5), F(0)),
        (F(4, 5), F(0), F(3, 5)),
        (F(0), F(5, 13), F(12, 13)),
    ]
    directions += [times(-1, u) for u in directions]
    b = (F(2, 3), F(2, 3), F(1, 3))
    assert n2(b) == 1 and all(n2(f) == 1 for f in directions)
    hits = misses = 0
    for path in product(directions, repeat=3):
        basis = []
        for j, f in enumerate(path):
            a = residual(b, basis)
            perturb = times(r / 8, directions[j])
            v = add(times(alpha, a), perturb)
            if dot(v, f) + eta > r:
                x = add(v, times(eta, f))
                assert n2(x) > r * r and n2(x) <= 1
                recovered = times(1 / eta, sub(x, v))
                assert recovered == f
                orth = residual(recovered, basis)
                assert n2(orth) > 0
                basis.append(orth)
                loss = n2(a) - n2(residual(b, basis))
                assert loss == dot(a, f) ** 2 / n2(orth)
                assert loss >= dot(a, f) ** 2 >= (r / (2 * alpha)) ** 2
                hits += 1
            else:
                x = times(r, f)
                assert n2(x) == r * r and dot(f, x) >= dot(f, v) + eta
                misses += 1
    # Exact equality of the decoy and rounded support scores at the boundary.
    f = directions[0]
    assert dot(f, times(r - eta, f)) + eta == r
    assert hits and misses
    print(f"rounded replies and projection identities: {hits} hits, {misses} misses")


def maximizer(u, menu):
    return max(menu, key=lambda x: dot(u, x))


def fixed_step_checks():
    z0 = (F(0), F(0))
    pts = [z0, (F(1), F(0)), (F(0), F(1)), (F(3, 5), F(-4, 5))]
    pts.extend(times(-1, p) for p in pts[1:4])
    menus = [pts, pts[:3], pts[2:5], pts[4:], pts[1:2], pts[:1]]
    tested = 0
    # W=diag(3,4), V=diag(2,3), W-V=I.
    V_inv = lambda x: (x[0] / 2, x[1] / 3)
    W_inv = lambda x: (x[0] / 3, x[1] / 4)
    W = lambda x: (3 * x[0], 4 * x[1])
    for mu, theta, z, menu in product(pts, pts, pts, menus):
        e = sub(theta, mu)
        X0 = maximizer(add(mu, z), menu)
        X = maximizer(add(theta, z), menu)
        J = dot(add(mu, z), sub(X0, X))
        assert J >= 0 and dot(e, X) >= dot(e, X0) + J
        assert dot(e, X) == dot(add(theta, z), X) - dot(add(mu, z), X0) + J
        w2 = dot(X, V_inv(X))
        step = F(1, 8)
        v = times(step, W_inv(X))
        exact = dot(e, W(e)) - dot(sub(e, v), W(sub(e, v)))
        assert exact == 2 * step * dot(e, X) - step**2 * dot(X, W_inv(X))
        assert exact >= 2 * step * dot(e, X) - step**2 * w2
        b, a, lev = dot(z, X), dot(e, X), dot(X, W_inv(X))
        enew = sub(e, times((a + b) / (1 + lev), W_inv(X)))
        change = dot(enew, W(enew)) + dot(X, enew) ** 2 - dot(e, W(e))
        assert change == -a * a - 2 * a * b + lev * (a + b) ** 2 / (1 + lev)
        tested += 1
    print(
        f"exact support, fixed-step gain identity and metric comparison, regression identity: {tested}"
    )


def inverse2(A):
    a, b, c = A
    assert a > 0 and a * c > b * b
    return times(1 / (a * c - b * b), (c, -b, a))


def act(A, v):
    a, b, c = A
    x, y = v
    return a * x + b * y, b * x + c * y


def mixture_checks():
    rows = [(F(1), F(0)), (F(3, 5), F(4, 5)), (F(0), F(-1))]
    count = 0
    for xs in product(rows, repeat=3):
        for ys in product([F(-2), F(1, 2), F(1)], repeat=3):
            prior = F(7, 3)
            theta = (F(1, 5), F(-1, 4))
            P = (prior, F(0), prior)
            z = (F(0), F(0))
            pred_quad, det_ratio = F(0), F(1)
            for x, y in zip(xs, ys):
                B = inverse2(P)
                variance = 1 + dot(x, act(B, x))
                pred_quad += (y - dot(x, act(B, z))) ** 2 / variance
                det_ratio *= variance
                P = add(P, (x[0] ** 2, x[0] * x[1], x[1] ** 2))
                z = add(z, times(y, x))
            assert pred_quad == n2(ys) - dot(z, act(inverse2(P), z))
            assert det_ratio == (P[0] * P[2] - P[1] ** 2) / prior**2
            assert pred_quad <= prior * n2(theta) + sum(
                (y - dot(x, theta)) ** 2 for x, y in zip(xs, ys)
            )
            count += 1
    print(f"exact predictive Gaussian mixture and determinant paths: {count}")


def truncate(requested, cap):
    """For one prescribed sequence, leave one call per remaining round."""
    used = 0
    for i, n in enumerate(requested):
        room = cap - used - (len(requested) - i - 1)
        assert room >= 1
        if n > room:
            return True, used + room + (len(requested) - i - 1)
        used += n
    return False, used


def budget_checks():
    count = 0
    for T in range(1, 6):
        for seq in product(range(1, 5), repeat=T):
            for cap in range(T, 4 * T + 1):
                forced, cost = truncate(seq, cap)
                assert forced == (sum(seq) > cap)
                assert cost == min(sum(seq), cap)
                count += 1
    for seq in ((1, 1, 190), (1, 1, 191), (192, 1, 1)):
        assert truncate(seq, 192)[0] == (sum(seq) > 192)
    assert F(1, 4) - F(2, 64) == F(7, 32)
    # pi<22/7, final strict transfer margin, squared rational checks.
    assert F(79, 100) ** 2 < F(7, 11)
    assert F(101, 100) ** 2 > 1 + F(1, 64)
    assert (F(79, 100) - F(1, 8)) / F(101, 100) - F(1, 8) - F(1, 4) > F(1, 4)
    print(
        f"exact call-truncation grid: {count} cases plus 3 boundary sequences, transfer coefficient 7/32"
    )


def four_shift_quadrature():
    # Deterministic quadrature. These are diagnostics, not interval proofs.
    normal = lambda x: exp(-x * x / 2) / sqrt(2 * pi)
    mesh = 0.005
    grid = [i * mesh for i in range(-2400, 2401)]
    L = 8.0
    clip = lambda x: max(-L, min(L, x))
    denom = fsum(normal(x) * x * clip(x) for x in grid) * mesh
    for v in (-0.04, -0.02, 0.01, 0.03):
        tilted = [normal(x) * (1 + v * clip(x) / denom) for x in grid]
        assert min(tilted) >= 0
        assert abs(fsum(tilted) * mesh - 1) < 1e-11
        assert abs(fsum(x * f for x, f in zip(grid, tilted)) * mesh - v) < 1e-11
        chi2 = (
            fsum((f - normal(x - v)) ** 2 / normal(x - v) for x, f in zip(grid, tilted)) * mesh
        )
        assert 0.45 < chi2 / v**4 < 0.55
    print("clipped tilt quadrature at four shifts (L=8): mass, mean, 0.45 < chi^2 / v^4 < 0.55")


def scale_checks():
    for d in (2, 7, 64, 1000, 10**6, 10**12):
        for T in (d * d, d**2.5, d**3, d**4):
            r = max(d**-0.5, d / sqrt(T))
            assert isclose(
                T * sqrt(r) * min(1, d / (r * sqrt(T))),
                min(sqrt(d) * T**0.75, d**1.25 * sqrt(T)),
            )
            m = sqrt(T) / d
            assert isclose(T / sqrt(m), d * sqrt(m * T))
            for p in (1.0, d**-0.5, 1.0 / d):
                m = sqrt(d / p)
                assert isclose(m * m * p, d)
                assert isclose(m * d**2 * sqrt(p), d**2.5)
    print("one-call scale identities on the finite grid (without logarithms) OK")


def normalized_step_checks():
    """Rational unit vectors and zero in two dimensions, V=4I and W=5I."""
    zero = (F(0), F(0))
    pts = [zero, (F(1), F(0)), (F(0), F(1)), (F(3, 5), F(-4, 5))]
    pts.extend(times(-1, u) for u in pts[1:4])
    menus = [pts, pts[1:4], pts[3:6], pts[:1], pts[4:]]
    sigma, eps, beta = F(2), F(1, 8), F(4)
    cases = set()
    count = 0
    for mu, theta, z, menu, delta in product(pts, pts, pts, menus, (F(1, 4), F(2))):
        e = sub(theta, mu)
        X = maximizer(add(theta, z), menu)
        X0 = maximizer(add(mu, z), menu)
        w, w0 = (F(int(x != zero), 2) for x in (X, X0))
        assert w * w == n2(X) / 4 and w0 * w0 == n2(X0) / 4
        a = max(delta, sigma * w)
        J = dot(add(mu, z), sub(X0, X))
        step = times(eps * sigma**2 / (5 * a), X)
        G = 5 * (n2(e) - n2(sub(e, step)))
        scaled = G / (eps * sigma**2)
        assert scaled == 2 * dot(e, X) / a - eps * sigma**2 * n2(X) / (5 * a * a)
        bad = J < sigma * w
        favorable = (a == delta and dot(e, X) >= delta / 2) or (a > delta and not bad)
        lower = (
            (1 - eps) * int(favorable)
            - 2 * beta * w0 / delta
            - eps * sigma**2 * w * w * int(bad) / (delta * delta)
        )
        assert scaled >= lower
        cases.add((a > delta, bad))
        count += 1
    assert len(cases) == 4
    print(f"exact normalized-step inequalities on the V=4I grid: {count}")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so checks stay enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="also run fixed-seed example games")
    args = parser.parse_args()
    exact_numerics()
    exact_posterior()
    check_transcripts()
    exact_comparison()
    numerical_bounds()
    check_interface()
    finite_games()
    rounded_checks()
    mixture_checks()
    fixed_step_checks()
    normalized_step_checks()
    budget_checks()
    four_shift_quadrature()
    scale_checks()
    if args.demo:
        for d, T, B in [(8, 64, 64), (8, 64, 256), (24, 576, 576)]:
            game = test_policy(d, T, B, 1234)
            print(
                f"DEMO d={d} T={T} B={B} calls={game.calls} hits={game.hits} regret={game.regret:.6f}"
            )
    print("PASS all checks (analytic theorems are proved in main.tex)")


if __name__ == "__main__":
    main()
