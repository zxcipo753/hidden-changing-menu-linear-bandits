#!/usr/bin/env python3
"""Standalone reproducible checks and a counted oracle for the manuscript.

Python 3.8+, standard library only. Run python3 verify.py, optionally with --demo.
No numerical simulation is used to infer a universal bound.
"""
from fractions import Fraction as F
from itertools import product, combinations
import argparse
import math
import random


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def close(x, y, message):
    check(math.isclose(x, y, abs_tol=2e-11, rel_tol=2e-11),
          "{}: {} != {}".format(message, x, y))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def norm(x):
    m = max((abs(a) for a in x), default=0.0)
    if not m:
        return 0.0
    return float(m)*math.hypot(*(a/m for a in x))


def unit(x):
    """Return L2 unit direction, rescaled by max |x_i| to avoid overflow."""
    m = max((abs(a) for a in x), default=0.0)
    if not m:
        return (1.0,) + (0.0,)*(len(x)-1)
    s = tuple(a/m for a in x)
    n = math.hypot(*s)
    return tuple(a/n for a in s)


def parameters(d, T, B):
    if d < 2 or T < d*d or B < T:
        raise ValueError("Require d >= 2, T >= d^2, B >= T")
    # Stable even for d much larger than log B. At very small d the
    # floating-point radius can round to one. Exact checks below avoid this.
    rho = math.sqrt(-math.expm1(-2*math.log(128*B)/(d-1)))
    s = min(1.0, d/(rho*math.sqrt(T)))/8
    return rho, s


def upper_factor(P):
    """Positive upper triangular C with P = C^T C."""
    d = len(P)
    C = [[0.0]*d for _ in P]
    for i in range(d):
        for j in range(i, d):
            b = P[i][j] - sum(C[k][i]*C[k][j] for k in range(i))
            C[i][j] = math.sqrt(b) if j == i else b/C[i][i]
    return C


def solve(C, b, transpose=False):
    d = len(b)
    y = [0.0]*d
    for i in range(d) if transpose else reversed(range(d)):
        t = (sum(C[j][i]*y[j] for j in range(i)) if transpose else
             sum(C[i][j]*y[j] for j in range(i+1, d)))
        y[i] = (b[i] - t)/C[i][i]
    return tuple(y)


def update(P, b, x, reward):
    for i, xi in enumerate(x):
        b[i] += xi*reward
        for j, xj in enumerate(x):
            P[i][j] += xi*xj


def append_row(C, x):
    """In-place Givens QR update: new C^T C = old C^T C + x x^T."""
    row = list(x)
    for i in range(len(row)):
        length = math.hypot(C[i][i], row[i])
        co, si = C[i][i]/length, row[i]/length
        C[i][i] = length
        for j in range(i+1, len(row)):
            a, b = C[i][j], row[j]
            C[i][j], row[j] = co*a + si*b, co*b - si*a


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
        return tuple(float(rho)*w for w in unit(u))
    if all(_is_exact(a) for a in u) and all(_is_exact(b) for b in v) and _is_exact(rho):
        uv = sum(F(a)*F(b) for a, b in zip(u, v))
        uu = sum(F(a)*F(a) for a in u)
        r = F(rho)
        hit = (uv > 0 and uv*uv > r*r*uu) if r >= 0 else (uv >= 0 or uv*uv < r*r*uu)
    else:
        s = tuple(a/m for a in u)
        hit = dot(s, v) > float(rho)*math.hypot(*s)
    if hit:
        return v
    return tuple(float(rho)*w for w in unit(u))


class HiddenGame:
    """Test harness for the fixed-parameter construction in (2).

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
        self.P = [[(d/self.s**2 if i == j else 0.) for j in range(d)]
                  for i in range(d)]
        self.b = [0.0]*d
        self.rng = random.Random(seed)
        self.rounds = self.calls = self.hits = 0
        self.regret = 0.
        self._begin()

    def _begin(self):
        self._replies = []
        if self.rounds == self.T:
            return
        C = upper_factor(self.P)
        # C(theta - m) = C theta - C^{-T} b.
        offset = solve(C, self.b, transpose=True)
        self._v = unit(tuple(dot(row, self.theta)-a for row, a in zip(C, offset)))

    def query(self, u):
        if self.rounds >= self.T or self.calls >= self.B-(self.T-self.rounds-1):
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
        self.regret += max(self.rho*norm(self.theta), dot(self._v, self.theta))-mean
        self.rounds += 1
        update(self.P, self.b, x, y)
        self._begin()
        return y


def sample_policy(d, T, B, query, play, seed=1):
    """Theorem 2 policy using only callbacks. O(q*d^2) work per round."""
    rng = random.Random(seed)
    q = B//T
    C = [[float(i == j) for j in range(d)] for i in range(d)]
    b = [0.0]*d
    beta = 1+math.sqrt(d*math.log1p(T/d)+2*math.log(T))
    scale = beta/math.sqrt(1+math.log(q))
    widths, logdet = 0., 0.
    for _ in range(T):
        mean = solve(C, solve(C, b, transpose=True))
        score = -math.inf
        for j in range(q):
            eps = solve(C, tuple(rng.gauss(0, 1) for _ in range(d)))
            u = tuple(h+scale*g for h, g in zip(mean, eps))
            x = query(u)
            if dot(u, x) > score:
                score, chosen, index = dot(u, x), x, j
        y = play(index)
        w2 = norm(solve(C, chosen, transpose=True))**2
        check(0 <= w2 <= 1+1e-12, "leverage")
        widths += w2
        logdet += math.log1p(w2)
        append_row(C, chosen)
        for i in range(d):
            b[i] += chosen[i]*y
    close(logdet, 2*sum(math.log(C[i][i]) for i in range(d)), "log determinant")
    check(widths <= 2*logdet + 1e-10 <= 2*d*math.log1p(T/d)+1e-9, "potential")


def exact_numerics():
    # (6), using pi < 22/7 and squaring nonnegative rational quantities.
    c = F(79, 100)
    check(c*c < F(7, 11), "lower bound on sqrt(2/pi)")
    check((c-F(1, 8))**2 > F(65, 64)*(F(1, 4)+F(1, 8)+F(1, 4))**2,
          "strict margin in (6)")
    check(2*F(1, 16) == F(1, 8) and F(1, 8)*F(1, 4) == F(1, 32), "charges")
    check((F(1, 4)-F(1, 8))**2/4 == F(1, 256), "probability corollary")
    # For odd d=2k+3, the coordinate density is proportional to (1-x^2)^k.
    # Antiderivative evaluated in exact arithmetic, including both endpoints.
    count = 0
    for k in range(12):
        def integral(r):
            return sum((-1)**j*math.comb(k, j)*r**(2*j+1)/F(2*j+1)
                       for j in range(k+1))
        full = integral(F(1))
        for r in [F(j, 32) for j in range(33)] + [F(99999, 100000)]:
            cap = (full-integral(r))/(2*full)
            bound = (1-r*r)**(k+1)/2
            check(0 <= cap <= bound, "exact cap integral")
            check((cap == bound) == (r in (0, 1)), "cap endpoint equality")
            count += 1
        # Exact exponent at the prescribed radius when 128B is a perfect power.
        h = F(1, 128**2)
        B = 128**(2*k+1)
        check(h**(k+1)/2 == F(1, 256*B), "exact cap budget")
    for i in range(201):
        r = i/200
        check(math.acos(r)/math.pi <= math.sqrt(1-r*r)/2+1e-15, "circle cap")
    margin = (math.sqrt(2/math.pi)-1/8)/math.sqrt(65/64)-3/8
    print("PASS cap integrals ({} exact), circle and transfer: {:.10f} > 0.25".format(count, margin))


def exact_posterior():
    # A non-diagonal rational example. A single row x added to I gives
    # positive triangular C with rational entries. Swapping C and C^T fails.
    x = (F(5, 12), F(65, 144))
    c, h = F(13, 12), F(25, 144)
    P = ((1+x[0]**2, x[0]*x[1]), (x[0]*x[1], 1+x[1]**2))
    check(P == ((c*c, c*h), (c*h, c*c+h*h)), "factor orientation")
    det = P[0][0]*P[1][1]-P[0][1]**2
    check(det == c**4 == 1+dot(x, x), "rank-one determinant")
    y = F(-7, 5)
    m = tuple(xi*y/det for xi in x)
    check(all(dot(row, m) == xi*y for row, xi in zip(P, x)), "normal equations")
    def quad(b):
        return dot(b, b)+(y-dot(b, x))**2
    for b in product((F(-1, 3), F(0), F(1, 2)), repeat=2):
        r, t = b[0]-m[0], b[1]-m[1]
        check(quad(b)-quad(m) == (c*r+h*t)**2+(c*t)**2, "Gaussian square completion")
    C = upper_factor(P)
    close(C[0][1], float(h), "numeric triangular factor")
    R = [[1., 0.], [0., 1.]]
    append_row(R, x)
    for i, j in product(range(2), repeat=2):
        close(R[i][j], C[i][j], "QR update with known rational factor")
    for z, target in zip(solve(C, solve(C, [float(t*y) for t in x], True)), m):
        close(z, float(target), "numeric posterior mean")
    # Exhaust the integer triangular factors on this grid. Both trace bounds
    # become equalities exactly for isotropic precision.
    count = 0
    for i, j, k in product(range(1, 10), range(1, 10), range(-6, 7)):
        tr = i*i+j*j+k*k
        lhs = ((F(1, i)+F(1, j))/2)**2
        invtrace = F(tr, i*i*j*j)
        check(lhs >= F(1, i*j) >= F(2, tr), "triangular AM-GM")
        check(invtrace >= F(4, tr), "inverse trace")
        check((lhs == F(2, tr)) == (invtrace == F(4, tr)) == (i == j and k == 0),
              "isotropic equality")
        count += 1
    print("PASS exact Gaussian completion and {} precision factors".format(count))


class ZeroNoise:
    @staticmethod
    def gauss(mu, sigma):
        return 0.


def axis_run(coeff, policy, q):
    """Exact reference versus floating-point actual game, through first hit.

    d=3, T=9, B=9q, theta=rho*coeff. Reference plays are signed axes
    of length rho. Thus P is diagonal and the natural parameter is rho*h.
    Squared z coordinates divided by rho^2 and all rewards are rational.
    The q=2 policy chooses its second query from the first response.
    """
    T, B = 9, 9*q
    r2 = 1-F(1, 128*B)
    r = math.sqrt(r2)
    game = HiddenGame([r*float(c) for c in coeff], T, B)
    game.rng = ZeroNoise()
    close(game.rho, r, "radius")
    close(game.s, 1/8, "linear regime")
    P = [F(192)]*3
    h = [F(0)]*3
    last = F(0)
    for t in range(T):
        score = [p*c-y for p, c, y in zip(P, coeff, h)]
        z2 = [b*b/p for b, p in zip(score, P)]
        total = sum(z2)
        if not total:  # convention at exactly zero
            score, z2, total = (1, 0, 0), (1, 0, 0), 1
        for k, v in enumerate(game._v):
            close(v*v, float(z2[k]/total), "conditional direction")
            check(abs(v) < 1e-12 or v*score[k] > 0, "sign of direction")
        action = policy[t % 3] * (-1 if last < 0 else 1)
        replies = []
        for j in range(q):
            i = max(0, abs(action)-1)
            sign = -1 if action < 0 else 1
            direction = tuple((int(action != 0)*sign if k == i else 0) for k in range(3))
            hit = bool(action and sign*score[i] > 0 and z2[i] > r2*total)
            reply = game.query(direction)
            check(game.calls == t*q+j+1, "call counter at first difference")
            check(game.hits == int(hit), "exact first-hit decision")
            if hit:
                close(norm(reply), 1., "exposed vertex norm")
                return (t, j)
            for k, v in enumerate(reply):
                close(v, r*sign if i == k else 0., "identical decoy responses")
            replies.append((i, sign))
            action = (1+(i+1) % 3) * (-1 if reply[i] < 0 else 1)
        idx = (t+int(last > 0)) % q
        i, sign = replies[idx]
        last = sign*r2*coeff[i]
        close(game.play(idx), float(last), "identical reward")
        P[i] += r2
        h[i] += sign*last
        check(sum(P) == 3*192+(t+1)*r2, "exact trace budget")
    check(game.rounds == T and game.calls == B, "complete coupled transcript")
    if policy == (-1, -1, -1) and q == 1 and coeff == (F(1, 4), 0, 0):
        # v=e1 forever. Playing -rho e1 attains the worst loss in this menu.
        close(game.regret, T*(r+float(r2))/4, "exact worst play in every round")
    return None


def check_transcripts():
    # Critical equality with a rational unit vector, both sides of the boundary,
    # and the zero query. All values in the comparison are rational.
    for u in [(F(3), F(4)), (F(3)-F(1, 10**6), F(4)),
              (F(3)+F(1, 10**6), F(4)), (F(0), F(0)), (F(-3), F(4))]:
        v, r = (1, 0), F(3, 5)
        is_hit = u[0] > 0 and u[0]**2 > r*r*dot(u, u)
        x = selector(u, v, float(r))
        check((x is v) == is_hit, "strict comparison and tie")
        close(float(dot(u, x)), max(float(dot(u, v)), float(r)*norm(u)), "support")
    # Exact boundary tie on Pythagorean triple 29^2 + 420^2 = 421^2 (rational exact test),
    # and extreme-magnitude finite query stability without float overflow.
    check(selector((29, 420), (1, 0), F(29, 421)) != (1, 0), "exact Pythagorean tie returns ball point")
    check(selector((F(29)+F(1, 10**9), F(420)), (1, 0), F(29, 421)) == (1, 0), "strict Pythagorean crossing")
    extreme = HiddenGame((-1., 0.), 4).query((1.4e308, 1.4e308))
    check(all(math.isfinite(val) for val in extreme), "extreme query must not overflow")
    close(norm(extreme), parameters(2, 4, 4)[0], "extreme query norm equals rho")
    extreme_hit = HiddenGame((1., 0.), 4).query((1.4e308, 1.0))
    check(extreme_hit == (1.0, 0.0), "extreme query alignment still detects exposed spike")
    patterns = [(F(1, 4), 0, 0), (0, F(-1, 3), 0), (0, 0, 0),
                (F(1, 3), F(-1, 4), F(1, 5)), (F(1, 3), F(1, 102), 0)]
    # Exact replay over every period-three axis rule in this finite family.
    totals = [0, 0, 0]
    for q in (1, 2):
        for coeff in patterns:
            for p in product(range(-3, 4), repeat=3):
                where = axis_run(coeff, p, q)
                totals[0 if where is None else 1+where[1]] += 1
    check(all(totals), "exercise miss, first and second query discoveries")
    print("PASS {} axis histories: {} no hit, {} first-call hits, {} second-call hits"
          .format(sum(totals), *totals))


def exact_comparison():
    # Exhaust all nonempty submenus of a small diamond plus its center.
    # Taking a convex hull preserves all support scores. The two comparisons
    # use different maximizing directions, with first-index tie resolution.
    pts = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)]
    queries = list(product((-1, 0, 1), repeat=2))
    tested = tight = 0
    for n in range(1, len(pts)+1):
        for K in combinations(pts, n):
            answers = [(u, max(K, key=lambda x: dot(u, x))) for u in queries]
            for theta in pts:
                optimum = max(dot(theta, x) for x in K)
                # Exact finite-law analogue of (9), taking V=diag(2,3).
                optimistic = [(u, x) for u, x in answers if dot(u, x) >= optimum]
                gaps = a2 = w2 = 0
                for u, x in answers:
                    gap = optimum-dot(theta, x)
                    gaps += gap
                    a2 += 2*(u[0]-theta[0])**2+3*(u[1]-theta[1])**2
                    w2 += F(x[0]**2, 2)+F(x[1]**2, 3)
                    for g, y in optimistic:
                        first = dot(g, y)-dot(theta, x)
                        second = dot(g, y)-dot(u, y)+dot(u, x)-dot(theta, x)
                        check(0 <= gap <= first <= second, "independent copy inequality")
                        tested += 1
                        tight += int(gap == first == second and gap > 0)
                check((len(optimistic)*gaps)**2 <= 9*a2*w2*len(answers)**2,
                      "averaged finite-law inequality")
    check(tight > 0, "positive-gap equality cases")
    print("PASS {} exact optimistic comparisons, {} positive-gap equalities".format(tested, tight))


def numerical_bounds():
    tail = lambda x: math.erfc(x/math.sqrt(2))/2
    p0 = -math.expm1(-tail(1))
    check(0.146 < p0 < 0.147, "optimism constant")
    previous = 0.
    for q in list(range(1, 512))+[10**k for k in (3, 5, 10, 30, 60, 100, 200)]:
        z = math.sqrt(1+math.log(q))
        p = tail(z)
        check(q*p >= previous, "scaled Gaussian upper tail")
        previous = q*p
        check(-math.expm1(q*math.log1p(-p)) >= p0, "batch probability")
        check(p >= z/(1+z*z)*math.exp(-z*z/2)/math.sqrt(2*math.pi), "Mills bound")
    regimes = set()
    count = 0
    for d in (2, 3, 5, 8, 31, 64, 128, 1000, 10000, 10**8):
        for T in (d*d, d**3, d**4, d**7):
            for B in (T, 2*T-1, 2*T, T**3, T*2**min(2048, 2*d)):
                rho, s = parameters(d, T, B)
                gamma = s*s*rho*rho*T/(d*d)
                check(0 < rho <= 1 and 0 < s <= 1/8, "parameter support")
                check(gamma <= 1/64+1e-14, "precision budget")
                check(1/rho+1e-12 >= max(1, math.sqrt((d-1)/(2*math.log(128*B)))),
                      "log simplification")
                regimes.add(s == 1/8)
                check(math.log(128*B) <= math.log(256*T)+math.log(B//T)+1e-12,
                      "floor in budget")
                if s < 1/8:
                    close(gamma, 1/64, "tight precision budget")
                count += 1
    check(regimes == {False, True}, "both rate regimes")
    print("PASS {} budget cases, Gaussian optimism p0={:.10f}".format(count, p0))


def test_policy(d, T, B, seed):
    _, s = parameters(d, T, B)
    theta = tuple((-1)**i*s/math.sqrt(d) for i in range(d))
    game = HiddenGame(theta, T, B, seed)
    sample_policy(d, T, B, game.query, game.play, seed+1)
    check(game.calls == T*(B//T) <= B and game.rounds == T, "algorithm query count")
    check(-1e-10 <= game.regret <= 2*T*s+1e-10, "regret range")
    return game


def check_interface():
    g = HiddenGame((0.5, 0.), 4)
    def must_fail(fn):
        try:
            fn()
        except RuntimeError:
            return
        raise AssertionError("Invalid play or call accepted")
    must_fail(lambda: g.play())
    for k in range(4):
        g.query((1., 0.))
        must_fail(lambda: g.query((0., 1.)))
        must_fail(lambda: g.play(1))
        g.play()
    must_fail(lambda: g.query((1., 0.)))
    check(g.calls == 4 and g.hits == 4, "repeated hit and enforced budget")
    for d, T, B in [(2, 4, 4), (3, 16, 37), (7, 49, 49), (9, 90, 360), (15, 225, 225)]:
        test_policy(d, T, B, 97)
    print("PASS query/play restrictions, multi-query sampling and determinant updates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="also run fixed-seed example games")
    args = parser.parse_args()
    exact_numerics()
    exact_posterior()
    check_transcripts()
    exact_comparison()
    numerical_bounds()
    check_interface()
    if args.demo:
        for d, T, B in [(8, 64, 64), (8, 64, 256), (24, 576, 576)]:
            game = test_policy(d, T, B, 1234)
            print("DEMO d={} T={} B={} calls={} hits={} regret={:.6f}".format(
                d, T, B, game.calls, game.hits, game.regret))
    print("PASS all checks (analytic theorems are proved in main.tex)")


if __name__ == "__main__":
    main()
