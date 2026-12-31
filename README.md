# The Price of a Linear Optimization Oracle for Hidden, Changing Action Sets

Peiwei Wu and Qian Peng  
December 31, 2026

Qian Peng is the corresponding author. Contact [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au).

[Repository](https://github.com/zxcipo753/hidden-changing-menu-linear-bandits) · [Manuscript](main.pdf) · [LaTeX source](main.tex) · [Verification script](verify.py)

## Overview

We establish tight minimax expected regret bounds (up to logarithmic factors in the horizon $T$) for linear bandits with hidden, changing convex action sets accessed only through a linear optimization oracle under a pathwise total query budget $B \ge T$ in dimension $d \ge 2$ and horizon $T \ge d^2$.

An instance specifies a fixed reward vector $\theta \in \mathbb{B}$ together with a sequence of measurable history maps $(K_t, S_t)$ that may depend on the previously played actions and observed noisy rewards (and may hardwire $\theta$). Before each round's fresh randomness, the environment commits to a nonempty compact convex set $K_t \subseteq \mathbb{B}$ and a deterministic maximizing selector $S_t(u) \in \arg\max_{x \in K_t} \langle u, x \rangle$. The learner probes the oracle, plays one returned point $x_t$, and observes one conditional $1$-sub-Gaussian reward $\langle \theta, x_t \rangle + \xi_t$.

- **One oracle call per round ($B = T$).** The minimax expected regret satisfies
  $$\mathcal{R}_1(d, T) = \widetilde{\Theta}\!\left(\min\{T, d^{3/2}\sqrt{T}\}\right),$$
  ruling out any uniform $\widetilde{O}(d\sqrt{T})$ guarantee; at $T = d^3$ the lower bound is $\Omega(d^3/\sqrt{\log d})$ and at $T = d^2$ regret is linear for large $d$.
- **Adaptive total budget ($B \ge T$, $q = \lfloor B/T \rfloor$).** Allowing arbitrary adaptive query allocation across rounds and queries, the minimax value satisfies
  $$\mathcal{V}_B = \widetilde{\Theta}\!\left(\min\!\left\{T,\; d\sqrt{T}\sqrt{1 + \frac{d}{\log(eq)}}\right\}\right)$$
  uniformly in $B$ up to logarithmic factors in $T$, with explicit finite-horizon bounds on both sides and a finite-polytope extension losing at most a factor of $2$.

## Scope and open directions

The theorems close the logarithmic-precision minimax tradeoff for hidden, reward-aware, nonanticipating menus under pathwise query caps. Oblivious menu sequences, reward-blind rules, visible menus (where the action set can be inspected directly before querying), exact logarithmic factors, bit-complexity limits, and expected-only call budgets remain outside these results.

## Verification and reproducibility

The standalone Python script `verify.py` uses Python 3.8+ and the standard library only. From the repository root, run:

```sh
shasum -a 256 -c SHA256SUMS.txt
OMP_NUM_THREADS=1 python3 -IB -W error verify.py
OMP_NUM_THREADS=1 python3 -IB -W error verify.py --demo
```

The script checks exact rational spherical-cap integrals and transfer constants, non-diagonal Gaussian square completion and triangular precision trace bounds, 3,430 deterministic-noise coupled axis histories through first divergence, 10,395 exact optimistic pair comparisons, extreme floating-point magnitude stability and exact rational boundary tie handling in the menu selector, normal tail monotonicity, parameter budget regimes, and end-to-end callback execution of `HiddenGame` and `sample_policy`. These finite checks complement the analytic proofs in [main.tex](main.tex); they do not constitute a formal proof assistant verification or an exhaustive search over policies.

## Author contributions and use of AI

Peiwei Wu and Qian Peng conceived the research program, formulated the algorithmic framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.

## License

Metadata is in [CITATION.cff](CITATION.cff). This work is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
