# The Price of a Linear Optimization Oracle for Hidden, Changing Action Sets

Peiwei Wu and Qian Peng · December 31, 2026  
Corresponding author — Qian Peng · [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Verification script](verify.py) · [Citation metadata](CITATION.cff) · [Zenodo concept DOI](https://doi.org/10.5281/zenodo.25818803)

## How the menu's information affects regret

A linear optimization oracle returns a maximizer over a hidden convex action set. In each round the learner must play one current reply. With one call, the only reply becomes public. The table gives minimax expected regret for $d\ge2$ and $T\ge d^2$, suppressing powers of $\log(2T)$.

| One-call menu class | Rate | At $T=d^3$ for large $d$ |
| --- | --- | --- |
| Oblivious, common known ellipsoid plus a separated point | $d\sqrt T$ | $d^{5/2}$ |
| Action-adaptive, reward-blind | $\min\{\sqrt d\,T^{3/4},d^{5/4}\sqrt T\}$ | $d^{11/4}$ |
| Reward-adaptive | $\min\{T,d^{3/2}\sqrt T\}$ | $d^3$ |

The first row uses the geometric hypotheses in Section 1.2. Section 2 gives a matching lower bound within this class and an upper bound of $O_\kappa(d\sqrt{T\log(2T)})$ without knowledge of the separation scale. For unrestricted oblivious menus the bounds are $c d\sqrt T\le O_T\le A_T$.

The raw reward is public. A reward-blind menu and its selector can respond only to past plays. The noise kernel may use earlier raw rewards, the current menu and the play. It must remain the same conditional on the learner's private history and randomization up to the play. The learner keeps its allocation coins and rounded labels private. The proof defers unused labels in an ideal binary experiment.

## Total query budgets

Write $q=\lfloor B/T\rfloor$ for an integer budget $B\ge T$. Under either a pathwise cap or an expected cap on each legal instance, the reward-adaptive value has order

$$
\widetilde\Theta\left(\min\left\{T,\ d\sqrt T\sqrt{1+\frac{d}{\log(eq)}}\right\}\right).
$$

Proposition 12 proves the expected-budget lower bound $7s_NT/32$ with $N=64B$, $\rho_N=\sqrt{1-(128N)^{-2/(d-1)}}$ and $s_N=\min\{1,d/(\rho_N\sqrt T)\}/8$. Theorem 2 gives upper and lower bounds for the reward-blind classes, including the range of extra calls that preserves the one-call order. The full dependence on extra calls for these classes remains undetermined.

The [archived reward-adaptive results](https://zenodo.org/records/25818804) include the pathwise tradeoff, posterior whitening, the polytope extension and the Gaussian batch policy. Section 8 gives their proofs and extends the count analysis to expected budgets. Sections 3–7 establish the reward-blind one-call rate using recoverable winning directions and private tests. Section 9 examines what changes if a learner can discard a winning reply.

## Reproduction

Run these commands in the release directory. Check the distributed files before recompiling, since PDF creation timestamps can change the digest.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B -W error verify.py
python3 -I -B -W error verify.py --demo
tectonic main.tex
~~~

The script uses Python 3.8 or later and only the standard library. The optional demo runs three fixed-seed games with the counted oracle and the Gaussian batch policy. The script does not implement the full long-horizon learning algorithm.

| Checks | Coverage |
| --- | --- |
| Rational and integer identities | 408 cap integrals, 1,053 triangular precision factors, 10,395 optimistic comparisons, rounded replies and projection increments, 729 predictive mixture paths and the transfer constants |
| Updates | 2,058 fixed-step support, metric and regression comparisons, plus 3,430 normalized-step cases with $V=4I$, $W=5I$ |
| Query counting | 20,480 enumerated truncation cases, three additional boundary sequences and callback tests |
| Mixed exact and numerical replay | 3,430 zero-noise axis histories through first divergence, including no-hit histories |
| Numerical diagnostics | Twelve finite games, Gaussian tails, 200 budget cases, rate identities on a finite grid and clipped-density quadrature at shifts $-0.04,-0.02,0.01,0.03$ with cutoff $8$ |

The quadrature checks mass, mean and the ratio $\chi^2/v^4$ at those four shifts. Equation (12) retains a clipping error of $T^{-60}$. The conditional distribution arguments, likelihood bounds and minimax statements are analytic proofs.

## Lean 4 formalization

The companion release archive `hidden-changing-menu-linear-bandits-lean4.tar.gz` (SHA-256 `bdec17cff008f066f0d6e361de5a3f5665a9ceba93deb2bf72b31c9a649ee632`) formalizes counterparts of the 12 numbered statements of this manuscript, including concrete minimax inequalities for action-adaptive short and long horizons over a shared `PolicySpace` and equivalence with expectations over raw reward histories. Four modeling boundaries remain outside literal manuscript constructions in the Lean 4 development:

1. Lemma 6 (`lem:information`) is proved in a conditional variational mutual-information form and via numerical inequalities under abstract `Channel` hypotheses, leaving two bridge layers outside the formalization (equivalence with standard Kullback–Leibler mutual information and explicit construction of the text's stopped abort process).
2. The `Separated` and `Reward` classes are encoded via finite hard families and witnesses rather than unified raw history transitions.
3. Proposition 5 (`prop:rounded`) and Lemma 8 (`lem:pilot`) use finite-direction, signed-band prior, and confidence-reset variants.
4. The general `Operational` interface requires joint measurability of the observable triple `(calls, play, memory)`, whereas the constructed upper-bound witnesses additionally satisfy full-query measurability.

Because the archive uses a flat top-level layout, unpack and verify it in a dedicated subdirectory inside this release directory (where `audit.py` also verifies the adjacent `../main.tex` and `../verify.py` digests):

~~~sh
mkdir -p lean4
tar -xzf hidden-changing-menu-linear-bandits-lean4.tar.gz -C lean4
cd lean4
shasum -a 256 -c SHA256SUMS
python3 -W error -IB audit.py
python3 -W error -IBO audit.py
~~~

## Author contributions and use of AI

Peiwei Wu and Qian Peng conceived the research program, formulated the theoretical framework and proof strategy, reviewed and revised the manuscript and the Lean 4 formalization scope, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, Lean 4 formalization, verification scripting, and manuscript drafting.

## License

The manuscript (`main.tex` and `main.pdf`) is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), and the verification script (`verify.py`) and repository code are distributed under the [MIT License](LICENSE).
