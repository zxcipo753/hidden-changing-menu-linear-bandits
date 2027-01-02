# The Price of a Linear Optimization Oracle for Hidden, Changing Action Sets

Peiwei Wu and Qian Peng · First released December 31, 2026  
Corresponding author — Qian Peng · [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Verification script](verify.py) · [Citation metadata](CITATION.cff) · [Zenodo concept DOI](https://doi.org/10.5281/zenodo.25818803)

## What the menu designer observes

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

Sections 3–7 prove the one-call rate for reward-blind menus. A designer who knows the center of a rounded spike can read the winning direction from the play. The learner, in turn, can hold labels in reserve for future tests. Section 8 recalls the pathwise bound for reward-adaptive menus and extends it to expected budgets by averaging the cost of truncation before choosing a hard instance. Section 9 examines what changes when the learner can discard a winning reply.

## Reproduction

Check the distributed files before rebuilding the PDF, since a new build can change its digest. After the checksum check, the two Python commands run the finite tests first on their own and then with the optional demonstration.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B -W error verify.py
python3 -I -B -W error verify.py --demo
~~~

The manuscript can be built from the release directory with `tectonic main.tex`.

The script uses Python 3.8 or later and only the standard library. The optional demo runs three fixed-seed games with the counted oracle and the Gaussian batch policy. The script does not implement the full long-horizon learning algorithm.

| Checks | Coverage |
| --- | --- |
| Rational and integer identities | 408 cap integrals, 1,053 triangular precision factors, 10,395 optimistic comparisons, rounded replies and projection increments, 729 predictive mixture paths and the transfer constants |
| Updates | 2,058 fixed-step support, metric and regression comparisons, plus 3,430 normalized-step cases with $V=4I$, $W=5I$ |
| Query counting | 20,480 enumerated truncation cases, three additional boundary sequences and callback tests |
| Mixed exact and numerical replay | 3,430 zero-noise axis histories through first divergence, including no-hit histories |
| Numerical diagnostics | Twelve finite games, Gaussian tails, 200 budget cases, rate identities on a finite grid and clipped-density quadrature at shifts $-0.04,-0.02,0.01,0.03$ with cutoff $8$ |

The rounded-spike tests use $r=1/12$ and $\alpha=2/5$ to check the geometry outside the parameter range of Proposition 5. The normalized steps test a deterministic inequality on a fixed grid. The axis histories are a separate experiment. In the finite games, three rounds fall below $d^2$ for each tested dimension.

The quadrature checks mass, mean and the ratio $\chi^2/v^4$ at those four shifts. Equation (12) retains a clipping error of $T^{-60}$. The manuscript gives the conditional distribution arguments, likelihood bounds and minimax proofs.

## Lean 4 formalization

The [companion archive](https://github.com/zxcipo753/hidden-changing-menu-linear-bandits/releases/download/v2.0.2/hidden-changing-menu-linear-bandits-lean4.tar.gz) contains counterparts of the 12 numbered results. The action-adaptive bounds use a common `PolicySpace` for both horizon ranges and relate the risks to expectations on raw reward histories. The archive's `SCOPE.md` maps the results by label. Four qualifications matter when reading that correspondence.

1. Lemma 6 (`lem:information`) uses a conditional variational form of mutual information under explicit `Channel` hypotheses. The identification with standard Kullback–Leibler mutual information and the construction of the stopped disclosure process remain outside the formalization.
2. The `Separated` and `Reward` classes use finite hard families and explicit witnesses. They do not share a single transition model on raw histories.
3. The ellipsoid policy uses sign probes. Proposition 5 (`prop:rounded`) uses finite sign directions and biased sign centers. The policy for Lemma 8 (`lem:pilot`) uses a confidence reset.
4. The general `Operational` interface requires joint measurability of `(calls, play, memory)`. The constructed upper-bound witnesses also satisfy full-query measurability.

The archive binds the complete source bytes of `main.tex` and `verify.py` in this release. It contains **48,053,754 bytes** and has SHA-256 digest `4e9f59b23264d2d2a45919e97ff49448f4a09430dbd053ad97ac5ed1d1202ce1`. Save the linked archive beside `main.tex` and `verify.py`, then unpack and run the read-only audit:

~~~sh
set -eu
bundle=hidden-changing-menu-linear-bandits-lean4.tar.gz
printf '%s  %s\n' 4e9f59b23264d2d2a45919e97ff49448f4a09430dbd053ad97ac5ed1d1202ce1 "$bundle" | shasum -a 256 -c -
mkdir -p lean4
tar -xzf "$bundle" -C lean4
(
  cd lean4
  shasum -a 256 -c SHA256SUMS
  python3 -I -B -W error audit.py
  python3 -I -B -O -W error audit.py
)
~~~

The audit checks the sources, recorded results and exported declarations. Rebuilding the proofs requires the toolchain described in the archive.

## License

The manuscript (`main.tex` and `main.pdf`) is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), and the verification script (`verify.py`) and repository code are distributed under the [MIT License](LICENSE).

## AI Disclosure

Peiwei Wu and Qian Peng conceived the research program, formulated the theoretical framework and proof strategy, reviewed and revised the manuscript and the Lean 4 formalization scope, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, Lean 4 formalization, verification scripting, and manuscript drafting.
