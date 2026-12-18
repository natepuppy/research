# Which Guarantee Costs the Seeds? Separating Anytime Validity from Distribution-Free Validity in Sequential Comparisons of RL Algorithms

*Draft for RLJ/RLC. Every number is produced by the code in this folder: `results/paper_tables.md` and `results/adastop_table.md` hold the generated tables, and Appendix D says which script writes which. The RLJ-template version is built from this file into `paper/latex/` by `independent/tools/build_rlj.ps1`. `paper.md` is an older, longer manuscript.*

## Cover page

### Abstract

Adding seeds to an RL comparison until a t-test looks significant rejected a true null 36–54% of the time at a nominal 5% in our simulations. Anytime-valid betting tests remove that error, and where they finished they needed 1.8 to 16 times the seeds of a one-look t-test. We ask which guarantee the extra seeds pay for. Filling in the 2×2 table of (fixed \(n\) or anytime) × (parametric or distribution-free on a declared interval) splits the cost in two. Stopping at any time added nothing within the betting family, as a standard martingale argument implies, and a factor of 1.6–2.0 within the parametric family. The rest was the price of the declared interval. We prove when the betting test's wager clip binds, that its seed count then grows as \(h\log(1/\alpha)/|\delta|\) for half-width \(h\) and gap \(\delta\) whatever the noise, and that no clipped betting test does better up to a \(\sqrt n\) correction. The clip bound in all 54 settings the betting test resolved, across released BBF and TD-MPC2 results and 1,880 fresh DQN runs, and no measured count fell below the lower bound. Tightening the interval after looking voided the guarantee on 83–100% of paths. AdaStop, the sequential permutation test built for RL, cost 1.2–2.0 times the t-test and held its level when the two score distributions were equal, but rejected 11–32% of the time at five runs per interim when only the means were equal. On 200 fresh MinAtar Breakout runs per agent, paired without resampling, the betting test needed 77–78 pairs where a t-test needed 8, above the lower bound (62–63) and within one seed of the first-passage prediction (78–79). We end with a regime map and five rules.

### Summary

Researchers often add seeds to a comparison of RL algorithms until a test looks significant, which inflates false positives. Anytime-valid tests fix this at a cost in seeds. We separate that cost into the price of stopping at any time and the price of assuming nothing beyond a declared score interval, using tests that have exactly one of the two guarantees. We prove a lower bound on the seeds any clipped betting test needs, check it on released benchmark results and 1,880 fresh runs, compare with AdaStop, and give rules for choosing a test.

### Contributions

1. **A decomposition of the seed cost of a valid sequential comparison.** In our settings, stopping at any time cost a factor of 1.6–2.0 in a parametric test and nothing extra in a betting test. The rest of the betting test's 1.8–16× cost came from the declared interval.
   *Context:* The tests are existing ones (Waudby-Smith and Ramdas, 2023; Pérez-Ortiz et al., 2024; Pocock, 1977). That a test martingale read at its first crossing is never slower than one read once is a standard fact.
2. **A seed-count result for clipped betting tests (Proposition 1).** It gives the condition under which the wager clip binds, the rate \(h\log(1/\alpha)/|\delta|\) that follows, and a lower bound for every clipped wager. The clip bound in all 54 resolved settings, and no count fell below the bound.
   *Context:* The rate is asymptotic in \(\alpha\) and assumes i.i.d. differences. The finite-\(\alpha\) prediction is a heuristic and ran 11% low in the median for standardized effects below one.
3. **A comparison with AdaStop under three nulls.** AdaStop (Mathieu et al., 2024) cost 1.2–2.0× the t-test and held its level under equal distributions. With equal means and unequal distributions it rejected 11–32% of the time at five runs per interim.
   *Context:* AdaStop's guarantee is stated for equal distributions, so this is outside its null. We used our own two-agent implementation and three constructed nulls.
4. **A regime map and five rules**, measured on released BBF and TD-MPC2 results and on fresh DQN runs paired without resampling.
   *Context:* Released-data streams are resamples of small pools. The fresh runs are three DQN variants on seven small environments.

### Keywords

evaluation methodology, statistical testing, sequential analysis, anytime-valid inference, e-values, random seeds

### Running title

Which Guarantee Costs the Seeds?

---

## 1 Introduction

A claim that algorithm A beats B is a claim about the mean of paired per-seed differences. RL has become careful about summarizing those means (Henderson et al., 2018; Colas et al., 2018; Agarwal et al., 2021; Patterson et al., 2023) and much less careful about *when the comparison stops*. Running a few seeds, looking, and adding seeds if the result is "almost significant" is common, unreported, and does not have type I error \(\alpha\): in every synthetic and released-data null we simulated it rejected 36–54% of the time within 200 seeds, and 16–38% within 15–100 looks on independent fresh runs.

Anytime-valid tests (Robbins, 1970; Howard et al., 2021; Ramdas et al., 2023) permit that behaviour. The betting test for bounded means (Waudby-Smith and Ramdas, 2023) is the natural RL candidate, because clipped normalized scores give paired differences in \([-1, 1]\) by construction. It also costs seeds: 1.8–16× a t-test sized for the effect in our settings. The usual reading is that this is the price of peeking. It is mostly not. The betting test bundles two guarantees, validity at every stopping time (*anytime*) and validity for every distribution on a declared interval (*distribution-free*), and almost all of the cost is the second.

We separate the two. Section 3 sets out the tests, the three different nulls that "no difference" stands for, and a result on the seed count of a clipped betting test (Proposition 1). Sections 5 and 6 measure validity and cost for tests that have exactly one of the two guarantees, and for AdaStop (Mathieu et al., 2024), the sequential test built for RL. Section 7 checks Proposition 1 on every setting. Section 8 maps released and fresh RL results onto three regimes, and Section 9 turns the map into rules.

## 2 Related work

**RL evaluation.** Colas et al. (2018) gave power analyses for choosing a fixed number of seeds. Henderson et al. (2018) showed that a handful of seeds cannot separate typical effects. Agarwal et al. (2021) introduced stratified-bootstrap intervals for aggregate metrics (`rliable`); their optimality-gap transform defines our aggregate seed. Jordan et al. (2020) and Patterson et al. (2023) treat the design of RL experiments more broadly. All of these size or summarize a fixed-\(n\) experiment. We treat the stopping rule as part of the design and price it in seeds.

**Anytime-valid inference.** Howard et al. (2021) built time-uniform nonparametric confidence sequences and showed that uniformity over time can be had at an iterated-logarithm rate, so the width price of anytime validity is small. Waudby-Smith and Ramdas (2023) gave betting confidence sequences for bounded means, including the predictable plug-in wager and the empirical-Bernstein (EB) sequence we use, and showed they are tighter than earlier nonparametric sequences; their comparisons stay within the distribution-free family. Pérez-Ortiz et al. (2024) derived an anytime t-test as an e-process from group invariance, which fills the parametric anytime cell with no maximum sample size. Johari et al. (2022) brought always-valid p-values to A/B testing with a mixture sequential probability ratio test under a Gaussian model and documented the peeking inflation we measure. Group-sequential designs (Pocock, 1977; O'Brien and Fleming, 1979; Lan and DeMets, 1983) are the clinical answer when a maximum can be planned. Ramdas et al. (2023) and Grünwald et al. (2024) review the e-value framework.

**Sequential tests built for RL.** AdaStop (Mathieu et al., 2024) is the closest prior work. It is a group-sequential permutation test for comparing agents. Scores arrive in \(K\) interims of \(N\) runs per agent, the statistic is the absolute difference of the summed scores, and the boundary at each interim is a quantile of the permutation distribution among the permutations not yet rejected. It handles several agents with a step-down correction and assumes no bound on the scores. Its error bound is non-asymptotic for the null that the score distributions are equal; the authors leave non-asymptotic control for equality of means as future work. It needs \(N\) and \(K\) before the first run and compares unpaired samples. The `seqbench` package (Leite et al., 2026) builds confidence sequences for the mean paired difference of two algorithms with an equivalence margin, which is the distribution-free anytime cell of our table offered as software. Neither work prices the guarantees separately, and neither gives a lower bound on the seeds a bounded-mean test needs. We ran AdaStop next to the other tests on the synthetic, BBF-aggregate and fresh-run settings (Sections 5 and 6, Appendix B).

**What is new.** None of the tests is ours. New here are (i) a parametric and a distribution-free anytime test side by side, each also read at a fixed \(n\), so that the seed cost splits into an anytime factor and a distribution-free factor; (ii) a lower bound on the second factor that covers every clipped wager; (iii) evidence that tightening the bound after looking voids the guarantee on most paths; and (iv) a regime map measured on released RL results and fresh runs. Howard et al. (2021) bound the width price of uniformity over time, and Remark 1 records the test-level counterpart.

## 3 Setup and tests

We observe paired differences \(x_1, x_2, \ldots\) on the raw score scale and test \(H_0: \mathbb E[x] = 0\) two-sided at \(\alpha = 0.05\). Tests that need \([0,1]\) rescale from a declared interval \([L, H]\), \(u_i = (x_i - L)/(H - L)\), null at \(m_0 = -L/(H - L)\); an observation outside the interval is clipped and the violation recorded, since the guarantee is void on that path. A test is *anytime-valid* if \(\mathbb P_{H_0}(\exists n: R_n = 1) \le \alpha\); *distribution-free on \([L,H]\)* if the guarantee holds for every mean-zero distribution supported there.

**Three nulls.** "Mean zero" is a different null for each family, and the nulls are nested.
- \(\mathcal H_{\text{bet}}\): the differences lie in \([L,H]\) and each has conditional mean zero given the past. Nothing else is assumed, so the two agents' score distributions may differ in variance, skew and number of modes. The betting test and EB-CS have a finite-sample guarantee on all of \(\mathcal H_{\text{bet}}\).
- \(\mathcal H_{\text{eq}}\): the two agents' scores have the same distribution. This is the null of a two-sample permutation test, and the one under which AdaStop's error bound is non-asymptotic (Mathieu et al., 2024). It implies mean zero, so \(\mathcal H_{\text{eq}} \subset \mathcal H_{\text{bet}}\) when the scores are bounded.
- \(\mathcal H_{\text{norm}}\): the differences are i.i.d. \(\mathcal N(0, \sigma^2)\) for some \(\sigma\). The t-test, the group-sequential designs and the t e-process are exact here and approximate elsewhere.

Two agents with equal means and unequal distributions are in \(\mathcal H_{\text{bet}}\) and in neither of the others. That is the case a practitioner has when one agent is as good on average and less reliable, and Section 5 tests it directly.

**What is reported, and its uncertainty.** For each setting and test we report \(n_{80}\), the smallest \(n\) at which the share of paths that have rejected by \(n\) is 0.8, and the mean stopping time \(\mathbb E[n]\) with non-rejecting paths counted at the cap. A power setting uses 400 simulated paths with a cap of 200 pairs unless stated; the standard error of \(n_{80}\) is 1–2 seeds. A null uses 1,000 paths, so a rejection rate has standard error 0.007 near 0.05 and 0.016 near 0.5. Where a row is written \(>\!N\) (\(r\)%), the test had rejected on \(r\)% of paths at the cap \(N\). The tests' settings (\(\alpha\), five looks, the prior scale \(g\), the clip constant \(c\)) are the same in every setting and were not tuned on the data; \(g = 0.3\) is reported as a sensitivity check.

| | Parametric | Distribution-free on \([L,H]\) |
|---|---|---|
| Fixed \(n\) | one-look t-test | betting martingale, one look (Markov) |
| Anytime | t-test e-process; group-sequential to \(n_{\max}\) | betting martingale, first crossing (Ville); EB confidence sequence |

*The 2×2 table of guarantees and the tests that fill it.*

*One-look t-test*: reject at the committed \(n\) if \(p < \alpha\); under normality \(n_{80} \approx 7.85\,\sigma^2/\delta^2\). *Peeking t-test* (invalid baseline): look after every seed from \(n = 2\), stop at first \(p < \alpha\). *Group-sequential*: five looks at \(k n_{\max}/5\), Pocock (constant boundary) and O'Brien–Fleming (\(c\sqrt{5/k}\)), constants calibrated by 20,000 Gaussian null paths (2.42 and 2.05), \(n_{\max} = \max(10, 2 n_{80}(\text{t}))\), cannot reject after \(n_{\max}\). *Anytime t e-process*: \(E_n = \int f_{n-1,\delta\sqrt n}(T_n)\,\mathrm d\Pi(\delta)/f_{n-1}(T_n)\) with \(\delta \sim \mathcal N(0, g^2)\), \(g = 1\) (0.3 as a check), a nonnegative martingale under \(H_0\) for every \(\sigma\) (Pérez-Ortiz et al., 2024); reject at first \(E_n \ge 1/\alpha\). *Betting test*: predictable plug-in wealth \(M_t = \prod_{i \le t}(1 + \lambda_i(u_i - m_0))\), \(\lambda_i = \mathrm{clip}((\hat\mu_{i-1} - m_0)/\hat v_{i-1}, \pm c)\), \(c = 0.99/\max(m_0, 1 - m_0) = 1.98\) at \(m_0 = 1/2\), with \(\hat v\) the running second moment about \(m_0\) and \(\lambda_1 = 0\); the anytime version rejects at first \(M_t \ge 1/\alpha\) (Ville), the one-look version at the committed \(n\) (Markov). *EB-CS*: the predictable plug-in empirical-Bernstein confidence sequence of Waudby-Smith and Ramdas (2023, Thm. 2); reject when it excludes \(m_0\). *AdaStop*: the two-agent case of Mathieu et al. (2024) with five interims of \(N\) runs per agent and 5,000 sampled relabellings, in our implementation (Appendix B); it sits outside the 2×2 table, since its guarantee is for \(\mathcal H_{\text{eq}}\) at five planned looks.

**Remark 1 (one threshold, two readings).** For a nonnegative test martingale \((M_n)\) with \(M_0 = 1\), the fixed-\(n\) test \(M_n \ge 1/\alpha\) is valid by Markov's inequality and the anytime test (first \(t\) with \(M_t \ge 1/\alpha\)) by Ville's, with the same threshold. Since \(M_n \ge 1/\alpha\) implies \(\sup_{t \le n} M_t \ge 1/\alpha\), the anytime test has rejected by \(n\) whenever the fixed-\(n\) test rejects at \(n\), so \(n_{80}(\text{anytime}) \le n_{80}(\text{fixed-}n)\). This is a standard fact about test martingales, not a result of this paper. It is why the betting column of the 2×2 table has a zero anytime price by construction. A fixed-\(n\) distribution-free test that is not a martingale read once could be cheaper than the one-look betting test, and we do not compare against one.

**Proposition 1 (seed count of a clipped bet).** Let the paired differences be i.i.d. with mean \(\delta \ne 0\) and standard deviation \(\sigma\), inside \([-h, h]\). Put \(y = x/(2h)\), \(\delta_u = \delta/(2h)\), \(\sigma_u = \sigma/(2h)\), \(m_2 = \sigma_u^2 + \delta_u^2\), \(a = \log(1/\alpha)\), \(\kappa = (\sigma^2 + \delta^2)/(2h|\delta|)\), \(n_0 = a/(c|\delta_u|) = 2h\log(1/\alpha)/(c|\delta|)\), and let \(\tau\) be the first \(n\) with \(M_n \ge 1/\alpha\).
1. *Clip binding.* The plug-in wager converges a.s. to \(\lambda_\pi = \mathrm{sign}(\delta)\min(|\delta_u|/m_2, c)\). The clip binds in the limit iff \(h|\delta| > \tfrac{c}{2}(\sigma^2 + \delta^2)\) (equivalently \(\kappa < 1/c\)), and then \(\lambda_i = \pm c\) for all but finitely many \(i\).
2. *Rate.* With \(g = \mathbb E\log(1 + \lambda_\pi y) > 0\), \(\tau/\log(1/\alpha) \to 1/g\) a.s. as \(\alpha \to 0\). When the clip binds, \(g = c|\delta_u|\,(1 - \theta c\kappa/2)\) with \(\theta \in [(1+\beta)^{-2}, (1-\beta)^{-2}]\) and \(\beta = c \sup|y|\). The count is therefore \(n_0(1 + O(\kappa))\): linear in \(h\), and independent of \(\sigma\) to first order.
3. *Lower bound for every clipped bet.* For every predictable wager with \(|\lambda_i| \le c\) and every \(n < n_0\), \(\mathbb P(\tau \le n) \le n c^2\sigma_u^2/(a - c|\delta_u| n)^2\). So 80% power needs \(n \ge n_0 - (\sigma/|\delta|)\sqrt{1.25\, n_0}\). Nonnegativity for every distribution on the interval forces \(c \le 2\), so no betting test of this form beats \(h\log(1/\alpha)/|\delta|\) by more than the \(\sqrt{n_0}\,\sigma/\delta\) term.
4. *Finite-\(\alpha\) approximation (informal).* Treating \(\log M_n\) as Brownian motion with drift \(g\) and variance \(\mathrm{Var}\log(1 + \lambda_\pi y)\), \(n_{80} \approx 1 + {}\)the 0.8-quantile of its first passage to \(a\). This ignores the plug-in's warm-up, which matters when \(|\delta|/\sigma < 1\).

*Proof sketch* (full proofs in Appendix A). (1) The running mean and second moment converge by the strong law, and the clip is continuous. (2) \(\log(1 + \lambda y)\) is 50-Lipschitz in \(\lambda\) on the admissible range, so \(\tfrac1n\log M_n \to g\); bracket the first and last crossing; a second-order Taylor bound with Lagrange remainder gives \(g\). (3) \(\log(1+z) \le z\) gives \(\log M_t \le c|\delta_u|\,t + Z_t\) with \(Z_t = \sum\lambda_i(y_i - \delta_u)\) a martingale, \(\mathbb E Z_n^2 \le n c^2 \sigma_u^2\); then apply Doob's maximal inequality. \(\square\)

Where the clip binds and the t-test is off its small-sample floor, parts 2 and 3 give the betting multiplier over the t-test as \(\approx 0.39\,(h/\sigma)(|\delta|/\sigma)\). It is the product of the bound-to-noise ratio and the standardized effect, not \(h/\sigma\) alone.

## 4 Data

**Synthetic.** \(x = \mathrm{Beta}(a,b) - \mathrm{Beta}(b,a)\), concentration \(a + b \in \{8, 24, 80\}\), gap 0.14, sd 0.234 / 0.141 / 0.077, bound \([-1,1]\); nulls with \(a = b\), plus Gaussian, \(t_3\), and skewed-exponential nulls at sd 0.1.

**BBF on Atari-100k** (Schwarzer et al., 2023): per-run human-normalized scores for BBF and five ablations, 55 games, 12–60 runs per game, clipped to \([0,1]\) (the optimality-gap transform), so a paired difference is in \([-1,1]\) by construction. An *aggregate seed* draws one run per game per algorithm and averages over 55 games (sd 0.028–0.030, \(h/\mathrm{sd} \approx 34\)); a *single-game seed* is one paired difference on one game (sd 0.03–0.44, heavy-tailed, bimodal); eight games were fixed by a pre-stated rule. Nulls: BBF against itself.

**TD-MPC2** (Hansen et al., 2024): per-seed results for TD-MPC2, DreamerV3, SAC, TD-MPC on 39 DMControl tasks (reward/1000) and 50 Meta-World tasks (success), three seeds per task. Aggregate seeds over all tasks (sd 0.009–0.041, gaps 0.05–0.55) and *five-task slices* (a random five tasks per path; sd 0.09–0.17).

**Fresh runs.** We trained DQN (Adam \(10^{-3}\), Polyak target), Double DQN, and DQN at \(3 \times 10^{-4}\) on CartPole, Acrobot and five MinAtar games (Young and Tian, 2019): Breakout, Space Invaders, Asterix, Freeway and Seaquest. The agents' hyperparameters were set once by hand and not tuned; the object of study is the tests, and the agents only have to differ. Score = mean of 10 evaluation returns, mapped to \([0,1]\) by a rule fixed in advance (CartPole \(R/500\), Acrobot \((R+500)/500\), MinAtar \(\min(R/100,1)\)). The pools are 60/40/40 seeds per agent on classic control, 40/30/30 on Space Invaders, 200 per agent on Breakout and 100 per agent on Asterix, Freeway and Seaquest: 1,880 runs. The last four pools (1,500 runs) were trained by a batched GPU trainer that uses the seeds and random-number streams of the run-by-run trainer. Retraining the same Breakout seeds with the other trainer or on another machine changed individual scores, by 0.006–0.035 on average, and left their distribution where it was (two-sample KS \(p\) = 0.11–0.99; Appendix C). We therefore never mix trainers or machines within a pool, and keep two earlier Breakout pools (30–40 and 100 seeds per agent) as replicates. CartPole and Acrobot scores are bimodal (sd 0.18–0.33) and Breakout and Freeway are tight (sd 0.014–0.037). On Asterix and Seaquest the agents barely learned in 100,000 steps (mean evaluation return 0.3–0.6), so the scores sit within 0.02 of zero (sd 0.002–0.003). We keep them as the extreme case of noise far inside the declared interval. A *genuine paired stream* is a random disjoint pairing of A's seeds with B's (no run reused; 400 pairings per setting; cap = pool size); a *genuine null* pairs an agent's seeds with themselves disjointly (1,000 permutations). The same pools are also run as bootstrap streams to 200.

## 5 Validity

| Null | sd | peek t | Pocock | OBF | anytime t | betting | EB-CS | one-look t (\(n{=}10\)) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| beta, conc. 8 / 24 / 80 | 0.24 / 0.14 / 0.08 | 0.43 / 0.45 / 0.41 | 0.051 / 0.055 / 0.052 | 0.049 / 0.061 / 0.034 | 0.034 / 0.036 / 0.031 | 0.030 / 0.014 / 0.001 | 0.000 | 0.046 / 0.039 / 0.049 |
| Gaussian / \(t_3\) | 0.10 / 0.09 | 0.42 / 0.42 | 0.051 / 0.050 | 0.047 / 0.055 | 0.030 / 0.028 | 0.003 / 0.006 | 0.000 | 0.046 / 0.048 |
| skewed exponential | 0.10 | 0.54 | 0.055 | 0.058 | **0.109** | 0.003 | 0.000 | **0.111** (0.12 at \(n{=}5\)) |
| BBF vs BBF, aggregate | 0.029 | 0.43 | 0.057 | 0.046 | 0.040 | 0.000 | 0.000 | 0.052 |
| BBF vs BBF, Pong / Kangaroo / Frostbite | 0.19 / 0.36 / 0.31 | 0.39 / 0.36 / 0.41 | 0.036 / 0.047 / 0.049 | 0.044 / 0.054 / 0.043 | 0.017 / 0.014 / 0.028 | 0.022 / 0.023 / 0.024 | 0.000 | 0.034 / 0.035 / 0.050 |
| TD-MPC2, six nulls | 0.007–0.068 | 0.38–0.45 | 0.040–0.055 | 0.034–0.051 | 0.021–0.039 | 0.000–0.003 | 0.000 | 0.036–0.058 |
| fresh DQN, 14 genuine nulls | 0.003–0.419 | 0.16–0.38 | 0.007–0.065 | 0.038–0.062 | 0.001–0.034 | 0.000–0.022 | 0.000 | 0.019–0.064 |

*Table 1. Rejection rate of a true null at nominal 0.05; 1,000 paths per null, standard error 0.007 near 0.05. Bold: above 0.08. The six TD-MPC2 nulls are the TD-MPC2 aggregate, the SAC aggregate and a five-task slice on each of two suites. The fresh nulls have 15–100 disjoint pairs per path.*

Peeking was the failure: 36–54% within 200 looks, and 16–38% within 15–100 looks on exact nulls built from independent runs. The group-sequential designs stayed at or below 0.065 on every null, including the skewed one, because their first look is late. The anytime t e-process and the one-look t-test failed in the same place and by the same amount (10.9% and 12% on the skewed null at small \(n\)); the e-process is the t-test's small-\(n\) non-normality made visible at every \(n\), and \(g = 0.3\) halved it. The betting test never exceeded 3% and was very conservative when the noise was far inside the bound, the same mechanism that costs it power. EB never rejected a true null.

**AdaStop and the three nulls.** Table 2 draws the two agents' scores separately, so that AdaStop and the paired tests see the same runs.

| Null | what is equal | Pocock | anytime t | betting | one-look t (\(n{=}10\)) | AdaStop, 5 × 5 runs | AdaStop, 5 × 20 runs |
|---|---|---:|---:|---:|---:|---:|---:|
| beta (3), Gaussian, BBF vs BBF | distributions | 0.044–0.060 | 0.025–0.046 | 0.000–0.027 | 0.042–0.053 | 0.043–0.059 | 0.040–0.059 |
| fresh DQN pools split in two (5 environments) | distributions | 0.038–0.060 | 0.011–0.029 | 0.000–0.018 | 0.040–0.056 | 0.039–0.051 | 0.051 (Breakout) |
| skewed (exponential, sd 0.1) vs tight (sd 0.01) | means only | 0.078 | **0.119** | 0.008 | **0.100** | **0.165** | **0.093** |
| solves 20% of runs vs always scores 0.2 | means only | 0.064 | **0.323** | 0.034 | **0.106** | **0.321** | **0.133** |
| Gaussian sd 0.1 vs Gaussian sd 0.01 | means only | 0.059 | 0.036 | 0.004 | 0.054 | **0.107** | 0.055 |

*Table 2. Rejection rates when the mean difference is zero; 1,000 paths per null. AdaStop is run with five interims of 5 or 20 runs per agent. Bold: above 0.08.*

When the two score distributions were equal, AdaStop held its level on all ten nulls (0.039–0.059). When only the means were equal it did not: it rejected 11–32% of the time at five runs per interim and 5.5–13% at twenty. This is outside the null its guarantee covers, as its authors state, and it is the case of an agent that is as good on average and less reliable. A rejection there is not wrong about the agents, which do differ, but it is not evidence about the mean. The t-based tests inflated on the two skewed cases as well. Only the betting test stayed below \(\alpha\) on all three (at most 0.034), which is what a guarantee on \(\mathcal H_{\text{bet}}\) promises.

## 6 Cost, decomposed

| Setting | gap | sd | \(h/\mathrm{sd}\) | one-look t | Pocock | OBF | anytime t | betting, one look | betting, anytime | EB-CS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| beta, conc. 8 | 0.140 | 0.234 | 4.3 | 23 | 35 | 35 | 43 | 44 | 42 | 131 |
| beta, conc. 24 | 0.142 | 0.141 | 7.1 | 11 | 16 | 16 | 18 | 32 | 32 | 118 |
| beta, conc. 80 | 0.139 | 0.077 | 13 | 5 | 8 | 8 | 9 | 27 | 27 | 112 |
| beta, conc. 80, bound \(\pm 0.5\) | 0.141 | 0.078 | 6.4 | 5 | 8 | 8 | 9 | 16 | 16 | 57 |
| BBF vs −SPR / −Resets / −WD / +sticky / RR8, aggregate | +0.031 / +0.102 / +0.009 / +0.027 / −0.030 | 0.029 | 34 | 9 / 3 / 83 / 11 / 10 | 12 / 4 / 133 / 18 / 12 | 16 / 6 / 133 / 18 / 16 | 16 / 6 / 138 / 19 / 17 | 111 / 34 / >200 / 126 / 114 | 111 / 34 / >200 / 126 / 114 | >200 / 149 / >200 / >200 / >200 |

*Table 3. Seeds to 80% power, \(n_{80}\); 400 paths per setting, standard error 1–2 seeds.*

**Anytime added nothing inside the betting family.** One-look and first-crossing betting have the same \(n_{80}\) on every row (44/42, 32/32, 27/27, 16/16, 111/111, 34/34, 126/126, 114/114). Remark 1 says the anytime version cannot be worse; on the alternative the wealth is nearly monotone, so it is not measurably better either.

**Anytime costs 1.6–2.0× inside the parametric family, with no maximum.** The e-process needs 43/23, 18/11, 9/5 and 16/9, 6/3, 138/83, 19/11, 17/10; expected stopping times are 1.1–1.7× the t-test's committed \(n\). Five-look group-sequential designs are slightly cheaper at \(n_{80}\) because they are handed \(n_{\max}\), and equivalent in \(\mathbb E[n]\).

**The bound is the cost.** The betting multiplier over the t-test is 1.8× at \(h/\mathrm{sd} = 4.3\), 2.9× at 7.1, 5.4× at 13, 11–12× at 34. Halving the bound on conc. 80 (legitimate: no draw of 160,000 exceeded 0.45) cuts the betting cost from 27 to 16 and moves nothing else. The betting counts (42, 32, 27) barely move while the noise falls threefold and the t-test's fall from 23 to 5: the count is governed by the unit-scale gap, as Proposition 1 says. EB (112–131, mostly >200) shows that variance adaptivity does not escape the bound. Proposition 1.3 says why: the lower bound covers every predictable wager, and the binding constraint is capital reserved for an observation at the edge of the interval.

**AdaStop cost what a group-sequential design costs.** Table 4 gives AdaStop the budget the group-sequential designs are given, in five interims.

| Setting | one-look t | Pocock | anytime t | betting | AdaStop (budget) |
|---|---:|---:|---:|---:|---:|
| beta, conc. 8 / 24 / 80 | 25 / 11 / 5 | 35 / 16 / 8 | 46 / 18 / 9 | 43 / 32 / 27 | 36 (45) / 16 (20) / 8 (10) |
| BBF vs −SPR / −Resets / −WD / +sticky / RR8 | 10 / 3 / 83 / 11 / 9 | 14 / 4 / 130 / 18 / 16 | 16 / 6 / 144 / 19 / 16 | 111 / 34 / >200 / 125 / 114 | 12 (20) / 6 (10) / 132 (165) / 15 (25) / 12 (20) |
| Acrobot, DQN / Double DQN vs lr \(3{\times}10^{-4}\) | 18 / 10 | 27 / 16 | 31 / 16 | 30 / 17 | 28 (35) / 12 (20) |
| Breakout, DQN / Double DQN vs lr \(3{\times}10^{-4}\) | 8 / 7 | 13 / 13 | 14 / 14 | 80 / 79 | 12 (20) / 12 (20) |
| Freeway, DQN / Double DQN vs lr \(3{\times}10^{-4}\) | 14 / 16 | 21 / 27 | 25 / 28 | 128 / 142 | 18 (30) / 21 (35) |
| Seaquest, DQN / Double DQN vs lr \(3{\times}10^{-4}\) | 21 / 17 | 35 / 26 | 37 / 29 | >200 / >200 | 27 (45) / 28 (35) |

*Table 4. Runs per agent to 80% power when both agents' scores are drawn (bootstrap streams for the fresh pools); 400 paths. AdaStop can stop only at multiples of its interim size. The other columns differ from Table 3 by a seed or two because the draws differ.*

AdaStop needed 1.2–2.0 times the one-look t-test, and between 0.75 and 1.5 times Pocock, which is within one interim on every row. In expected runs it matched Pocock (for example 10.9 against 10.2 on BBF vs −SPR, and 9.2 against 9.4 on Breakout). It asks for no bound and no normality, so on the tight settings it is far cheaper than the betting test: 12 runs against 111 on BBF vs −SPR. What it gives up is in Table 2: its level is for equal distributions, and it needs the budget before the first run.

**Tightening after looking is not free** (BBF vs −SPR aggregate, sd 0.029). Half-width 1 / 0.5 / 0.25 / 0.1 / 0.05 costs 111 / 60 / 34 / 19 / 16 betting seeds against 16–17 for the e-process. Proposition 1 predicts 110 / 59 / 33 / 17 / 13 with lower bounds 90 / 44 / 21 / 9 / 5. But at 0.1 the bound was violated on 83% of 200-seed paths, and at 0.05 on 100%. A bound of 0.1 is 3.4 standard deviations and looks safe from ten seeds. Only bounds at 8.6 standard deviations or more held on every path, and they cost 3.8× and 6.7× the t-test.

## 7 Proposition 1 on the data

`code/s4_prop2.py` rebuilds each setting's paired-difference distribution with the draw functions the tests ran on, computes every quantity in Proposition 1, and compares it with the measured count.

![Proposition 1 check](figures/fig6_prop2_check.png){width=88%}

*Figure 1. Every power setting in the paper. Left: measured betting \(n_{80}\) against Proposition 1's first-passage prediction (filled) and its lower bound (open); the dotted line is equality. Right: measured \(n_{80}\) over the leading term \(n_0 = 2h\log(1/\alpha)/(c\delta)\), against \(\kappa\).*

| Data | settings | resolved | clip binds (resolved) | measured \(\ge\) lower bound | first-passage within 10% | median under-prediction | lower bound > cap (unresolved) |
|---|---:|---:|---:|---:|---:|---:|---:|
| synthetic beta | 4 | 4 | 4 | 4 | 4 | 3% | 0 of 0 |
| BBF aggregate (incl. bound sweep) | 9 | 8 | 8 | 8 | 6 | 2% | 1 of 1 |
| BBF single game | 16 | 11 | 11 | 11 | 3 | 12% | 1 of 5 |
| TD-MPC2 aggregate (incl. bound sweep) | 16 | 16 | 16 | 16 | 16 | 0% | 0 of 0 |
| TD-MPC2 five-task slices | 6 | 5 | 5 | 5 | 3 | 3% | 0 of 1 |
| fresh DQN (genuine and bootstrap) | 42 | 10 | 10 | 10 | 8 | 3% | 21 of 32 |

*Table 5. Proposition 1 against every power setting. A setting is resolved when the betting test reached 80% power within its cap.*

Four things follow. (a) The clip binds on all 54 settings the betting test resolves within its cap (\(\lambda^\ast\) 2.0–35.0 against \(c = 1.98\)); every setting where it does not bind is unresolved. (b) No measured \(n_{80}\) is below the lower bound of part 3, and no unresolved setting rejects more often at its cap than the bound allows. On 23 of the 39 unresolved settings the bound alone proves that 80% power within the cap is impossible. (c) The leading term \(n_0\) is within 25% of the measured count where \(\kappa < 0.1\), and the measured count is up to 3.6 times \(n_0\) where \(\kappa\) approaches \(1/c\). (d) The first-passage refinement is within 6 seeds (median error 0 seeds) on the 36 settings with \(|\delta|/\sigma \ge 1\), and 11% low in the median (at most 29%) on the 18 with \(|\delta|/\sigma < 1\), where the plug-in's warm-up is long. On the TD-MPC2 aggregates, where a t-test needs 2–4 seeds, the betting test's 8–64 sit 1–8 seeds above the lower bound. On the 10 settings with \(\kappa < 0.1\) where the t-test is off its floor (\(n_{80} \ge 8\)), the measured multiplier is 0.80–1.12 times the formula \(0.39\,(h/\sigma)(|\delta|/\sigma)\). On the other 17 off-floor settings it is up to 3.3 times the formula, as part 2's \(1 + O(\kappa)\) factor says it should be.

## 8 Three real-data regimes

**Noise fills the bound: single Atari games.** On eight games against two ablations (gaps −0.36 to +0.23, sd 0.03–0.44), where \(h/\mathrm{sd} < 6\) the betting test needs about the same as the e-process and is ahead on six of eight rows (ChopperCommand RR8 26 vs 26; −SPR 30 vs 36; Frostbite 72 vs 77; Kangaroo 64 vs 85; Zaxxon −SPR 71 vs 79; Asterix RR8 52 vs 55; Qbert 77 vs 83). Where \(h/\mathrm{sd} > 10\), the e-process is 2× cheaper (Hero RR8 25 vs 56) or the betting test does not finish (Alien). The distributional guarantee comes for roughly nothing exactly when the data are bimodal enough to want it.

![Regime map](figures/fig7_regime_map.png){width=62%}

*Figure 2. Every real-data power setting, at its bound-to-noise ratio and standardized effect, coloured by the betting test's \(n_{80}\) over the anytime t e-process's. Black: Proposition 1's clip-binding boundary (the clip binds to its right). Dotted: the predicted betting multiplier over the one-look t-test. Triangles: the betting test did not reach 80% power within the cap; the colour is a lower bound.*

**Enormous effects, loose bound: TD-MPC2.** Aggregate gaps are 0.05–0.55 at sd 0.009–0.041 (\(\delta/\sigma\) 2–24). The t-test needs 2–4 seeds and the betting test 8–64, ordered by the gap (8 at 0.55, 12–13 at 0.30–0.35, 18 at 0.20, 23–26 at 0.14–0.16, 38 at 0.09, 64 at 0.05), within 1–8 seeds of Proposition 1's lower bound and 0–1 of its first-passage prediction (per-comparison rows in Appendix C). The multiplier is 4–16×, the largest in the paper, because the t-test is so cheap. The e-process has a floor of five observations regardless of effect (with one to three degrees of freedom its likelihood ratio cannot reach 20 under the \(g = 1\) prior), so its multiplier is 1.7–2.5× here. The bound sweep repeats (TD-MPC2 vs TD-MPC: 23 → 13 → 8 on DMControl and 64 → 34 → 19 on Meta-World at \(h = 1, 0.5, 0.25\), no violations; 6 and 10 at 0.1, with 100% and 87% of paths violated). Five-task slices (\(h/\mathrm{sd} = 6\)–\(11\)) land between: t 3–28, e-process 5–69, betting 10 to >200; multipliers 3–11× over the t-test and 2–6× over the e-process.

**Fresh seeds, no resampling.** Every stream above is a resample from a released pool. Table 6 uses only disjoint pairings of independent runs we trained. It lists the comparisons on which some test reached 80% power well inside the pool; the other comparisons, the bootstrap streams from the same pools and the earlier Breakout pools are in Appendix C.

| Comparison | gap | sd | \(h/\mathrm{sd}\) | pairs | one-look t | Pocock | anytime t | betting | Prop. 1: lower bound / first-passage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Acrobot, DQN vs lr \(3{\times}10^{-4}\) | +0.321 | 0.430 | 2.3 | 40 | 18 | 27 | 28 | **28** | 7 / 23 |
| Acrobot, Double DQN vs lr \(3{\times}10^{-4}\) | +0.391 | 0.368 | 2.7 | 40 | 9 | 12 | 16 | **16** | 7 / 15 |
| Breakout, DQN vs lr \(3{\times}10^{-4}\) | +0.044 | 0.039 | 25 | 200 | 8 | 13 | 14 | **77** | 62 / 78 |
| Breakout, Double DQN vs lr \(3{\times}10^{-4}\) | +0.044 | 0.038 | 26 | 200 | 8 | 13 | 14 | **78** | 63 / 79 |
| Freeway, DQN vs lr \(3{\times}10^{-4}\) | −0.028 | 0.033 | 31 | 100 | 13 | 17 | 22 | **>100 (0%)** | 98 / 125 |
| Freeway, Double DQN vs lr \(3{\times}10^{-4}\) | −0.025 | 0.033 | 31 | 100 | 16 | 26 | 27 | **>100 (0%)** | 109 / 141 |
| Seaquest, DQN vs lr \(3{\times}10^{-4}\) | −0.002 | 0.004 | 269 | 100 | 20 | 30 | 35 | **>100 (0%)** | 1,201 / 1,311 |
| Seaquest, Double DQN vs lr \(3{\times}10^{-4}\) | −0.003 | 0.004 | 273 | 100 | 17 | 22 | 29 | **>100 (0%)** | 1,088 / 1,181 |

*Table 6. Genuine paired streams from fresh runs: seeds to 80% power over 400 disjoint pairings. "Pairs" is the pool size, which caps the stream.*

Three things held without resampling. First, where a count was well inside the pool, genuine and bootstrap streams agreed: over the 32 (comparison, test) cells in which both resolved and the genuine count was at most half the pool, they differed by at most 6 seeds. Nearer the pool size they did not. On Asterix, where the genuine counts were 56–99 of 100 pairs, the genuine streams reached 80% power 19–59 seeds earlier than the bootstrap. That is a property of the design and not of the tests: a disjoint pairing that uses the whole pool has the same mean difference whatever the pairing, so a genuine stream loses its variance as it exhausts the pool. We therefore read genuine counts only where they are small against the pool. Second, the regimes recurred. On bimodal Acrobot differences (\(h/\mathrm{sd}\) 2.3–2.7) the betting test cost what the e-process cost (28 against 28, 16 against 16). On tight Breakout differences (\(h/\mathrm{sd}\) 25–26, \(\delta/\sigma\) 1.1–1.2) it needed 77–78 genuine pairs against 14 for the e-process and 8 for the t-test, ten times the t-test. On Freeway it did not finish within 100 pairs and needed 129 and 144 on bootstrap streams, against 13–16 for the t-test. Seaquest is the extreme case: a gap of 0.002–0.003 at sd 0.004 took the t-test 17–20 pairs, and Proposition 1's lower bound for a betting test on \([-1, 1]\) is above 1,000. An interval declared in advance that matched the scale of the scores would have changed that; nothing computed from the scores afterwards can. Third, Proposition 1 accounted for every pool. On Breakout the betting test finished above the lower bound (62–63) and within one seed of the first-passage prediction (78–79). On Freeway the lower bounds were 98 and 109 against a pool of 100, and the test rejected on none of the 400 pairings. On the first Breakout batch, with 30 pairs, the lower bound (61–68) was above the cap and the test again never rejected.

## 9 Recommendations

1. **Never stop at the first \(p < 0.05\) after looking at every seed.** It rejected true nulls 36–54% of the time within 200 seeds and 16–38% within 15–100 fresh pairs.
2. **Committing to \(n\) and looking once: use a t-test** sized by a power analysis, and do not add seeds afterwards. It is the cheapest valid option. It inflates on skewed differences at small \(n\) (12% at \(n = 5\)).
3. **Stopping whenever you like and willing to assume near-normality: use the anytime t e-process.** It costs 1.6–2.0× the t-test at 80% power and 1.1–1.7× in expected seeds, with no planned maximum and a floor of five observations. If you can commit to a maximum, a five-look group-sequential design costs about the same and was robust to skew here. AdaStop costs the same again and assumes no normality, but its level is for equal distributions: when the agents' spreads differ, do not read its rejection as a difference in means.
4. **Not willing to assume normality: use the betting test, with the tightest interval you can defend *before* looking.** Budget at least \(h\log(1/\alpha)/|\delta|\) seeds (about \(3h/|\delta|\) at \(\alpha = 0.05\)): about 60 at a gap of 0.05 on the unit interval, however small the noise. Check the clip condition \(h|\delta| > \sigma^2 + \delta^2\) with a pilot guess. When it fails, or \(h/\sigma \lesssim 6\), expect parity with the e-process.
5. **Match the test to the regime.** Many-task aggregates (\(h/\sigma\) 24–111) call for the parametric anytime test (16 seeds vs 111 on BBF). Single games and bimodal per-environment outcomes (\(h/\sigma\) 2–6) call for the betting test, at no extra cost. In the tight regime, budget for the bound, not the noise: on Breakout 30 pairs could not resolve a gap that took 77–78, as the lower bound computed from the 30-pair pools says.

## 10 Discussion and limitations

The seeds a betting test spends buy insurance against distributions one has not seen, in an amount Proposition 1 ties to the declared interval: the count is the gap in units of the interval times \(\log(1/\alpha)\), and the lower bound shows no clipped wager avoids it. That turns "can we afford anytime validity" into "how tight an interval can we honestly declare," which is a question about the metric. A 55-task aggregate keeps the interval at \([-1,1]\) while averaging shrinks the noise. That is why a distribution-free test pays most there, and why a huge effect in standard-deviation units can still be a small one in interval units. Where the edge of the interval is reachable (a seed that solves a level against one that does not), both families make the same reservation, and the betting test is as cheap as the parametric one while being correct on the bimodal distributions the latter only models.

**Limitations.** (i) Released-data streams are resamples from 12–60 runs per game or three per task. Fresh genuine streams validate the bootstrap only up to about half the pool size (pools of 30–200 runs per agent), because a disjoint pairing loses variance as it exhausts the pool (Section 8). Counts above 100 (the betting test at 111–126 on BBF aggregates and 184 on Hero against BBF−SPR) rest on the bootstrap alone. The TD-MPC2 per-task pools of three are too thin for per-task comparisons, and we report none. (ii) The fresh runs are three variants of one algorithm family on seven small environments, with hand-set hyperparameters, at 30,000–100,000 steps, and on Asterix and Seaquest the agents barely learned. Retraining is not bit-reproducible across machines or trainers (the same Breakout seeds moved by 0.006–0.035 on average), so a pool should come from one trainer in one place, as each of ours did. (iii) Seeds within a configuration share code and hyperparameters, which induces dependence no test here models. Proposition 1 assumes i.i.d. differences, and a five-task slice is i.i.d. only given the slice. (iv) Proposition 1's parts 1–3 are theorems for the plug-in test we run. Part 3 is loose by a factor of up to 5.5 where \(\kappa\) is not small. Part 4 is a heuristic, 11% low in the median when \(|\delta|/\sigma < 1\). Part 2's \(\alpha \to 0\) rate says nothing about the finite-\(\alpha\) constant beyond the bracket. Other wagers (hedged, mixture, or ONS-style) are covered by part 3 but not by parts 1–2. (v) Group-sequential designs were given \(n_{\max} = 2 n_{80}(\text{t})\), knowledge a practitioner would need from a power analysis. The e-process's prior scale moves \(n_{80}\) by −2 to +6 seeds. (vi) We did not try bounds that adapt validly over time. (vii) AdaStop was run in our own implementation of its two-agent case with sampled relabellings (Appendix B); we did not test its multi-agent procedure, and the three nulls with equal means and unequal distributions are constructed, not RL data. (viii) Monte Carlo error is stated in Section 3; we give no interval for a range quoted across settings, which describes those settings and no others.

## 11 Conclusion

A valid sequential comparison costs more seeds than an invalid one, and that cost is two multipliers, not one. Stopping whenever you like costs 1.6–2.0× under a Gaussian model and 1× within the betting family. Being right about every distribution on a declared interval costs about \(h\log(1/\alpha)/|\delta|\) seeds once the noise is well inside the interval. That is a provable floor for every clipped betting test, and it cannot be lowered by tightening the interval after looking. Parametric anytime tests suit aggregates and anyone willing to assume normality. Distribution-free betting suits single games, bimodal outcomes, skewed differences, and anyone who is not. AdaStop is priced like a group-sequential design and is valid for equal distributions, which is a different null from equal means.

## References

Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., and Bellemare, M. G. (2021). Deep reinforcement learning at the edge of the statistical precipice. NeurIPS.

Colas, C., Sigaud, O., and Oudeyer, P.-Y. (2018). How many random seeds? Statistical power analysis in deep reinforcement learning experiments. arXiv:1806.08295.

Darling, D. A. and Robbins, H. (1967). Confidence sequences for mean, variance, and median. Proceedings of the National Academy of Sciences, 58(1):66–68.

Grünwald, P., de Heide, R., and Koolen, W. (2024). Safe testing. Journal of the Royal Statistical Society Series B, 86(5):1091–1128.

Hansen, N., Su, H., and Wang, X. (2024). TD-MPC2: Scalable, robust world models for continuous control. ICLR.

Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., and Meger, D. (2018). Deep reinforcement learning that matters. AAAI.

Howard, S. R., Ramdas, A., McAuliffe, J., and Sekhon, J. (2021). Time-uniform, nonparametric, nonasymptotic confidence sequences. Annals of Statistics, 49(2):1055–1080.

Johari, R., Koomen, P., Pekelis, L., and Walsh, D. (2022). Always valid inference: Continuous monitoring of A/B tests. Operations Research, 70(3):1806–1821.

Jordan, S. M., Chandak, Y., Cohen, D., Zhang, M., and Thomas, P. S. (2020). Evaluating the performance of reinforcement learning algorithms. ICML.

Lan, K. K. G. and DeMets, D. L. (1983). Discrete sequential boundaries for clinical trials. Biometrika, 70(3):659–663.

Leite, Ospina, and Ferraz (2026). seqbench: Sequential benchmarking of algorithms with anytime-valid inference. R package, CRAN. doi:10.32614/CRAN.package.seqbench.

Mathieu, T., Della Vecchia, R., Shilova, A., Centa de Medeiros, M., Kohler, H., Maillard, O.-A., and Preux, P. (2024). AdaStop: Adaptive statistical testing for sound comparisons of deep RL agents. Transactions on Machine Learning Research. arXiv:2306.10882.

O'Brien, P. C. and Fleming, T. R. (1979). A multiple testing procedure for clinical trials. Biometrics, 35(3):549–556.

Patterson, A., Neumann, S., White, M., and White, A. (2023). Empirical design in reinforcement learning. arXiv:2304.01315.

Pérez-Ortiz, M. F., Lardy, T., de Heide, R., and Grünwald, P. D. (2024). E-statistics, group invariance and anytime-valid testing. Annals of Statistics, 52(4):1410–1432.

Pocock, S. J. (1977). Group sequential methods in the design and analysis of clinical trials. Biometrika, 64(2):191–199.

Ramdas, A., Grünwald, P., Vovk, V., and Shafer, G. (2023). Game-theoretic statistics and safe anytime-valid inference. Statistical Science, 38(4):576–601.

Robbins, H. (1970). Statistical methods related to the law of the iterated logarithm. Annals of Mathematical Statistics, 41(5):1397–1409.

Schwarzer, M., Obando-Ceron, J., Courville, A., Bellemare, M. G., Agarwal, R., and Castro, P. S. (2023). Bigger, better, faster: Human-level Atari with human-level efficiency. ICML.

Ville, J. (1939). Étude critique de la notion de collectif. Gauthier-Villars, Paris.

Waudby-Smith, I. and Ramdas, A. (2023). Estimating means of bounded random variables by betting. Journal of the Royal Statistical Society Series B.

Young, K. and Tian, T. (2019). MinAtar: An Atari-inspired testbed for thorough and reproducible reinforcement learning experiments. arXiv:1903.03176.

## Appendix A Proofs of Proposition 1

Notation as in Proposition 1 (Section 3). The observations \(y_1, y_2, \ldots\) are i.i.d. on \([-\tfrac12, \tfrac12]\) with mean \(\delta_u \ne 0\), variance \(\sigma_u^2\), second moment \(m_2 = \sigma_u^2 + \delta_u^2 > 0\); \(\mathcal F_{i}\) is generated by \(y_1, \ldots, y_i\); a wager \(\lambda_i\) is predictable if it is \(\mathcal F_{i-1}\)-measurable; \(\log M_n = \sum_{i \le n}\log(1 + \lambda_i y_i)\). With \(|\lambda_i| \le c = 1.98\), every factor is at least \(1 - c/2 = 0.01\), so every \(\log\) is finite.

*Part 1.* The plug-in wager is \(\lambda_i = \mathrm{clip}(\hat\mu_{i-1}/\hat v_{i-1}, \pm c)\), with \(\hat\mu_{i-1}\) and \(\hat v_{i-1}\) the running mean of \(y\) and of \(y^2\) (equivalently, of \(u - m_0\) and \((u - m_0)^2\)). By the strong law, \(\hat\mu_{i-1} \to \delta_u\) and \(\hat v_{i-1} \to m_2 > 0\) almost surely, so the unclipped ratio converges to \(\delta_u/m_2\) and, the clip being continuous, \(\lambda_i \to \lambda_\pi\). If \(|\delta_u|/m_2 > c\), the unclipped ratio has absolute value above \(c\) and the sign of \(\delta_u\) for all large \(i\), so \(\lambda_i = \mathrm{sign}(\delta_u)\,c\) eventually. If \(|\delta_u|/m_2 < c\), the clip is eventually inactive. Finally \(|\delta_u|/m_2 = 2h|\delta|/(\sigma^2 + \delta^2) = 1/\kappa\). \(\square\)

*Part 2.* On \(\lambda \in [-c, c]\), \(y \in [-\tfrac12, \tfrac12]\), the map \(\lambda \mapsto \log(1 + \lambda y)\) is Lipschitz with constant \(\tfrac12/(1 - c/2) = 50\). Hence \(\big|\tfrac1n\log M_n - \tfrac1n\sum_{i\le n}\log(1 + \lambda_\pi y_i)\big| \le \tfrac{50}{n}\sum_{i \le n}|\lambda_i - \lambda_\pi| \to 0\) by Part 1 and Cesàro, and the second average tends to \(g\) by the strong law. So \(\tfrac1n\log M_n \to g > 0\) almost surely; in particular \(\tau = \tau_\alpha < \infty\). As \(\alpha \to 0\), \(a = \log(1/\alpha) \to \infty\) and \(\tau_\alpha \to \infty\), because \(\max_{n \le N}\log M_n\) is finite for each \(N\). By definition \(\log M_{\tau - 1} < a \le \log M_\tau\); dividing by \(\tau\), both \(\log M_{\tau-1}/\tau\) and \(\log M_\tau/\tau\) tend to \(g\), so \(a/\tau_\alpha \to g\). For the bracket on \(g\): when the clip binds, \(z = \lambda_\pi y = c\,\mathrm{sign}(\delta_u)\,y\) satisfies \(|z| \le \beta\), \(\mathbb E z = c|\delta_u|\), \(\mathbb E z^2 = c^2 m_2\). Taylor's theorem with Lagrange remainder gives \(\log(1+z) = z - z^2/(2(1+\xi)^2)\) for some \(\xi\) between 0 and \(z\), and \((1+\xi) \in [1-\beta, 1+\beta]\), so
\(c|\delta_u| - c^2 m_2/(2(1-\beta)^2) \le g \le c|\delta_u| - c^2 m_2/(2(1+\beta)^2)\). Since \(c^2 m_2/(2 c|\delta_u|) = c\kappa/2\), this is the stated bracket. \(\square\)

*Part 3.* Since \(\log(1 + z) \le z\),
\[
\log M_t \;\le\; \sum_{i \le t}\lambda_i y_i \;=\; \delta_u\sum_{i\le t}\lambda_i + Z_t, \qquad Z_t = \sum_{i \le t}\lambda_i (y_i - \delta_u).
\]
\(Z_t\) is a martingale (each \(\lambda_i\) is predictable and \(y_i\) is independent of \(\mathcal F_{i-1}\)) with \(\mathbb E Z_n^2 = \sigma_u^2\sum_{i \le n}\mathbb E\lambda_i^2 \le n c^2\sigma_u^2\), and \(\delta_u\sum_{i \le t}\lambda_i \le c|\delta_u|\,t \le c|\delta_u|\,n\) for \(t \le n\). Therefore \(\{\tau \le n\} = \{\max_{t \le n}\log M_t \ge a\} \subseteq \{\max_{t \le n} Z_t \ge a - c|\delta_u| n\}\), and for \(n < n_0\) Doob's \(L^2\) maximal inequality gives \(\mathbb P(\tau \le n) \le n c^2\sigma_u^2/(a - c|\delta_u| n)^2\). The fixed-\(n\) reading \(\{M_n \ge 1/\alpha\}\) is a subset of \(\{\tau \le n\}\), so the bound covers it too. If \(\mathbb P(\tau \le n) \ge 0.8\) then \(a - c|\delta_u| n \le c\sigma_u\sqrt{n/0.8}\); dividing by \(c|\delta_u|\) and using \(n \le n_0\) under the square root, \(n \ge n_0 - (\sigma_u/|\delta_u|)\sqrt{1.25\,n_0}\), and \(\sigma_u/|\delta_u| = \sigma/|\delta|\). The plug-in's first wager is 0, so it places \(n - 1\) bets in \(n\) observations. For the last claim: if \(\lambda > 1/m_0\) or \(\lambda < -1/(1 - m_0)\), the factor \(1 + \lambda(u - m_0)\) is negative at \(u = 0\) or \(u = 1\), which a distribution on \([0,1]\) may put mass on. The bound is increasing in \(c\), so it holds with \(c = 2\) for every admissible wager, giving \(n_0 \ge h\log(1/\alpha)/|\delta|\). \(\square\)

Part 3 uses only \(\log(1+z) \le z\), so it is loose where the second-order term matters (\(\kappa\) not small) and tight where the clip binds hard. It needs i.i.d. observations; a five-task slice, whose tasks are drawn once per path, is i.i.d. only conditionally on the slice, and there the bound is applied per slice and averaged.

## Appendix B AdaStop as run here

`code/s4_adastop.py` implements the two-agent case of Algorithm 1 of Mathieu et al. (2024) with equal group sizes. Scores arrive in \(K = 5\) interims of \(N\) new runs per agent. At interim \(k\) the statistic is the absolute value of the sum, over the interims so far, of the difference between the two agents' block means, and its reference distribution is that of the same sum under random relabellings of the runs within each interim. We draw \(B = 5{,}000\) relabellings (the observed labelling is one of them) and discard those rejected at an earlier interim, as the algorithm prescribes. The boundary at interim \(k\) is the smallest value for which the share of all \(B\) relabellings still in play and above it, added to the level already spent, is at most \(\alpha k/K\). Two details differ from the published algorithm. It spends \(\alpha/K\) at each interim, and we let the level left unspent by the discreteness of the permutation distribution carry over to later interims. We also did not implement early acceptance, so a path that does not reject runs to the full budget.

In the power tables \(N = \lceil n_{\max}/5 \rceil\) with \(n_{\max} = \max(10, 2 n_{80}(\text{t}))\), the budget the group-sequential designs are also given. The nulls are run at \(N = 5\) and \(N = 20\). AdaStop compares unpaired samples, so its count is runs per agent, the same unit as a number of pairs.

The released package (adastop 0.1.3) could not be used for these budgets: in our hands it failed for more than about 31 runs per interim, and it evaluates relabellings one at a time. At \(N = 5\), \(K = 5\), on Gaussian scores with 1,000 paths, our implementation and our call of the package made the same decision on 94% of null paths, 95% of paths at a gap of one standard deviation, and all paths at two. The rejection rates were 0.040 and 0.102 on the null, 0.881 and 0.921 at one standard deviation, and 1.000 for both at two. We have not established whether the package's 0.102 on an equal-distribution null reflects the package or the way we called it, and every AdaStop number in this paper comes from our implementation.

## Appendix C Additional tables

| Suite, comparison | gap | sd | \(h/\mathrm{sd}\) | one-look t | Pocock | OBF | anytime t | betting | EB-CS | Prop. 1 lower bound / first-passage | \(\mathbb E[n]\): anytime t / betting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| DMC, TD-MPC2 vs DreamerV3 | +0.205 | 0.009 | 111 | 2 | 4 | 4 | 5 | 18 | 73 | 16 / 18 | 5 / 18 |
| DMC, TD-MPC2 vs SAC | +0.296 | 0.023 | 44 | 2 | 4 | 4 | 5 | 13 | 51 | 11 / 13 | 5 / 13 |
| DMC, TD-MPC2 vs TD-MPC | +0.157 | 0.022 | 45 | 3 | 4 | 6 | 5 | 23 | 96 | 20 / 23 | 5 / 22 |
| DMC, DreamerV3 vs SAC | +0.091 | 0.023 | 43 | 3 | 4 | 6 | 6 | 38 | 165 | 33 / 37 | 5 / 36 |
| DMC, TD-MPC vs SAC | +0.140 | 0.031 | 32 | 3 | 4 | 6 | 6 | 26 | 109 | 22 / 26 | 5 / 25 |
| MW, TD-MPC2 vs DreamerV3 | +0.550 | 0.032 | 31 | 2 | 4 | 4 | 5 | 8 | 28 | 7 / 8 | 5 / 8 |
| MW, TD-MPC2 vs SAC | +0.202 | 0.034 | 30 | 3 | 4 | 6 | 5 | 18 | 75 | 16 / 18 | 5 / 18 |
| MW, TD-MPC2 vs TD-MPC | +0.052 | 0.022 | 46 | 4 | 6 | 6 | 7 | 64 | >200 (0%) | 56 / 64 | 6 / 62 |
| MW, DreamerV3 vs SAC | -0.348 | 0.041 | 24 | 3 | 4 | 4 | 5 | 12 | 44 | 10 / 12 | 5 / 12 |
| MW, TD-MPC vs SAC | +0.149 | 0.033 | 30 | 3 | 4 | 6 | 6 | 24 | 101 | 21 / 24 | 5 / 23 |
| DMC, TD-MPC2 vs DreamerV3, 5-task slice | +0.221 | 0.130 | 7.7 | 3 | 4 | 6 | 5 | 31 | 139 | 28 / 32 | 5 / 23 |
| DMC, TD-MPC2 vs TD-MPC, 5-task slice | +0.163 | 0.105 | 9.5 | 4 | 6 | 8 | 8 | 43 | 189 | 30 / 37 | 7 / 34 |
| DMC, TD-MPC vs SAC, 5-task slice | +0.151 | 0.171 | 5.9 | 9 | 14 | 19 | 17 | 48 | >200 (78%) | 37 / 59 | 23 / 42 |
| MW, TD-MPC2 vs DreamerV3, 5-task slice | +0.573 | 0.145 | 6.9 | 3 | 4 | 6 | 5 | 10 | 34 | 7 / 9 | 5 / 9 |
| MW, TD-MPC2 vs TD-MPC, 5-task slice | +0.065 | 0.089 | 11 | 28 | 53 | 70 | 69 | >200 (78%) | >200 (31%) | 174 / 248 | 45 / 97 |
| MW, TD-MPC vs SAC, 5-task slice | +0.143 | 0.139 | 7.2 | 11 | 14 | 14 | 20 | 59 | >200 (76%) | 39 / 57 | 25 / 47 |

*Table 7. TD-MPC2 results (Hansen et al., 2024): seeds to 80% power on aggregate seeds and five-task slices; 400 paths, cap 200.*

| Comparison | gap | sd | \(h/\mathrm{sd}\) | stream (cap) | one-look t | Pocock | OBF | anytime t | betting | EB-CS | \(\mathbb E[n]\): anytime t / betting |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| Acrobot, DQN vs Double DQN | -0.077 | 0.345 | 2.9 | genuine (40) | >40 (7%) | >40 (4%) | >40 (8%) | >40 (1%) | >40 (2%) | >40 (0%) | 40 / 40 |
|  | -0.066 | 0.337 | 3.0 | bootstrap (200) | 176 | >200 (76%) | 200 | >200 (54%) | >200 (56%) | >200 (20%) | 158 / 146 |
| Acrobot, DQN vs lr \(3{\times}10^{-4}\) | +0.321 | 0.430 | 2.3 | genuine (40) | 18 | 27 | 27 | 28 | 28 | >40 (0%) | 19 / 20 |
|  | +0.320 | 0.436 | 2.3 | bootstrap (200) | 17 | 23 | 30 | 31 | 29 | 63 | 21 / 21 |
| Acrobot, Double DQN vs lr \(3{\times}10^{-4}\) | +0.391 | 0.368 | 2.7 | genuine (40) | 9 | 12 | 16 | 16 | 16 | >40 (12%) | 12 / 13 |
|  | +0.390 | 0.368 | 2.7 | bootstrap (200) | 10 | 14 | 14 | 17 | 16 | 46 | 12 / 13 |
| Breakout, DQN vs lr \(3{\times}10^{-4}\) | +0.044 | 0.039 | 25 | genuine (200) | 8 | 13 | 13 | 14 | 77 | >200 (0%) | 11 / 73 |
|  | +0.044 | 0.039 | 26 | bootstrap (200) | 8 | 13 | 13 | 14 | 79 | >200 (0%) | 11 / 73 |
| Breakout, Double DQN vs lr \(3{\times}10^{-4}\) | +0.044 | 0.038 | 26 | genuine (200) | 8 | 13 | 13 | 14 | 78 | >200 (0%) | 11 / 73 |
|  | +0.044 | 0.038 | 27 | bootstrap (200) | 8 | 13 | 13 | 14 | 80 | >200 (0%) | 11 / 74 |
| Asterix, DQN vs lr \(3{\times}10^{-4}\) | -0.001 | 0.004 | 232 | genuine (100) | 99 | >100 (25%) | >100 (78%) | >100 (10%) | >100 (0%) | >100 (0%) | 92 / 100 |
|  | -0.001 | 0.004 | 235 | bootstrap (200) | 158 | >200 (78%) | 200 | >200 (62%) | >200 (0%) | >200 (0%) | 144 / 200 |
| Asterix, Double DQN vs lr \(3{\times}10^{-4}\) | -0.001 | 0.004 | 244 | genuine (100) | 56 | 80 | 80 | 97 | >100 (0%) | >100 (0%) | 74 / 100 |
|  | -0.001 | 0.004 | 246 | bootstrap (200) | 75 | 114 | 114 | 129 | >200 (0%) | >200 (0%) | 87 / 200 |
| Freeway, DQN vs lr \(3{\times}10^{-4}\) | -0.028 | 0.033 | 31 | genuine (100) | 13 | 17 | 22 | 22 | >100 (0%) | >100 (0%) | 16 / 100 |
|  | -0.028 | 0.033 | 31 | bootstrap (200) | 13 | 21 | 21 | 24 | 129 | >200 (0%) | 17 / 117 |
| Freeway, Double DQN vs lr \(3{\times}10^{-4}\) | -0.025 | 0.033 | 31 | genuine (100) | 16 | 26 | 26 | 27 | >100 (0%) | >100 (0%) | 19 / 100 |
|  | -0.024 | 0.033 | 30 | bootstrap (200) | 17 | 27 | 27 | 28 | 144 | >200 (0%) | 20 / 131 |
| Seaquest, DQN vs lr \(3{\times}10^{-4}\) | -0.002 | 0.004 | 269 | genuine (100) | 20 | 30 | 30 | 35 | >100 (0%) | >100 (0%) | 25 / 100 |
|  | -0.002 | 0.004 | 270 | bootstrap (200) | 24 | 34 | 34 | 41 | >200 (0%) | >200 (0%) | 28 / 200 |
| Seaquest, Double DQN vs lr \(3{\times}10^{-4}\) | -0.003 | 0.004 | 273 | genuine (100) | 17 | 22 | 29 | 29 | >100 (0%) | >100 (0%) | 21 / 100 |
|  | -0.003 | 0.004 | 276 | bootstrap (200) | 18 | 26 | 26 | 32 | >200 (0%) | >200 (0%) | 21 / 200 |
| Breakout, DQN vs lr \(3{\times}10^{-4}\) (original pool) | +0.041 | 0.036 | 27 | genuine (30) | 8 | 13 | 13 | 14 | >30 (0%) | >30 (0%) | 11 / 30 |
|  | +0.041 | 0.036 | 28 | bootstrap (200) | 8 | 11 | 11 | 14 | 85 | >200 (0%) | 11 / 79 |
| Breakout, Double DQN vs lr \(3{\times}10^{-4}\) (original pool) | +0.046 | 0.035 | 29 | genuine (30) | 7 | 11 | 11 | 11 | >30 (0%) | >30 (0%) | 9 / 30 |
|  | +0.047 | 0.035 | 29 | bootstrap (200) | 7 | 11 | 11 | 11 | 75 | >200 (0%) | 9 / 70 |

*Table 8. Every fresh comparison on which some test reached 80% power, as genuine disjoint pairings (cap = pool size) and as bootstrap streams (cap 200). The last four rows are the first batch's 30-pair Breakout pools.*

| Null (pairs per path) | sd | peek t | Pocock | OBF | anytime t | betting | EB-CS | one-look t (\(n = 10\)) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CartPole, DQN (30) | 0.314 | 0.224 | 0.024 | 0.048 | 0.006 | 0.005 | 0.000 | 0.036 |
| CartPole, Double DQN (20) | 0.337 | 0.157 | 0.007 | 0.038 | 0.001 | 0.000 | 0.000 | 0.019 |
| Acrobot, DQN (30) | 0.419 | 0.236 | 0.045 | 0.049 | 0.012 | 0.022 | 0.000 | 0.058 |
| Acrobot, Double DQN (20) | 0.242 | 0.184 | 0.024 | 0.046 | 0.003 | 0.000 | 0.000 | 0.035 |
| Breakout, DQN (100) | 0.052 | 0.374 | 0.058 | 0.057 | 0.025 | 0.000 | 0.000 | 0.042 |
| Breakout, Double DQN (100) | 0.049 | 0.358 | 0.047 | 0.044 | 0.027 | 0.000 | 0.000 | 0.049 |
| Space Invaders, DQN (20) | 0.149 | 0.279 | 0.056 | 0.062 | 0.026 | 0.000 | 0.000 | 0.059 |
| Space Invaders, Double DQN (15) | 0.178 | 0.253 | 0.058 | 0.057 | 0.013 | 0.000 | 0.000 | 0.048 |
| Asterix, DQN (50) | 0.004 | 0.340 | 0.044 | 0.040 | 0.021 | 0.000 | 0.000 | 0.041 |
| Asterix, Double DQN (50) | 0.004 | 0.321 | 0.041 | 0.042 | 0.017 | 0.000 | 0.000 | 0.048 |
| Freeway, DQN (50) | 0.034 | 0.367 | 0.059 | 0.062 | 0.034 | 0.000 | 0.000 | 0.058 |
| Freeway, Double DQN (50) | 0.035 | 0.385 | 0.065 | 0.052 | 0.025 | 0.000 | 0.000 | 0.064 |
| Seaquest, DQN (50) | 0.003 | 0.353 | 0.045 | 0.058 | 0.018 | 0.000 | 0.000 | 0.037 |
| Seaquest, Double DQN (50) | 0.003 | 0.326 | 0.040 | 0.043 | 0.017 | 0.000 | 0.000 | 0.040 |

*Table 9. Genuine nulls on fresh runs: an agent's pool paired with itself disjointly, 1,000 permutations.*

| Agent | original pool: n, mean ± sd | 100-seed pool (CPU, run by run): n, mean ± sd | same seeds 0–29: mean abs. score change | KS p (original vs 100-seed) | mean train time (s) |
|---|---|---|---:|---:|---:|
| DQN | 40, 0.111 ± 0.034 | 100, 0.118 ± 0.028 | 0.029 | 0.11 | 135 |
| Double DQN | 30, 0.116 ± 0.032 | 100, 0.114 ± 0.037 | 0.035 | 0.63 | 142 |
| lr \(3{\times}10^{-4}\) | 30, 0.070 ± 0.014 | 100, 0.069 ± 0.013 | 0.006 | 0.99 | 135 |

*Table 10. Breakout: the first batch against the 100-seed pool trained run by run on a second machine.*

| Agent | CPU pool: n, mean ± sd | GPU pool, seeds 0–99: n, mean ± sd | GPU pool, seeds 100–199: n, mean ± sd | seeds 0–99: mean abs. score change | KS p (CPU vs GPU, seeds 0–99) | KS p (GPU 0–99 vs GPU 100–199) | Welch t p (CPU vs GPU 0–99) |
|---|---|---|---|---:|---:|---:|---:|
| DQN | 100, 0.118 ± 0.028 | 100, 0.117 ± 0.037 | 100, 0.110 ± 0.036 | 0.033 | 0.15 | 0.08 | 0.91 |
| Double DQN | 100, 0.114 ± 0.037 | 100, 0.110 ± 0.032 | 100, 0.117 ± 0.037 | 0.033 | 0.70 | 0.37 | 0.38 |
| lr \(3{\times}10^{-4}\) | 100, 0.069 ± 0.013 | 100, 0.068 ± 0.014 | 100, 0.071 ± 0.014 | 0.008 | 0.91 | 0.21 | 0.64 |

*Table 11. Breakout: the run-by-run trainer (CPU) against the batched trainer (GPU), same agents, seeds and random streams.*

Gaps between agents (mean score difference), CPU pool / GPU pool seeds 0–99 / GPU pool all seeds: DQN − Double DQN: +0.004 / +0.007 / +0.000; DQN − lr \(3{\times}10^{-4}\): +0.049 / +0.049 / +0.044; Double DQN − lr \(3{\times}10^{-4}\): +0.045 / +0.042 / +0.044



| Environment | Agent | n | mean ± sd | min | max |
|---|---|---:|---|---:|---:|
| Asterix | DQN | 100 | 0.005 ± 0.003 | 0.000 | 0.016 |
| Asterix | Double DQN | 100 | 0.005 ± 0.003 | 0.000 | 0.011 |
| Asterix | lr \(3{\times}10^{-4}\) | 100 | 0.006 ± 0.003 | 0.000 | 0.014 |
| Freeway | DQN | 100 | 0.046 ± 0.024 | 0.002 | 0.110 |
| Freeway | Double DQN | 100 | 0.049 ± 0.025 | 0.005 | 0.106 |
| Freeway | lr \(3{\times}10^{-4}\) | 100 | 0.073 ± 0.022 | 0.021 | 0.127 |
| Seaquest | DQN | 100 | 0.003 ± 0.002 | 0.000 | 0.011 |
| Seaquest | Double DQN | 100 | 0.003 ± 0.002 | 0.000 | 0.011 |
| Seaquest | lr \(3{\times}10^{-4}\) | 100 | 0.006 ± 0.003 | 0.000 | 0.015 |

*Table 12. The Asterix, Freeway and Seaquest pools (batched trainer).*

## Appendix D Sources of the numbers

| Section | Script | Output |
|---|---|---|
| 5 and 6 (synthetic, BBF) | `code/s4_extensions.py` | `results/extensions_summary.json` |
| 5 and 6 (AdaStop) | `code/s4_adastop.py` | `results/adastop_summary.json`, `results/adastop_table.md` |
| 7 | `code/s4_prop2.py` | `results/prop2_check.json` |
| 8 (TD-MPC2, fresh runs) | `code/s4_real_data.py` | `results/real_data_summary.json` |
| 4 (fresh runs) | `code/s4_fresh_runs.py`, `code/s4_fresh_runs_gpu.py` | `data/fresh/*.csv` |
| all tables and quoted numbers | `code/s4_paper_tables.py` | `results/paper_tables.md` |
| figures | `code/make_figures_real.py` | `paper/figures/` |

The batched trainer took 16.7–23.9 s per run with four games sharing one RTX 3080, against 135–142 s per run for the run-by-run trainer on four CPU workers. In 1,500-step runs the two trainers gave identical scores.
