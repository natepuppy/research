# Anytime Validity Is Nearly Free; Distribution-Free Validity Is What Costs Seeds: Decomposing the Price of Valid Sequential Comparison of RL Algorithms

*Conference-length version (RLC format). The full manuscript with proofs and appendices is `paper.md`; every number here is produced by the code in this folder (`results/paper_tables.md` lists the generated tables).*

## Abstract

Adding seeds to an RL comparison until a t-test looks significant rejects a true null 36–54% of the time at nominal 5%. Anytime-valid betting tests fix this but need 1.8–16× the seeds of a one-look t-test. We show the price is two multipliers. Filling in the 2×2 table of (fixed-\(n\) or anytime) × (parametric or distribution-free), anytime validity costs 1× inside the betting family and 1.6–2.0× inside the parametric family. The rest is the price of the declared bound. We prove when the betting test's wager clip binds, that its count then grows as \(h\log(1/\alpha)/|\delta|\) for half-width \(h\) and gap \(\delta\) whatever the noise, and that no clipped betting test does better up to a \(\sqrt n\) correction. On all 52 settings the betting test resolves, across BBF, TD-MPC2 and fresh DQN runs, the clip binds and the lower bound holds. Tightening the bound after looking voids it on 83–100% of paths. On 100 fresh MinAtar Breakout runs per agent, paired without resampling, the betting test needs 67–74 seeds where a t-test needs 6–7, inside the interval the theory gives (lower bound 58–61, first-passage prediction 69–76). We end with a regime map and five rules.

## 1 Introduction

A claim that algorithm A beats B is a claim about the mean of paired per-seed differences. RL has become careful about summarizing those means (Henderson et al., 2018; Colas et al., 2018; Agarwal et al., 2021; Patterson et al., 2023) and much less careful about *when the comparison stops*. Running a few seeds, looking, and adding seeds if the result is "almost significant" is common, unreported, and does not have type I error \(\alpha\): in every null we simulated it rejected 36–54% of the time within 200 seeds, and 18–32% within 15–50 looks on independent fresh runs.

Anytime-valid tests (Robbins, 1970; Howard et al., 2021; Ramdas et al., 2023) permit that behaviour. The betting test for bounded means (Waudby-Smith and Ramdas, 2023) is the natural RL candidate, because clipped normalized scores give paired differences in \([-1, 1]\) by construction. It also costs seeds: 1.8–16× a t-test sized for the effect in our settings. The usual reading is that this is the price of peeking. It is mostly not. The betting test bundles two guarantees, validity at every stopping time (*anytime*) and validity for every distribution on a declared interval (*distribution-free*), and almost all of the cost is the second.

**Contributions.**
1. *Two multipliers.* Tests with exactly one of the two properties fill the 2×2 table, so each property's cost can be read off a row or a column. Inside the betting family, anytime validity costs zero seeds at 80% power on every setting, because Markov's and Ville's inequalities share the threshold \(1/\alpha\) (Proposition 1). Inside the parametric family it costs 1.6–2.0× with no planned maximum (Section 6).
2. *A theory of the distribution-free price, checked on data.* Proposition 2 gives the condition under which the wager clip binds, \(h|\delta| > (c/2)(\sigma^2 + \delta^2)\). It gives the count's rate, \(2h\log(1/\alpha)/(c|\delta|)\,(1 + O(\kappa))\), and a lower bound that holds for every predictable clipped wager. Together they say the count is set by the gap in units of the declared interval, not by the noise, and that no betting test of this form escapes it. On real data the clip binds on every one of the 52 resolved settings, and no measured count falls below the bound. A first-passage refinement is within 6 seeds on the 36 settings where the effect is at least one standard deviation (Section 7).
3. *Post-hoc tightening is invalid.* Declaring the bound the data appear to satisfy recovers the parametric cost, but the bounds that look safe from ten seeds are violated on 83–100% of paths (Section 6).
4. *A regime map.* Released and fresh RL results occupy three regions of the (\(h/\sigma\), \(\delta/\sigma\)) plane. In the first (single games, bimodal per-environment outcomes) the betting test costs what the parametric anytime test costs. In the second (many-task aggregates) it costs about 7× more. In the third (huge-effect aggregates) a t-test needs two to four seeds and the betting test 8–64. Fresh DQN runs fall in the first region (Acrobot: betting equals the e-process, 28 vs 28 and 16 vs 16) and the second (Breakout: 67–74 seeds vs 10–13) (Sections 7–8).
5. *Rules* keyed to what one is willing to assume, each with its expected cost (Section 9).

## 2 Related work

**RL evaluation.** Colas et al. (2018) gave power analyses for choosing a fixed number of seeds. Henderson et al. (2018) showed that a handful of seeds cannot separate typical effects. Agarwal et al. (2021) introduced stratified-bootstrap intervals for aggregate metrics (`rliable`); their optimality-gap transform defines our aggregate seed. Jordan et al. (2020) and Patterson et al. (2023) treat the design of RL experiments more broadly. All of these size or summarize a fixed-\(n\) experiment. We treat the stopping rule as part of the design and price it in seeds.

**Anytime-valid inference.** Howard et al. (2021) built time-uniform nonparametric confidence sequences and showed that uniformity over time can be had at an iterated-logarithm rate, so the width price of anytime validity is small. Waudby-Smith and Ramdas (2023) gave betting confidence sequences for bounded means, including the predictable plug-in wager and the empirical-Bernstein (EB) sequence we use, and showed they are tighter than earlier nonparametric sequences; their comparisons stay within the distribution-free family. Pérez-Ortiz et al. (2024) derived an anytime t-test as an e-process from group invariance, which fills the parametric anytime cell with no maximum sample size. Johari et al. (2022) brought always-valid p-values to A/B testing with a mixture sequential probability ratio test under a Gaussian model and documented the peeking inflation we measure. Group-sequential designs (Pocock, 1977; O'Brien and Fleming, 1979; Lan and DeMets, 1983) are the clinical answer when a maximum can be planned. Ramdas et al. (2023) and Grünwald et al. (2024) review the e-value framework.

**What is new.** None of the tests is ours. What is new is (i) putting a parametric and a distribution-free anytime test side by side, each also read at a fixed \(n\), so that the seed cost splits into an anytime factor and a distribution-free factor; (ii) a formal account of the second factor in terms of the declared bound, with a lower bound that covers every clipped wager rather than one tuning of it; (iii) evidence that the natural workaround, tightening the bound after looking, voids the guarantee on most paths; and (iv) a regime map, measured on released RL results and fresh runs, that turns these into a choice of test. Howard et al. (2021) bound the width price of uniformity over time. Proposition 1 is the test-level counterpart: within one test martingale, the anytime reading is never more expensive than the fixed-\(n\) reading.

## 3 Setup and tests

We observe paired differences \(x_1, x_2, \ldots\) on the raw score scale and test \(H_0: \mathbb E[x] = 0\) two-sided at \(\alpha = 0.05\). Tests that need \([0,1]\) rescale from a declared interval \([L, H]\), \(u_i = (x_i - L)/(H - L)\), null at \(m_0 = -L/(H - L)\); an observation outside the interval is clipped and the violation recorded, since the guarantee is void on that path. A test is *anytime-valid* if \(\mathbb P_{H_0}(\exists n: R_n = 1) \le \alpha\); *distribution-free on \([L,H]\)* if the guarantee holds for every mean-zero distribution supported there. For each setting and test we report \(n_{80}\), the smallest \(n\) at which the probability of having rejected by \(n\) is 0.8 (400 paths, cap 200; standard error 1–2 seeds), and the mean stopping time \(\mathbb E[n]\) with non-rejecting paths counted at the cap; nulls use 1,000 paths (standard error 0.007 near 0.05).

| | Parametric | Distribution-free on \([L,H]\) |
|---|---|---|
| Fixed \(n\) | one-look t-test | betting martingale, one look (Markov) |
| Anytime | t-test e-process; group-sequential to \(n_{\max}\) | betting martingale, first crossing (Ville); EB confidence sequence |

*One-look t-test*: reject at the committed \(n\) if \(p < \alpha\); under normality \(n_{80} \approx 7.85\,\sigma^2/\delta^2\). *Peeking t-test* (invalid baseline): look after every seed from \(n = 2\), stop at first \(p < \alpha\). *Group-sequential*: five looks at \(k n_{\max}/5\), Pocock (constant boundary) and O'Brien–Fleming (\(c\sqrt{5/k}\)), constants calibrated by 20,000 Gaussian null paths (2.42 and 2.05), \(n_{\max} = \max(10, 2 n_{80}(\text{t}))\), cannot reject after \(n_{\max}\). *Anytime t e-process*: \(E_n = \int f_{n-1,\delta\sqrt n}(T_n)\,\mathrm d\Pi(\delta)/f_{n-1}(T_n)\) with \(\delta \sim \mathcal N(0, g^2)\), \(g = 1\) (0.3 as a check), a nonnegative martingale under \(H_0\) for every \(\sigma\) (Pérez-Ortiz et al., 2024); reject at first \(E_n \ge 1/\alpha\). *Betting test*: predictable plug-in wealth \(M_t = \prod_{i \le t}(1 + \lambda_i(u_i - m_0))\), \(\lambda_i = \mathrm{clip}((\hat\mu_{i-1} - m_0)/\hat v_{i-1}, \pm c)\), \(c = 0.99/\max(m_0, 1 - m_0) = 1.98\) at \(m_0 = 1/2\), with \(\hat v\) the running second moment about \(m_0\) and \(\lambda_1 = 0\); the anytime version rejects at first \(M_t \ge 1/\alpha\) (Ville), the one-look version at the committed \(n\) (Markov). *EB-CS*: the predictable plug-in empirical-Bernstein confidence sequence of Waudby-Smith and Ramdas (2023, Thm. 2); reject when it excludes \(m_0\).

**Proposition 1.** For a nonnegative test martingale \((M_n)\), \(M_0 = 1\), the fixed-\(n\) test \(M_n \ge 1/\alpha\) is valid by Markov and the anytime test (first \(t\) with \(M_t \ge 1/\alpha\)) by Ville, with the same threshold; the anytime test rejects by \(n\) whenever the fixed-\(n\) test does, so \(n_{80}(\text{anytime}) \le n_{80}(\text{fixed-}n)\). *Proof.* \(\mathbb E_{H_0} M_n = 1\) gives both inequalities at \(1/\alpha\); \(M_n \ge 1/\alpha \Rightarrow \sup_{t \le n} M_t \ge 1/\alpha\). \(\square\)

**Proposition 2 (seed count of a clipped bet).** Let the paired differences be i.i.d. with mean \(\delta \ne 0\) and standard deviation \(\sigma\), inside \([-h, h]\). Put \(y = x/(2h)\), \(\delta_u = \delta/(2h)\), \(\sigma_u = \sigma/(2h)\), \(m_2 = \sigma_u^2 + \delta_u^2\), \(a = \log(1/\alpha)\), \(\kappa = (\sigma^2 + \delta^2)/(2h|\delta|)\), \(n_0 = a/(c|\delta_u|) = 2h\log(1/\alpha)/(c|\delta|)\), and let \(\tau\) be the first \(n\) with \(M_n \ge 1/\alpha\).
1. *Clip binding.* The plug-in wager converges a.s. to \(\lambda_\pi = \mathrm{sign}(\delta)\min(|\delta_u|/m_2, c)\). The clip binds in the limit iff \(h|\delta| > \tfrac{c}{2}(\sigma^2 + \delta^2)\) (equivalently \(\kappa < 1/c\)), and then \(\lambda_i = \pm c\) for all but finitely many \(i\).
2. *Rate.* With \(g = \mathbb E\log(1 + \lambda_\pi y) > 0\), \(\tau/\log(1/\alpha) \to 1/g\) a.s. as \(\alpha \to 0\). When the clip binds, \(g = c|\delta_u|\,(1 - \theta c\kappa/2)\) with \(\theta \in [(1+\beta)^{-2}, (1-\beta)^{-2}]\) and \(\beta = c \sup|y|\). The count is therefore \(n_0(1 + O(\kappa))\): linear in \(h\), and independent of \(\sigma\) to first order.
3. *Lower bound for every clipped bet.* For every predictable wager with \(|\lambda_i| \le c\) and every \(n < n_0\), \(\mathbb P(\tau \le n) \le n c^2\sigma_u^2/(a - c|\delta_u| n)^2\). So 80% power needs \(n \ge n_0 - (\sigma/|\delta|)\sqrt{1.25\, n_0}\). Nonnegativity for every distribution on the interval forces \(c \le 2\), so no betting test of this form beats \(h\log(1/\alpha)/|\delta|\) by more than the \(\sqrt{n_0}\,\sigma/\delta\) term.
4. *Finite-\(\alpha\) approximation (informal).* Treating \(\log M_n\) as Brownian motion with drift \(g\) and variance \(\mathrm{Var}\log(1 + \lambda_\pi y)\), \(n_{80} \approx 1 + {}\)the 0.8-quantile of its first passage to \(a\). This ignores the plug-in's warm-up, which matters when \(|\delta|/\sigma < 1\).

*Proof sketch* (full proofs in `paper.md`, Appendix D). (1) The running mean and second moment converge by the strong law, and the clip is continuous. (2) \(\log(1 + \lambda y)\) is 50-Lipschitz in \(\lambda\) on the admissible range, so \(\tfrac1n\log M_n \to g\); bracket the first and last crossing; a second-order Taylor bound with Lagrange remainder gives \(g\). (3) \(\log(1+z) \le z\) gives \(\log M_t \le c|\delta_u|\,t + Z_t\) with \(Z_t = \sum\lambda_i(y_i - \delta_u)\) a martingale, \(\mathbb E Z_n^2 \le n c^2 \sigma_u^2\); then apply Doob's maximal inequality. \(\square\)

Where the clip binds and the t-test is off its small-sample floor, parts 2 and 3 give the betting multiplier over the t-test as \(\approx 0.39\,(h/\sigma)(|\delta|/\sigma)\). It is the product of the bound-to-noise ratio and the standardized effect, not \(h/\sigma\) alone.

## 4 Data

**Synthetic.** \(x = \mathrm{Beta}(a,b) - \mathrm{Beta}(b,a)\), concentration \(a + b \in \{8, 24, 80\}\), gap 0.14, sd 0.234 / 0.141 / 0.077, bound \([-1,1]\); nulls with \(a = b\), plus Gaussian, \(t_3\), and skewed-exponential nulls at sd 0.1.

**BBF on Atari-100k** (Schwarzer et al., 2023): per-run human-normalized scores for BBF and five ablations, 55 games, 12–60 runs per game, clipped to \([0,1]\) (the optimality-gap transform), so a paired difference is in \([-1,1]\) by construction. An *aggregate seed* draws one run per game per algorithm and averages over 55 games (sd 0.028–0.030, \(h/\mathrm{sd} \approx 34\)); a *single-game seed* is one paired difference on one game (sd 0.03–0.44, heavy-tailed, bimodal); eight games were fixed by a pre-stated rule. Nulls: BBF against itself.

**TD-MPC2** (Hansen et al., 2024): per-seed results for TD-MPC2, DreamerV3, SAC, TD-MPC on 39 DMControl tasks (reward/1000) and 50 Meta-World tasks (success), three seeds per task. Aggregate seeds over all tasks (sd 0.009–0.041, gaps 0.05–0.55) and *five-task slices* (a random five tasks per path; sd 0.09–0.17).

**Fresh runs.** We trained DQN (Adam \(10^{-3}\), Polyak target), Double DQN, and DQN at \(3 \times 10^{-4}\) on CartPole, Acrobot, MinAtar Breakout and Space Invaders. Score = mean of 10 evaluation returns, mapped to \([0,1]\) by a rule fixed in advance (CartPole \(R/500\), Acrobot \((R+500)/500\), MinAtar \(\min(R/100,1)\)). The first batch had 60/40/40 seeds per agent on classic control and 40/30/30 on MinAtar (480 runs). The first batch's Breakout pools gave genuine streams of only 30 pairs, below the betting test's lower bound, so we retrained Breakout from seed 0 on one machine with 100 seeds per agent (300 runs, four at a time on a 4-vCPU machine, 135–142 s each). DQN is not bit-reproducible across machines: on seeds 0–29 the retrained scores differ from the first batch's by 0.006–0.035 on average, though the score distributions agree (two-sample KS \(p\) = 0.11–0.99). We therefore use the retrained pool in place of the first batch's Breakout runs, not appended to them, and keep the first batch's rows as a replicate. CartPole and Acrobot scores are bimodal (sd 0.18–0.33), Breakout tight, Space Invaders between. A *genuine paired stream* is a random disjoint pairing of A's seeds with B's (no run reused; 400 pairings per setting; cap = pool size); a *genuine null* pairs an agent's seeds with themselves disjointly (1,000 permutations). The same pools are also run as bootstrap streams to 200.

## 5 Validity

| Null | sd | peek t | Pocock | OBF | anytime t | betting | EB-CS | one-look t (\(n{=}10\)) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| beta, conc. 8 / 24 / 80 | 0.24 / 0.14 / 0.08 | 0.43 / 0.45 / 0.41 | 0.051 / 0.055 / 0.052 | 0.049 / 0.061 / 0.034 | 0.034 / 0.036 / 0.031 | 0.030 / 0.014 / 0.001 | 0.000 | 0.046 / 0.039 / 0.049 |
| Gaussian / \(t_3\) | 0.10 / 0.09 | 0.42 / 0.42 | 0.051 / 0.050 | 0.047 / 0.055 | 0.030 / 0.028 | 0.003 / 0.006 | 0.000 | 0.046 / 0.048 |
| skewed exponential | 0.10 | 0.54 | 0.055 | 0.058 | **0.109** | 0.003 | 0.000 | **0.111** (0.12 at \(n{=}5\)) |
| BBF vs BBF, aggregate | 0.029 | 0.43 | 0.057 | 0.046 | 0.040 | 0.000 | 0.000 | 0.052 |
| BBF vs BBF, Pong / Kangaroo / Frostbite | 0.19 / 0.36 / 0.31 | 0.39 / 0.36 / 0.41 | 0.036 / 0.047 / 0.049 | 0.044 / 0.054 / 0.043 | 0.017 / 0.014 / 0.028 | 0.022 / 0.023 / 0.024 | 0.000 | 0.034 / 0.035 / 0.050 |
| TD-MPC2 nulls (6: two suites × TD-MPC2 aggregate, SAC aggregate, 5-task slice) | 0.007–0.068 | 0.38–0.45 | 0.040–0.055 | 0.034–0.051 | 0.021–0.039 | 0.000–0.003 | 0.000 | 0.036–0.058 |
| Fresh DQN, 8 genuine nulls (15–50 disjoint pairs) | 0.040–0.419 | 0.18–0.32 | 0.014–0.059 | 0.046–0.054 | 0.000–0.023 | 0.000–0.022 | 0.000 | 0.026–0.058 |

Peeking is the failure: 36–54% within 200 looks, 18–32% within 15–50 looks on exact nulls built from independent runs. The group-sequential designs sit at \(\alpha\) within Monte Carlo error everywhere (at most 0.061), including the skewed null, because their first look is late. The anytime t e-process and the one-look t-test fail in the same place and by the same amount (10.9% and 12% on the skewed null at small \(n\)); the e-process is the t-test's small-\(n\) non-normality made visible at every \(n\), and \(g = 0.3\) halves it. The betting test never exceeds 3% and is very conservative when the noise is far inside the bound, the same mechanism that costs it power. EB never rejected a true null.

## 6 Cost, decomposed

| Setting | gap | sd | \(h/\mathrm{sd}\) | one-look t | Pocock | OBF | anytime t | betting, one look | betting, anytime | EB-CS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| beta, conc. 8 | 0.140 | 0.234 | 4.3 | 23 | 35 | 35 | 43 | 44 | 42 | 131 |
| beta, conc. 24 | 0.142 | 0.141 | 7.1 | 11 | 16 | 16 | 18 | 32 | 32 | 118 |
| beta, conc. 80 | 0.139 | 0.077 | 13 | 5 | 8 | 8 | 9 | 27 | 27 | 112 |
| beta, conc. 80, bound \(\pm 0.5\) | 0.141 | 0.078 | 6.4 | 5 | 8 | 8 | 9 | 16 | 16 | 57 |
| BBF vs −SPR / −Resets / −WD / +sticky / RR8, aggregate | +0.031 / +0.102 / +0.009 / +0.027 / −0.030 | 0.029 | 34 | 9 / 3 / 83 / 11 / 10 | 12 / 4 / 133 / 18 / 12 | 16 / 6 / 133 / 18 / 16 | 16 / 6 / 138 / 19 / 17 | 111 / 34 / >200 / 126 / 114 | 111 / 34 / >200 / 126 / 114 | >200 / 149 / >200 / >200 / >200 |

**Anytime is free inside the betting family.** One-look and first-crossing betting have the same \(n_{80}\) on every row (44/42, 32/32, 27/27, 16/16, 111/111, 34/34, 126/126, 114/114). Proposition 1 says the anytime version cannot be worse; on the alternative the wealth is nearly monotone, so it is not measurably better either.

**Anytime costs 1.6–2.0× inside the parametric family, with no maximum.** The e-process needs 43/23, 18/11, 9/5 and 16/9, 6/3, 138/83, 19/11, 17/10; expected stopping times are 1.1–1.7× the t-test's committed \(n\). Five-look group-sequential designs are slightly cheaper at \(n_{80}\) because they are handed \(n_{\max}\), and equivalent in \(\mathbb E[n]\).

**The bound is the cost.** The betting multiplier over the t-test is 1.8× at \(h/\mathrm{sd} = 4.3\), 2.9× at 7.1, 5.4× at 13, 11–12× at 34. Halving the bound on conc. 80 (legitimate: no draw of 160,000 exceeded 0.45) cuts the betting cost from 27 to 16 and moves nothing else. The betting counts (42, 32, 27) barely move while the noise falls threefold and the t-test's fall from 23 to 5: the count is governed by the unit-scale gap, as Proposition 2 says. EB (112–131, mostly >200) shows that variance adaptivity does not escape the bound. Proposition 2.3 says why: the lower bound covers every predictable wager, and the binding constraint is capital reserved for an observation at the edge of the interval.

**Tightening after looking is not free** (BBF vs −SPR aggregate, sd 0.029). Half-width 1 / 0.5 / 0.25 / 0.1 / 0.05 costs 111 / 60 / 34 / 19 / 16 betting seeds against 16–17 for the e-process. Proposition 2 predicts 110 / 59 / 33 / 17 / 13 with lower bounds 90 / 44 / 21 / 9 / 5. But at 0.1 the bound was violated on 83% of 200-seed paths, and at 0.05 on 100%. A bound of 0.1 is 3.4 standard deviations and looks safe from ten seeds. Only bounds at 8.6 standard deviations or more held on every path, and they cost 3.8× and 6.7× the t-test.

## 7 Proposition 2 on the data

![Proposition 2 check](figures/fig6_prop2_check.png)

*Figure 1. Every power setting in the paper. Left: measured betting \(n_{80}\) against Proposition 2's first-passage prediction (filled) and its lower bound (open); the dotted line is equality. Right: measured \(n_{80}\) over the leading term \(n_0 = 2h\log(1/\alpha)/(c\delta)\), against \(\kappa\).*

`code/s4_prop2.py` rebuilds each setting's paired-difference distribution with the draw functions the tests ran on, computes every quantity in Proposition 2, and compares it with the measured count.

| Data | settings | resolved | clip binds (resolved) | measured \(\ge\) lower bound | first-passage within 10% | median under-prediction | lower bound > cap (unresolved) |
|---|---:|---:|---:|---:|---:|---:|---:|
| synthetic beta | 4 | 4 | 4 | 4 | 4 | 3% | 0 of 0 |
| BBF aggregate (incl. bound sweep) | 9 | 8 | 8 | 8 | 6 | 2% | 1 of 1 |
| BBF single game | 16 | 11 | 11 | 11 | 3 | 12% | 1 of 5 |
| TD-MPC2 aggregate (incl. bound sweep) | 16 | 16 | 16 | 16 | 16 | 0% | 0 of 0 |
| TD-MPC2 five-task slices | 6 | 5 | 5 | 5 | 3 | 3% | 0 of 1 |
| fresh DQN (genuine and bootstrap) | 24 | 8 | 8 | 8 | 6 | 4% | 6 of 16 |

Four things follow. (a) The clip binds on all 52 settings the betting test resolves within its cap (\(\lambda^\ast\) 2.0–35.0 against \(c = 1.98\)); every setting where it does not bind is unresolved. (b) No measured \(n_{80}\) is below the lower bound of part 3, and no unresolved setting rejects more often at its cap than the bound allows. On 8 unresolved settings the bound alone proves that 80% power within the cap is impossible. (c) The leading term \(n_0\) is within 25% of the measured count where \(\kappa < 0.1\), and the measured count is up to 3.6 times \(n_0\) where \(\kappa\) approaches \(1/c\). (d) The first-passage refinement is within 6 seeds (median error 0 seeds) on the 36 settings with \(|\delta|/\sigma \ge 1\), and 12% low in the median on the 16 with \(|\delta|/\sigma < 1\), where the plug-in's warm-up is long. On the TD-MPC2 aggregates, where a t-test needs 2–4 seeds, the betting test's 8–64 sit 1–8 seeds above the lower bound. On the 4 settings with \(\kappa < 0.1\) where the t-test is off its floor (\(n_{80} \ge 8\)), the measured multiplier is 0.80–1.12 times the formula \(0.39\,(h/\sigma)(|\delta|/\sigma)\). On the other 17 off-floor settings it is up to 3.3 times the formula, as part 2's \(1 + O(\kappa)\) factor says it should be.

## 8 Three real-data regimes

![Regime map](figures/fig7_regime_map.png)

*Figure 2. Every real-data power setting, at its bound-to-noise ratio and standardized effect, coloured by the betting test's \(n_{80}\) over the anytime t e-process's. Black: Proposition 2's clip-binding boundary (the clip binds to its right). Dotted: the predicted betting multiplier over the one-look t-test. Triangles: the betting test did not reach 80% power within the cap; the colour is a lower bound.*

**Noise fills the bound: single Atari games.** On eight games against two ablations (gaps −0.36 to +0.23, sd 0.03–0.44), where \(h/\mathrm{sd} < 6\) the betting test needs about the same as the e-process and is ahead on six of eight rows (ChopperCommand RR8 26 vs 26; −SPR 30 vs 36; Frostbite 72 vs 77; Kangaroo 64 vs 85; Zaxxon −SPR 71 vs 79; Asterix RR8 52 vs 55; Qbert 77 vs 83). Where \(h/\mathrm{sd} > 10\), the e-process is 2× cheaper (Hero RR8 25 vs 56) or the betting test does not finish (Alien). The distributional guarantee comes for roughly nothing exactly when the data are bimodal enough to want it.

**Enormous effects, loose bound: TD-MPC2.** Aggregate gaps are 0.05–0.55 at sd 0.009–0.041 (\(\delta/\sigma\) 2–24). The t-test needs 2–4 seeds and the betting test 8–64, ordered by the gap (8 at 0.55, 12–13 at 0.30–0.35, 18 at 0.20, 23–26 at 0.14–0.16, 38 at 0.09, 64 at 0.05), within 1–8 seeds of Proposition 2's lower bound and 0–1 of its first-passage prediction. The multiplier is 4–16×, the largest in the paper, because the t-test is so cheap. The e-process has a floor of five observations regardless of effect (with one to three degrees of freedom its likelihood ratio cannot reach 20 under the \(g = 1\) prior), so its multiplier is 1.7–2.5× here. The bound sweep repeats (DMC TD-MPC2 vs TD-MPC: 23 → 13 → 8 at \(h = 1, 0.5, 0.25\), no violations; 6 at 0.1 with 100% violated). Five-task slices (\(h/\mathrm{sd} = 6\)–\(11\)) land between: t 3–28, e-process 5–69, betting 10 to >200; multipliers 3–11× over the t-test and 2–6× over the e-process.

| Suite, comparison | gap | sd | \(h/\mathrm{sd}\) | one-look t | Pocock | OBF | anytime t | betting | EB-CS | Prop. 2 lower bound / first-passage | \(\mathbb E[n]\): anytime t / betting |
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

**Fresh seeds, no resampling.** Every stream above is a resample from a released pool. The table below uses only disjoint pairings of independent runs we trained (genuine, cap = pool size), next to bootstrap streams from the same pools (cap 200). It lists every fresh comparison where some test reaches 80% power. CartPole, Space Invaders and Breakout DQN vs Double DQN (gap +0.004) have no detectable gap; their rows are in `results/paper_tables.md`. The last four rows are the first batch's 30-pair Breakout pools.

| Comparison | gap | sd | \(h/\mathrm{sd}\) | stream (cap) | one-look t | Pocock | OBF | anytime t | betting | EB-CS | \(\mathbb E[n]\): anytime t / betting |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| Acrobot, DQN vs Double DQN | -0.077 | 0.345 | 2.9 | genuine (40) | >40 (7%) | >40 (4%) | >40 (8%) | >40 (1%) | **>40 (2%)** | >40 (0%) | 40 / 40 |
|  | -0.066 | 0.337 | 3.0 | bootstrap (200) | 176 | >200 (76%) | 200 | >200 (54%) | **>200 (56%)** | >200 (20%) | 158 / 146 |
| Acrobot, DQN vs lr \(3{\times}10^{-4}\) | +0.321 | 0.430 | 2.3 | genuine (40) | 18 | 27 | 27 | 28 | **28** | >40 (0%) | 19 / 20 |
|  | +0.320 | 0.436 | 2.3 | bootstrap (200) | 17 | 23 | 30 | 31 | **29** | 63 | 21 / 21 |
| Acrobot, Double DQN vs lr \(3{\times}10^{-4}\) | +0.391 | 0.368 | 2.7 | genuine (40) | 9 | 12 | 16 | 16 | **16** | >40 (12%) | 12 / 13 |
|  | +0.390 | 0.368 | 2.7 | bootstrap (200) | 10 | 14 | 14 | 17 | **16** | 46 | 12 / 13 |
| Breakout, DQN vs lr \(3{\times}10^{-4}\) | +0.049 | 0.031 | 33 | genuine (100) | 6 | 10 | 10 | 10 | **67** | >100 (0%) | 8 / 65 |
|  | +0.049 | 0.031 | 33 | bootstrap (200) | 6 | 10 | 10 | 10 | **70** | >200 (0%) | 8 / 66 |
| Breakout, Double DQN vs lr \(3{\times}10^{-4}\) | +0.045 | 0.039 | 25 | genuine (100) | 7 | 13 | 13 | 13 | **74** | >100 (0%) | 11 / 71 |
|  | +0.046 | 0.039 | 26 | bootstrap (200) | 7 | 11 | 11 | 13 | **77** | >200 (0%) | 11 / 71 |
| Breakout, DQN vs lr \(3{\times}10^{-4}\) (original pool) | +0.041 | 0.036 | 27 | genuine (30) | 8 | 13 | 13 | 14 | **>30 (0%)** | >30 (0%) | 11 / 30 |
|  | +0.041 | 0.036 | 28 | bootstrap (200) | 8 | 11 | 11 | 14 | **85** | >200 (0%) | 11 / 79 |
| Breakout, Double DQN vs lr \(3{\times}10^{-4}\) (original pool) | +0.046 | 0.035 | 29 | genuine (30) | 7 | 11 | 11 | 11 | **>30 (0%)** | >30 (0%) | 9 / 30 |
|  | +0.047 | 0.035 | 29 | bootstrap (200) | 7 | 11 | 11 | 11 | **75** | >200 (0%) | 9 / 70 |

Three things hold without resampling. First, genuine and bootstrap counts agree: over the 20 (comparison, test) cells where both resolve, they differ by at most 4 seeds, so resampling is not what drives the counts on released data. Second, the regimes recur. On bimodal Acrobot differences (\(h/\mathrm{sd}\) 2.3–2.7) the betting test costs what the e-process costs (28 vs 28, 16 vs 16). On tight Breakout differences (\(h/\mathrm{sd}\) 25–33, \(\delta/\sigma\) 1.2–1.6) it needs 67–74 genuine pairs against 10–13 for the e-process and 6–7 for the t-test, 11× the t-test. Third, Proposition 2 accounts for both Breakout pools. On the first batch's 30-pair streams its lower bound (61–68) was above the cap, so no clipped betting test could have reached 80% power there, and the plug-in did not (0%). On the 100-pair streams the betting test finishes above the lower bound (58–61) and within 2 seeds of the first-passage prediction (69–76).

## 9 Recommendations

1. **Never stop at the first \(p < 0.05\) after looking at every seed.** It rejected true nulls 36–54% of the time within 200 seeds and 18–32% within 15–50 fresh pairs.
2. **Committing to \(n\) and looking once: use a t-test** sized by a power analysis, and do not add seeds afterwards. It is the cheapest valid option. It inflates on skewed differences at small \(n\) (12% at \(n = 5\)).
3. **Stopping whenever you like and willing to assume near-normality: use the anytime t e-process.** It costs 1.6–2.0× the t-test at 80% power and 1.1–1.7× in expected seeds, with no planned maximum and a floor of five observations. If you can commit to a maximum, a five-look group-sequential design costs about the same and is robust to skew.
4. **Not willing to assume normality: use the betting test, with the tightest interval you can defend *before* looking.** Budget \(\approx h\log(1/\alpha)/|\delta|\) seeds (about \(3h/|\delta|\) at \(\alpha = 0.05\)): about 60 at a gap of 0.05 on the unit interval, however small the noise. Check the clip condition \(h|\delta| > \sigma^2 + \delta^2\) with a pilot guess. When it fails, or \(h/\sigma \lesssim 6\), expect parity with the e-process.
5. **Match the test to the regime.** Many-task aggregates (\(h/\sigma\) 25–110) call for the parametric anytime test (16 seeds vs 111 on BBF). Single games and bimodal per-environment outcomes (\(h/\sigma\) 2–6) call for the betting test, at no extra cost. In the tight regime, budget for the bound, not the noise: on Breakout 30 pairs could not resolve a gap that 100 resolved, as the lower bound computed from the 30-pair pools says.

## 10 Discussion and limitations

The seeds a betting test spends buy insurance against distributions one has not seen, in an amount Proposition 2 ties to the declared interval: the count is the gap in units of the interval times \(\log(1/\alpha)\), and the lower bound shows no clipped wager avoids it. That turns "can we afford anytime validity" into "how tight an interval can we honestly declare," which is a question about the metric. A 55-task aggregate keeps the interval at \([-1,1]\) while averaging shrinks the noise. That is why a distribution-free test pays most there, and why a huge effect in standard-deviation units can still be a small one in interval units. Where the edge of the interval is reachable (a seed that solves a level against one that does not), both families make the same reservation, and the betting test is as cheap as the parametric one while being correct on the bimodal distributions the latter only models.

**Limitations.** (i) Released-data streams are resamples from 12–60 runs per game or three per task. Fresh genuine streams validate the bootstrap only up to the pool size (30–100 pairs). Counts above 100 (the betting test at 111–126 on BBF aggregates and 184 on Hero against BBF−SPR) rest on the bootstrap alone. The TD-MPC2 per-task pools of three are too thin for per-task comparisons, and we report none. (ii) The fresh runs are three variants of one algorithm family on four small environments, untuned, at 30,000–100,000 steps. Retraining is not bit-reproducible across machines (the same Breakout seeds moved by 0.006–0.035 on average), so a pool should be trained in one place, as each of ours was. (iii) Seeds within a configuration share code and hyperparameters, which induces dependence no test here models. Propositions 1–2 assume i.i.d. differences, and a five-task slice is i.i.d. only given the slice. (iv) Proposition 2's parts 1–3 are theorems for the plug-in test we run. Part 3 is loose by a factor of up to 5.5 where \(\kappa\) is not small. Part 4 is a heuristic, 12% low in the median when \(|\delta|/\sigma < 1\). Part 2's \(\alpha \to 0\) rate says nothing about the finite-\(\alpha\) constant beyond the bracket. Other wagers (hedged, mixture, or ONS-style) are covered by part 3 but not by parts 1–2. (v) Group-sequential designs were given \(n_{\max} = 2 n_{80}(\text{t})\), knowledge a practitioner would need from a power analysis. The e-process's prior scale moves \(n_{80}\) by −2 to +6 seeds. (vi) We did not try bounds that adapt validly over time.

## 11 Conclusion

A valid sequential comparison costs more seeds than an invalid one, and that cost is two multipliers, not one. Stopping whenever you like costs 1.6–2.0× under a Gaussian model and 1× within the betting family. Being right about every distribution on a declared interval costs about \(h\log(1/\alpha)/|\delta|\) seeds once the noise is well inside the interval. That is a provable floor for every clipped betting test, and it cannot be lowered by tightening the interval after looking. Parametric anytime tests suit aggregates and anyone willing to assume normality. Distribution-free betting suits single games, bimodal outcomes, skewed differences, and anyone who is not. On 100 fresh Breakout pairs the betting test needed 67–74 seeds where a t-test needed 6–7, inside the interval Proposition 2 sets for it.

## References

Agarwal et al. (2021). Deep RL at the edge of the statistical precipice. NeurIPS. · Colas, Sigaud, Oudeyer (2018). How many random seeds? arXiv:1806.08295. · Darling, Robbins (1967). Confidence sequences for mean, variance, and median. PNAS. · Grünwald, de Heide, Koolen (2024). Safe testing. JRSS-B. · Hansen, Su, Wang (2024). TD-MPC2. ICLR. · Henderson et al. (2018). Deep RL that matters. AAAI. · Howard, Ramdas, McAuliffe, Sekhon (2021). Time-uniform, nonparametric, nonasymptotic confidence sequences. Ann. Stat. · Johari, Koomen, Pekelis, Walsh (2022). Always valid inference. Oper. Res. · Jordan et al. (2020). Evaluating the performance of RL algorithms. ICML. · Lan, DeMets (1983). Discrete sequential boundaries for clinical trials. Biometrika. · O'Brien, Fleming (1979). A multiple testing procedure for clinical trials. Biometrics. · Patterson, Neumann, White, White (2023). Empirical design in RL. arXiv:2304.01315. · Pérez-Ortiz, Lardy, de Heide, Grünwald (2024). E-statistics, group invariance and anytime-valid testing. Ann. Stat. · Pocock (1977). Group sequential methods. Biometrika. · Ramdas, Grünwald, Vovk, Shafer (2023). Game-theoretic statistics and safe anytime-valid inference. Stat. Sci. · Robbins (1970). Statistical methods related to the law of the iterated logarithm. Ann. Math. Stat. · Schwarzer et al. (2023). Bigger, better, faster. ICML. · Ville (1939). Étude critique de la notion de collectif. · Waudby-Smith, Ramdas (2023). Estimating means of bounded random variables by betting. JRSS-B. · Young, Tian (2019). MinAtar. arXiv:1903.03176.

*Appendices (full test definitions, data construction, complete result tables, proofs of Proposition 2 and its check against every setting, prior sensitivity, the earlier draft's kill test) are in `paper.md`.*
