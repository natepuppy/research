# The Difficulty Clock of Group-Normalised Policy Gradient

*RLC-length draft; every number is from this folder's results.*

## Abstract

How many updates does a prompt need before reinforcement learning with verifiable rewards solves it? The answer depends on its initial pass rate \(p_0\), on the group size \(G\), and on whether advantages are divided by the group's standard deviation. We integrate the exact finite-\(G\) expected update of a Bernoulli-logit prompt and obtain a closed-form clock \(T(p_0, G)\) with no fitted constant.

Without the division (Dr. GRPO), \(T \approx 1/(\eta p_0)\), whatever \(G\) is. With it (GRPO), the clock has two regimes. Above \(p_0 \approx 1/(4G)\) it tends to \(2/(\eta\sqrt{p_0})\). Below, almost every informative group contains a single success with advantage \(\sqrt{G-1}\), and \(T \approx 1/(\eta\sqrt{G}\,p_0)\). There the exponent returns to \(-1\), and the whole benefit of normalisation is a factor \(\sqrt{G}\).

In a pre-registered study of 28,000 simulated prompts the measured median solve time matches the clock to within 2.3% in all 70 main cells (median ratio 1.004). It matches 60 of 60 local exponents to within 0.02 except one, and the dependence on \(G\) on hard prompts to within 0.005 (−0.538 measured, −0.533 predicted). It still holds within 14% at a step size ten times larger, and in an 8-answer softmax. On hard prompts the measured GRPO/Dr. GRPO speed-up is 2.32, 2.99, 4.06, 5.66 and 7.77 for \(G = 4 \ldots 64\), against \(\sqrt{G}\) = 2.00 … 8.00. The pilot verdict is **supported**. A pre-registered follow-up bounds the scope. The clock degrades monotonically with parameter sharing and already fails when 10% of each prompt's drift is shared. Adam on private parameters removes the √G ratio entirely (measured 0.90–1.00), and at this step size the PPO clip changes nothing. The follow-up verdict is **inconclusive**. A second follow-up derives the Adam clock by iterating Adam's recursion on the expected binomial moments, which needs no fitted constant. It predicts solve times within [0.8, 1.25] in 96.7% of cells on fresh seeds, group sizes, step sizes and β₂. Under Adam, GRPO and Dr. GRPO solve hard prompts at the same rate (ratio 0.97–1.00), both as 1/√(G·p₀). The verdict is **supported**. A third follow-up integrates the expected dynamics of all prompts jointly. With shared parameters, under SGD or Adam, it predicts median solve times (93% of cells within band) and which prompts starve (94% per-prompt agreement).

## 1 Introduction

RLVR datasets mix prompts the model nearly always solves with prompts it almost never solves, and practice filters them by difficulty. DAPO's dynamic sampling and many curricula keep only prompts with intermediate pass rates. Whether the hard ones are worth their compute depends on how fast they are learned, and two families of advantage estimator disagree about that.

GRPO standardises each group's rewards. Liu et al. (2025) remove the division as a difficulty bias (Dr. GRPO). Ge et al. (2026) argue the division is a curvature-adaptive step that speeds convergence. Bay and Yearick (2026) write the finite-\(G\) expected gradient and note that its expansion fails near \(p \in \{0, 1\}\). An empirical study of difficulty labels (2609.40115) finds that hard prompts are starved by all-wrong groups rather than by scale. None of these states the time to solve a prompt.

We give that time in closed form and test it.

**Contributions.**
1. The exact finite-\(G\) clock and its two GRPO regimes, with crossover at \(p_0 \approx 1/(4G)\).
2. The reading that on hard prompts the std division buys exactly \(\sqrt{G}\), not a \(1/\sqrt{p_0}\) clock.
3. A pre-registered test with no fitted constant.
4. The consequence for group size: at a fixed step size, larger groups save updates but cost samples, as \(\sqrt{G}\) for GRPO and \(G\) for Dr. GRPO.

## 2 The clock

**Model.** A prompt has success probability \(p = \sigma(\theta)\). Each update samples \(G\) answers, of which \(k \sim \mathrm{Bin}(G, p)\) are correct. The score of answer \(i\) is \(r_i - p\). The advantages are \(A_i = r_i - k/G\) (Dr. GRPO) or \(A_i = (r_i - k/G)/s_k\) with \(s_k = \sqrt{k(G-k)}/G\) (GRPO; \(A = 0\) when the group is uniform). Since \(\sum_i A_i = 0\), the update \(\theta \mathrel{+}= \frac{\eta}{G} \sum_i A_i (r_i - p)\) collapses to

\(\Delta\theta = \eta\, k(G-k)/G^2\) (Dr. GRPO), \(\quad \Delta\theta = \eta\, \sqrt{k(G-k)}/G\) (GRPO).

**Proposition (clock).** In the mean-field limit, \(T(p_0) = \int_{\mathrm{logit}\, p_0}^{0} d\theta \,/\, \bigl(\eta\, \mathbb{E}_{k \sim \mathrm{Bin}(G, \sigma(\theta))}[\Delta\theta/\eta]\bigr)\) is the number of updates for \(p\) to reach ½.

- For Dr. GRPO the expectation is \(p(1-p)(1-1/G)\), so \(T \approx 1/(\eta p_0)\) for small \(p_0\), independent of \(G\) apart from the factor \(1 - 1/G\).
- For GRPO with \(Gp \gg 1\), \(\mathbb{E}\sqrt{k(G-k)}/G \to \sqrt{p(1-p)}\). Then \(dp/dt = \eta (p(1-p))^{3/2}\) and \(T \to 2/(\eta\sqrt{p_0})\).
- For GRPO with \(Gp \ll 1\), \(\Pr(k = 1) \approx Gp\) dominates and contributes \(\sqrt{G-1}/G\). So \(dp/dt \approx \eta\sqrt{G}\,p^2\) and \(T \approx 1/(\eta\sqrt{G}\,p_0)\).

The two GRPO asymptotes meet at \(p_0^\ast = 1/(4G)\).

**Softmax.** With \(M\) answers, one of them correct and the wrong logits tied, the log-odds of the correct answer against the rest moves by the same expected amount times \(M/(M-1)\). So the clock holds with \(\eta \to \eta M/(M-1)\).

## 3 Pre-registered study

**Design.** \(p_0 \in \{3\cdot10^{-4}, 10^{-3}, 3\cdot10^{-3}, 10^{-2}, 3\cdot10^{-2}, 0.1, 0.3\}\), \(G \in \{4, 8, 16, 32, 64\}\), both advantages, \(\eta \in \{0.05, 0.5\}\), 200 independent prompts per cell. \(T\) is the first update with \(p \ge ½\).

- **K1:** median \(T / T_{\text{pred}}\) in [0.8, 1.25] in ≥ 85% of the \(\eta = 0.05\) cells, and Spearman ≥ 0.95.
- **K2:** local log–log exponents between adjacent \(p_0\) within 0.15 of predicted in ≥ 80% of pairs.
- **K3:** at \(p_0 = 3\cdot10^{-4}\), the slope of \(\log T\) on \(\log G\) within 0.1 of predicted for both advantages, and ≤ −0.3 for GRPO.

The smoke run found that the prediction had wrongly applied the softmax factor to the single-logit model (ratio exactly 2.00 everywhere). That was fixed. K2 was then re-expressed as adjacent-pair slopes before the pilot, because the easy window contained at most one grid point for \(G \le 32\).

**Results.**

| | measured | criterion | pass |
|---|---|---|---|
| K1: cells with ratio in [0.8, 1.25] | 70/70 (range 0.989–1.022, median 1.004) | ≥ 85% | ✓ |
| K1: Spearman | 1.000 | ≥ 0.95 | ✓ |
| K2: exponents within 0.15 | 60/60 | ≥ 80% | ✓ |
| K3: GRPO \(G\)-slope | −0.538 (pred. −0.533) | ±0.1, ≤ −0.3 | ✓ |
| K3: Dr. GRPO \(G\)-slope | −0.098 (pred. −0.093) | ±0.1 | ✓ |
| \(\eta = 0.5\) (reported) | ratio 0.98–1.14, median 1.028 | — | |
| Softmax, \(M = 8\) (reported) | ratio 0.987–1.012 over 18 cells | — | |

**What the std buys.** Speed-up \(T_{\text{Dr}}/T_{\text{GRPO}}\):

| \(G\) | \(\sqrt{G}\) | \(p_0 = 3\cdot10^{-4}\) | \(10^{-2}\) | 0.3 |
|---|---|---|---|---|
| 4 | 2.00 | 2.32 | 2.27 | 2.16 |
| 8 | 2.83 | 2.99 | 2.87 | 2.18 |
| 16 | 4.00 | 4.06 | 3.51 | 2.08 |
| 32 | 5.66 | 5.66 | 4.24 | 2.08 |
| 64 | 8.00 | 7.77 | 4.86 | 2.06 |

The hardest-pair exponent for GRPO is −0.98 to −0.94 across \(G\); for Dr. GRPO it is −1.00. The −½ regime appears only where it has room: GRPO at \(G = 64\) reaches a local exponent of −0.62 over \(p_0 \in [0.01, 0.1]\), against −0.91 for Dr. GRPO. At small \(G\) the window between \(1/(4G)\) and the stopping point is empty.

**Group size.** At a fixed step size the number of samples needed to solve a prompt, \(G \cdot T\), rises with \(G\). At \(p_0 = 3\cdot10^{-4}\) it goes from \(1.6\cdot10^5\) to \(5.6\cdot10^5\) for GRPO and from \(3.6\cdot10^5\) to \(4.3\cdot10^6\) for Dr. GRPO, over \(G = 4 \ldots 64\).

### 3.4 Shared parameters, Adam and the clip (pre-registered follow-up)

Each prompt's logit is c_x + θ_x + θ_s·f(x), with 512 prompts and 64 shared random features. A share λ of each prompt's own expected drift is routed through θ_s, with the step chosen so that the clock's prediction is unchanged.

| λ | 0 | 0.1 | 0.3 | 1 |
|---|---|---|---|---|
| cells with median T/T_pred in [0.8, 1.25] (SGD, mean over G) | 0.92 | 0.61 | 0.33 | 0.08 |
| prompts solved | 1.00 | 0.91–0.94 | 0.78–0.82 | 0.67–0.69 |
| hardest-bin speed-up at G = 64 (√G = 8) | 7.62 | 4.10 | 3.74 | 2.46 |

K12 (monotone degradation) passed. K11 (the clock holds at λ = 0.1) failed. The recorded verdict is inconclusive.

With shared parameters, hard prompts are carried by other prompts' updates (T/T_pred down to 0.02), and about a third are never solved. The √G ratio collapses to 2–2.5 whatever G is.

Adam on private parameters gives a GRPO/Dr. GRPO speed-up of 0.90–1.00 at every G. Its per-parameter normalisation discards the advantage magnitude, and the division by the group std acts on exactly that magnitude. At η = 0.05 the PPO clip leaves every summary statistic unchanged to two decimals.

### 3.5 The Adam clock (pre-registered follow-up)

Under Adam a private parameter's step is lr·m̂/√v̂. Iterating Adam's recursion on the expected moments, m ← β₁m + (1−β₁)E[Δ] and v ← β₂v + (1−β₂)E[Δ²], from logit(p₀) to 0 gives a clock with no fitted constant. On hard prompts almost every informative group has one success, so E[Δ]/√E[Δ²] ≈ √(Gp) for both normalisers. Hence T ∝ 1/√(G·p₀) and the std division has no effect.

We derived the law after seeing §3.4's Adam runs. We then tested it on fresh seeds, on group sizes (8, 32), a step size (3·10⁻²) and β₂ (0.99) that had not been seen. The 10 configurations were G ∈ {4, 8, 32, 64} × lr ∈ {10⁻², 3·10⁻²} at β₂ = 0.999, plus G ∈ {8, 32} at β₂ = 0.99.

| | |
|---|---|
| cells with median T/T_pred in [0.8, 1.25] | 96.7% (outside the hardest bin: 1.00–1.10) |
| hardest-bin Dr. GRPO/GRPO speed-up | 0.97–1.00 in all 10 configurations (√G = 2–8 under SGD) |
| hardest-bin G-slope, measured vs predicted | −0.507 vs −0.469 (GRPO); −0.520 vs −0.481 (Dr. GRPO) |
| quasi-static law lr·(B/M)·E[Δ]/√E[Δ²] | T/T_qs 0.61–1.22; v's lag must be modelled |

Both pre-registered tests passed. The misses (up to 1.34) are all in the hardest bin with few informative groups per v-window, where a noisy v̂ makes Adam slower than its expected-moment recursion.

### 3.6 Shared parameters: a mean-field clock (pre-registered follow-up)

With shared features, logit_x = c_x + θ_x + θ_s·f(x). We replace every sampled quantity by its expectation and integrate all M prompts jointly:
- **SGD:** θ_s += η_s M⁻¹ Σ_y E[Δ_y] f(y).
- **Adam:** Adam's recursion on E[g] and E[g²] = E[g]² + Var[g].

A prompt's predicted solve time is the first time c_x + θ_x + θ_s·f(x) ≥ 0; if that never happens, it is predicted to starve. The model has no fitted constant.

On fresh seeds, for SGD and Adam with (G, λ) ∈ {(4, 0.1), (4, 1), (64, 0.1), (64, 1), (16, 0.3)}:
- 93.3% of cells have median T/T_pred in [0.8, 1.25];
- every configuration's solved fraction is predicted to within 0.021;
- each prompt's solved/unsolved fate agrees for 93.6% of prompts.

Both pre-registered tests passed. Per-prompt scatter is real (10th–90th percentile of T/T_pred is 0.5–2.1 under full sharing with SGD), but the population is predicted. Under full sharing the GRPO/Dr. GRPO speed-up is about 2 for every G, because mid-difficulty prompts drive the shared vector and there the std division is worth 1/√(p(1−p)).

## 4 Discussion

**Two clocks.** Under SGD, the std division is the entire √G gain on hard prompts. Under Adam it does nothing, and the group size gives √G to both methods through E[Δ]/√E[Δ²] ≈ √(Gp). The optimiser decides what the normaliser does.

**Reading the disputes.** Ge et al.'s curvature account is the easy-regime limit, where the division acts as \(1/\sqrt{p(1-p)}\). Dr. GRPO's bias account is about the fixed point, which a clock does not see. On hard prompts neither account applies. A useful group nearly always has one success, the division rescales its advantage to \(\sqrt{G-1}\), and that is the whole effect. A curriculum that admits a prompt of pass rate \(p_0\) is buying \(1/(\eta\sqrt{G}\,p_0)\) updates of it under GRPO, and \(1/(\eta p_0)\) under Dr. GRPO.

**Limits.** The clock is a law for parameters private to a prompt, trained by SGD (§3.4). Routing 10% of the drift through shared features breaks it, and Adam on private parameters erases the √G ratio. In an LLM both apply, so the clock should be read as the mechanism that sharing and adaptive optimisers modulate, not as a prediction of LLM solve times. The PPO clip caps a single update at about \(\log(1+\varepsilon)\) in logit, which binds in the hard regime when \(\eta\sqrt{G}\) is large. Dynamic sampling conditions on \(0 < k < G\) and should restore the −½ exponent in updates but not in samples; the same binomial sum gives it.

**Next.** A log-linear policy over shared features with Adam and the clip; then an LLM check with base-model pass rates measured per prompt and the GRPO/Dr. GRPO solve-time ratio reported by difficulty bin against \(\sqrt{G}\).

## References

Shao et al. 2024 (DeepSeekMath, GRPO); Liu et al. 2025, *Understanding R1-Zero-like training* (Dr. GRPO, 2503.20783); Yu et al. 2025 (DAPO); Ge, Yin, Liang & Zhang 2026, *Why GRPO needs normalization* (2601.23135); Bay & Yearick 2026, *GRPO, Dr. GRPO, and DAPO are three operations on one number* (2607.00152); *Unlearnable, or unmeasured? On the reliability of difficulty labels in RLVR* (2609.40115); Mei et al. 2020 (softmax policy-gradient rates); Fan et al. 2026 (2601.15609).
