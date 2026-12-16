# Under Function Approximation, a Shaping Potential Is a Feature with Its Weight Fixed at One

*RLC-length draft; every number is from this folder's results.*

## Abstract

Potential-based reward shaping is policy-invariant, but the theorem is tabular. With a function approximator, it is known only that a potential lying in the span of the features shifts the TD fixed point harmlessly, and that otherwise invariance cannot be assumed. We give the general answer. For linear TD with projection Π, the shaped estimate plus the potential Φ has error

\((I - \gamma\Pi P)^{-1}(I - \Pi)(\Phi - Q)\),

and shaped fitted Q-iteration has the same structure with T*. A potential is a feature whose weight is fixed at one. It helps exactly as much as it removes unrepresentable structure from the value, and hurts as much as it adds, amplified by the horizon. The correct potential gives exact values even when the value is not representable. Adding ξ to it leaves an error that depends on ξ alone.

In a pre-registered study:
- sampled TD matches the identity with Pearson 1.0000 and 0.08% median deviation over 240 cases;
- in 50 control problems the residual ‖(I−Π)(Q*−Φ)‖ ranks the value error perfectly;
- for a neural critic, the error of the same network regressed onto Q* − Φ ranks the potentials (Spearman 0.80); V* + checkerboard was worse than no shaping in 10 of 10 seeds, and V* better in 10 of 10.

At the policy level invariance fails often: shaping changed the greedy action in a median 37% of states. The residual norm does not predict the direction, but the identity's action differences do. Linearised around π*, they predict the shaped learner's greedy action in 87.6% of states, against 63.8% for the invariance assumption, on 50 fresh MDPs. They also rank policy suboptimality with Spearman 0.71. Both pre-registered verdicts are **supported**. For an MLP critic in a harder gridworld, a neural version of the criterion ranks potentials by the suboptimality they cause (Spearman 0.53). It does not beat the invariance assumption state by state (76.1% against 75.6%), because a quarter of the network's greedy actions depend on its initialisation (pre-registered verdict: inconclusive). A second test removed both stated causes: the target was a 5-network ensemble, and the predictor estimated Π inside the bootstrapped loop. The predictor ranked potentials at 0.65 but still matched invariance state by state (84.5% against 85.1%) and predicted only a fifth of the harm (verdict: killed). The per-state criterion is therefore a linear result. For neural critics the claim is a ranking of potentials.

## 1 Introduction

Shaping with a potential, F = γΦ(s′) − Φ(s), leaves the optimal policy of an MDP unchanged (Ng, Harada & Russell 1999). In tabular TD it is equivalent to initialising Q at Φ (Wiewiora 2003). The result is the default justification for heuristic potentials, intrinsic-motivation potentials, bootstrapped potentials, and now potentials scored by language models, which are advertised as "policy-invariant".

Every one of these uses a function approximator. Bordelon et al. (2023) showed that a potential linear in the features shifts the linear-TD fixed point by its weights. A JMLR (2024) appendix notes that otherwise invariance is not guaranteed. Neither says what the shaped learner converges to when the potential is not representable, which is the generic case.

**Contributions.**
1. The general fixed-point error identity for shaped linear TD and shaped fitted Q-iteration.
2. Its corollaries: the right potential is free, and an added ξ contributes only its own unrepresentable residual.
3. A neural analogue that predicts which potentials help, from a supervised fit.
4. A pre-registered test, including a direct measurement of how often shaping changes the greedy policy under function approximation.

## 2 The identity

Let T be the Bellman operator of a fixed policy, Π = F(FᵀDF)⁻¹FᵀD the D-weighted projection, and Φ a potential lifted to state-action pairs. The shaped operator is T_Φ v = T(v + Φ) − Φ. The linear-TD fixed point solves Fw = ΠT_Φ Fw. Writing z = Fw + Φ,

\(z = \Pi T z + (I - \Pi)\Phi\), and so \(z - Q = (I - \gamma\Pi P)^{-1}(I - \Pi)(\Phi - Q)\).

With Φ = 0 this is the classical projected fixed-point error. With Φ in the span it reduces to the same error (the known case). With Φ = Q it is zero, whether or not Q is in the span. With Φ = Q + ξ it is \((I-\gamma\Pi P)^{-1}(I-\Pi)\xi\).

Shaped fitted Q-iteration satisfies \(z_{k+1} = \Pi T^\ast z_k + (I-\Pi)\Phi\), because Φ depends on the state only and passes through the max.

For a neural critic, "representable" becomes "fit well by this network". The predictor is the regression error of the same network on Q* − Φ.

## 3 Pre-registered study

**Part 1, linear evaluation.** 20 Markov reward processes with 30 states and 6 random features; 12 potentials; on-policy sampled TD(0), 100,000 steps, Polyak-averaged.

| Φ | ‖z − V‖_D measured | predicted |
|---|---|---|
| 0 | 2.100 | 2.099 |
| ΠV | 2.099 | 2.099 |
| ½V | 1.050 | 1.050 |
| V | 0.006 | 0.000 |
| V + 0.25ξ, 0.5ξ, 1ξ, 2ξ | 0.152, 0.302, 0.601, 1.206 | 0.151, 0.301, 0.603, 1.206 |
| ξ, 0.25 → 2 | 2.099 → 2.363 | 2.100 → 2.364 |

Pearson 1.0000; median relative deviation 0.08%. With large ξ (η = 2), V + ξ is worse than no shaping in 35% of instances; at η ≤ 0.5, never.

**Part 2, linear control.** 50 MDPs with 30 states, 3 actions and 24 features; fitted Q-iteration with exact least squares.
- The residual ranks the value error with Spearman 1.000 in 50 of 50 MDPs.
- The greedy action differs from the unshaped run in a median 37% of states, and suboptimality moves by more than 0.1 in 92% of (MDP, potential) pairs.
- The residual does not predict that direction (Spearman 0.21).
- Φ = V* lowers the value error in every MDP but leaves the policy as good or better in only 46%.

**Part 3, deep.** A 10×10 gridworld with coordinate inputs; MLP fitted Q-iteration; 10 seeds.

| Φ | supervised residual of Q* − Φ | shaped-FQI value error | seeds with a suboptimal greedy policy |
|---|---|---|---|
| V* | 0.0003 | 0.0017 | 0/10 |
| V* + linear ramp | 0.0004 | 0.0019 | 0/10 |
| none | 0.0006 | 0.0063 | 0/10 |
| Manhattan distance | 0.0012 | 0.0037 | 0/10 |
| checkerboard | 0.0067 | 0.0392 | 3/10 |
| V* + checkerboard | 0.0156 | 0.0380 | 3/10 |

The median per-seed Spearman is 0.80. V* + checkerboard was worse than no shaping in 10 of 10 seeds, and V* better in 10 of 10.

### 3.4 A policy-level flip criterion (pre-registered follow-up)

We linearise the identity around π*: e = (I − γΠP_{π*})⁻¹(I − Π)(Φ − Q*), and predict the greedy action as argmax_a(Q* + e)(s, a). On 50 fresh random MDPs with linear features and a range of potentials:
- **K5.** The predicted action matches the shaped learner's in 87.6% of states. The invariance baseline, which predicts the unshaped greedy action, matches 63.8%.
- **K6.** Median within-MDP Spearman between predicted and actual policy suboptimality: 0.71.
- **Reported.** Pearson between the predicted and actual fraction of states flipped away from π*: 0.86.

### 3.5 The flip criterion for a neural critic (pre-registered follow-up)

**Setup.** 12 fresh 12×12 gridworlds:
- a random goal and 14 traps;
- slip 0.1 and random terrain costs, so action gaps are small;
- γ = 0.9 and coordinate inputs.

The learner is an MLP 2–64–64–4 trained by shaped FQI. There are ten potentials: none, V*, distance, a random smooth potential, V* + smooth, checkerboard, V* + checkerboard, and V* plus iid noise at three levels as a stand-in for LLM scores.

**Predictor.** The neural stand-in for (I − Π)(Φ − Q*) is e₀, the residual of the same architecture regressed onto Q* − Φ. The amplification (I − γΠP_{π*})⁻¹ is a neural Neumann series, e = e₀ + Fit(γP_{π*}e).

| Φ | actions changed vs. unshaped | agreement: criterion | agreement: invariance | agreement: replicate learner | suboptimality | predicted |
|---|---|---|---|---|---|---|
| V* | 0.16 | 0.87 | 0.84 | 0.87 | 0.011 | 0.004 |
| distance | 0.16 | 0.84 | 0.84 | 0.85 | 0.006 | 0.005 |
| smooth | 0.17 | 0.84 | 0.83 | 0.83 | 0.020 | 0.006 |
| V* + 0.5 iid | 0.29 | 0.71 | 0.71 | 0.72 | 0.117 | 0.005 |
| V* + 1 iid | 0.34 | 0.66 | 0.66 | 0.67 | 0.143 | 0.020 |
| V* + 0.5 checkerboard | 0.24 | 0.75 | 0.76 | 0.69 | 0.078 | 0.018 |
| checkerboard | 0.44 | 0.55 | 0.56 | 0.51 | 0.308 | 0.054 |

Means over 12 seeds; the unshaped suboptimality is 0.021. Shaping changes the neural learner's greedy action in 16–44% of states.
- **K7 failed.** The criterion agrees with the shaped learner in 76.1% of states, against 75.6% for invariance (threshold: +5 points).
- **K8 passed.** The median within-seed Spearman between predicted and actual suboptimality is 0.53 (threshold 0.5). Across all runs, the predicted fraction of states off π* ranks the actual one at 0.62.
- **The noise ceiling.** A second learner with the same potential and another initialisation agrees with the first in only 75.2% of states. Per-state greedy actions of a single network are as much a property of its initialisation as of Φ, and the invariance baseline, which shares the initialisation, inherits that for free.
- **Magnitude.** The criterion ranks potentials but underestimates the harm, by a median factor of 2.5. The gap is largest for iid noise. The supervised network nearly interpolates V* + noise on 130 states, so e₀ is small, while the bootstrapped learner leaves the noise unfit. Regression on a fixed target is a weaker Π than the network inside fitted Q-iteration.

### 3.6 Neural criterion against an ensemble, with an in-loop Π (pre-registered follow-up)

Section 3.5 left two explanations for its failure. A single network's greedy actions are noisy across initialisations. And regression on a fixed target is a weaker Π than the network inside FQI. This test removes both. It uses 6 fresh gridworlds from the same generator, the same ten potentials and the same learner.
- **Target.** The greedy action of the mean Q of a 5-network shaped-FQI ensemble.
- **Predictor.** A 5-network fitted Q-evaluation of π* on the shaped reward, with the same network, schedule and budget as the learner. Its error relative to Q* is the neural (I − γΠP_{π*})⁻¹(I − Π)(Φ − Q*), with Π the network as trained inside the bootstrapped loop. It never sees the learner's output.

| Φ | actions changed vs. unshaped | agreement: criterion | agreement: invariance | agreement: replicate ensemble | suboptimality | predicted |
|---|---|---|---|---|---|---|
| V* | 0.08 | 0.90 | 0.92 | 0.92 | 0.007 | 0.001 |
| distance | 0.08 | 0.90 | 0.92 | 0.90 | 0.005 | 0.003 |
| smooth | 0.10 | 0.91 | 0.90 | 0.91 | 0.004 | 0.002 |
| V* + 0.5 iid | 0.15 | 0.84 | 0.85 | 0.85 | 0.021 | 0.004 |
| V* + 1 iid | 0.22 | 0.77 | 0.78 | 0.74 | 0.048 | 0.013 |
| V* + 0.5 checkerboard | 0.14 | 0.85 | 0.86 | 0.80 | 0.024 | 0.007 |
| checkerboard | 0.36 | 0.64 | 0.64 | 0.63 | 0.167 | 0.024 |

Means over 6 seeds; the unshaped suboptimality is 0.026.
- **K9 failed.** On shaped runs, the criterion agrees with the ensemble's greedy action in 84.5% of states, against 85.1% for invariance (threshold: +3 points).
- **The ceiling is still binding.** Two disjoint ensembles agree in 83.1% of states, against 76.6% for single networks. But shaping changes the ensemble's action in only 14.9% of states, fewer than the 16.9% on which two ensembles disagree. Invariance scores the same against the other ensemble's unshaped run (85.2%), so its score does not come from a shared initialisation.
- **K10 failed on magnitude; ranking passed.** The median within-seed Spearman between predicted and actual suboptimality is 0.65 (threshold 0.6). But the predicted mean suboptimality is 0.19 of the actual (required: 0.5–2), no better than the supervised predictor of §3.5 recomputed the same way (0.18).
- **Why the magnitude fails.** The missing harm comes from the max operator. The unshaped ensemble is already off π* in 11% of states. An evaluation of π*, which is the identity linearised around π*, cannot reproduce that.
- **Ranking.** Pooled, the criterion ranks suboptimality at 0.68 and the fraction of states off π* at 0.70. Its error norm ranks the learner's value error at 0.82 (exploratory).

## 4 Discussion

**What invariance becomes.** Under function approximation, choosing a potential is choosing a fixed feature. The question to ask is not whether it is potential-based, but how much unrepresentable structure Q* − Φ has left. For a noisy potential, such as one scored by a language model, the noise's unrepresentable part enters the value one-for-one, amplified by up to 1/(1−γ). It is never free.

**What the law does not give.** The greedy policy depends on the action differences of the error. Norms of the residual do not predict whether shaping improves the policy, and the "ideal" potential V* worsened the greedy policy in about half of the control problems while improving the value in all of them. A flip criterion compares the error's action differences with the true action gaps. §3.4 computes it from the identity, and it predicts the shaped policy well above the invariance baseline.

**Limits.** Linear and small-MLP settings. The pilot's deep environment was easy (unshaped error 0.006). In the harder one (§3.5–3.6), the neural criterion ranks potentials but does not predict individual actions better than invariance. This holds even against an ensemble target with Π measured inside the bootstrapped loop. It also underestimates harm about fivefold, because linearising around π* misses the error that the max operator adds. The per-state criterion is established only for linear function approximation.

## References

Ng, Harada & Russell 1999; Wiewiora 2003; Bordelon, Masset, Kuo & Pehlevan 2023 (2307.04841); JMLR 25 (2024), paper 24-0040; Harutyunyan, Devlin, Vrancx & Nowé 2015; Müller & Kudenko 2025 (2502.01307); Forbes et al. 2024 (potential-based intrinsic motivation); 2501.00989 (bootstrapped reward shaping); 2608.18008 (LLM potentials); 2611.30492; Tsitsiklis & Van Roy 1997.
