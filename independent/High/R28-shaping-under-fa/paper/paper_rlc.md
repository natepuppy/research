# Under Function Approximation, a Shaping Potential Is a Feature with Its Weight Fixed at One

*Draft for RLJ/RLC. Every number is produced by the code in this folder; the source file of each is listed in Appendix C. The RLJ-template version is built from this file into `paper/latex/` by `independent/tools/build_rlj.ps1`.*

## Cover page

### Abstract

Potential-based reward shaping leaves the optimal policy unchanged, but the proof is tabular. Under linear function approximation the shaped TD fixed point is known in weight form, a potential in the span of the features is known to be harmless, and invariance is known to fail otherwise. We restate the fixed point as an error. The shaped estimate plus the potential Φ differs from the true value Q by \((I - \gamma\Pi P)^{-1}(I - \Pi)(\Phi - Q)\), where Π projects onto the features. Shaped TD therefore approximates Q − Φ, and the potential acts as a feature whose weight is fixed at one. On-policy, the error is between 1 and \(1/\sqrt{1-\gamma^2}\) times the part of Φ − Q that the features cannot represent. In pre-registered tests the identity matched sampled TD to 0.08% on 20 random processes, and the residual ranked the value error with a median within-problem Spearman correlation of 1.00 over 50 random control problems. Shaping changed the greedy action in a median 37% of states (95% bootstrap interval 33–40%), and a linearisation of the identity predicted the shaped learner's greedy action in 87.6% of states, against 63.8% for the invariance assumption (difference 23.9 points, interval 22.5–25.3). For MLP critics the per-state prediction failed two pre-registered tests. On twelve fresh environments a predictor's error norm ranked the value error across potentials (Spearman 0.72 pooled, interval 0.56–0.84; 0.67 within environment), as pre-registered, but its ranking of policy suboptimality fell below the registered threshold (0.53 against 0.6) and it predicted 8% of the harm. For neural critics we therefore claim only evidence for a ranking of value error.

### Summary

Potential-based reward shaping preserves the optimal policy, but the proof is tabular. For linear TD the shaped fixed point is known in weight form. We restate it as an error: the shaped estimate plus the potential Φ differs from the true value Q by \((I - \gamma\Pi P)^{-1}(I - \Pi)(\Phi - Q)\), so the potential acts as a feature whose weight is fixed at one. Pre-registered tests support the identity and a criterion for which greedy actions shaping changes under linear critics. For MLP critics the per-state criterion failed its tests, and we claim only that a predictor's error norm ranks the value error across potentials.

### Contributions

1. **An error form of the shaped linear-TD fixed point, with a two-sided bound.** The shaped estimate plus the potential has error \((I - \gamma\Pi P)^{-1}(I - \Pi)(\Phi - Q)\). With on-policy weighting its norm lies between \(\|(I-\Pi)(\Phi - Q)\|_D\) and that quantity divided by \(\sqrt{1-\gamma^2}\).
   *Context:* Lo et al. (2024, Appendix C.1) give the same fixed point in weight form and show that invariance holds for potentials linear in the features and can fail otherwise. The bound is that of Tsitsiklis and Van Roy (1997) applied to the shaped problem. The identity restates a known fixed point; it adds the reading in terms of what the features cannot represent. Linear features and a fixed policy only.
2. **Evidence on how often invariance fails at the policy level, and a criterion that predicts the failure for linear critics.** In 50 random control problems shaping changed the greedy action in a median 37% of states. The identity, linearised around the optimal policy, predicted the shaped learner's greedy action in 87.6% of states on 50 fresh problems, against 63.8% for the invariance assumption.
   *Context:* Random MDPs with 30 states and 24 features. The criterion uses Q*, so it explains which actions flip; it is not a rule for choosing a potential.
3. **For neural critics, a tested boundary on what carries over.** For MLP critics the criterion did not predict greedy actions better than the invariance assumption (76.1% against 75.6% for one network, 84.5% against 85.1% for an ensemble of five). A predictor's error norm ranked the value error across potentials on twelve fresh environments (Spearman 0.72 pooled); its ranking of policy suboptimality did not pass its test (0.53 against a threshold of 0.6).
   *Context:* Two-layer MLPs trained by fitted Q-iteration with expected targets on 12×12 gridworlds. No deep RL benchmark and no sampled data.
4. **A complete pre-registration record.** Eleven tests with thresholds written before the runs: seven passed and four failed. Each failure is reported with the claim it removed.
   *Context:* Design probes on seeds outside the tests are disclosed.

### Keywords

reward shaping, potential-based shaping, linear function approximation, temporal-difference learning, policy invariance, pre-registration

### Running title

A Shaping Potential Is a Feature with Its Weight Fixed at One

---

## 1 Introduction

Shaping with a potential, F(s, s′) = γΦ(s′) − Φ(s), leaves the optimal policy of an MDP unchanged (Ng et al., 1999). In tabular TD it is equivalent to initialising the values at Φ (Wiewiora, 2003). This is the standard justification for distance heuristics, potentials built from intrinsic motivation (Forbes et al., 2024), bootstrapped potentials (Adamczyk et al., 2025), and potentials scored by a language model, which are described as policy-invariant (Hounwanou et al., 2026).

All of these are used with a function approximator, where the tabular proof does not apply. Three things are known for linear TD. Bordelon et al. (2023) show that a potential linear in the features shifts the fixed point by the potential's weights. Lo et al. (2024, Appendix C.1) write the shaped fixed point for any potential in weight form, \(w' = w_{\text{TD}} + A^{-1}\,\mathbb E[x(S,A)(\gamma\Phi(S') - \Phi(S))]\), show that the greedy policy is preserved when Φ is linear in the features, give a four-state example in which it is not, and conclude that little can be said in general without knowing the features or the potential. Khabibullaev and Dandekar (2026) report empirically that invariance of the policy does not make learning invariant.

This paper asks what the known fixed point says about error, and tests the answer. Section 2 rewrites it in function space. The shaped learner approximates Q − Φ, and its error is the classical projected-fixed-point error with Q − Φ in place of Q. Three readings follow.
- A potential is a feature whose weight the learner cannot change. It helps by the amount of unrepresentable structure it removes from the value, and hurts by the amount it adds.
- The correct potential gives exact state values even when the value function is not representable.
- A potential V + ξ leaves an error that depends on ξ alone.

Sections 4–6 test these readings in pre-registered experiments, at the level of values and at the level of the greedy policy, for linear and for neural critics. The linear results hold. The neural results are mixed, and we report which claims the failed tests removed.

## 2 The shaped fixed point as an error

### 2.1 Setting

A policy π is fixed. Q is its value function, written as a vector over state-action pairs (or over states, for state values), P is the transition matrix of the chain it induces on those pairs, and T v = r + γPv. The approximation is linear, v = Fw, with features F of full column rank. D is a diagonal matrix of positive weights and \(\Pi = F(F^\top D F)^{-1}F^\top D\) is the D-weighted projection onto the span of F. A potential Φ on states is lifted to state-action pairs by Φ(s, a) = Φ(s).

Shaping replaces the reward r(s, a, s′) by r + γΦ(s′) − Φ(s). The shaped Bellman operator is \(T_\Phi v = T(v + \Phi) - \Phi\), and the value function of the shaped problem is Q − Φ (Ng et al., 1999). Linear TD on the shaped problem converges, when it converges, to the solution of \(Fw = \Pi T_\Phi Fw\).

### 2.2 The identity

Write z = Fw + Φ for the estimate of Q that the shaped learner implies. Substituting,

\[
z = \Pi T z + (I - \Pi)\Phi .
\]

Since Q = TQ = ΠTQ + (I − Π)Q, subtracting gives \(z - Q = \gamma\Pi P(z - Q) + (I - \Pi)(\Phi - Q)\), and so

\[
z - Q \;=\; (I - \gamma\Pi P)^{-1}(I - \Pi)(\Phi - Q). \tag{1}
\]

This is the classical error of the projected fixed point (Tsitsiklis and Van Roy, 1997), applied to the shaped problem. Unshaped TD approximates Q and leaves the error \((I - \gamma\Pi P)^{-1}(I - \Pi)(-Q)\). Shaped TD approximates Q − Φ. Equation (1) is algebraically the weight-form fixed point of Lo et al. (2024), multiplied by F and with Φ added. Nothing in it is a new fixed point. Its use is that it is stated in terms of one quantity, the part of Φ − Q outside the span of the features, which we call the residual.

**When (1) holds.** The matrix \(A = F^\top D(I - \gamma P)F\) that decides whether the TD fixed point exists, and whether TD(0) converges to it, does not contain Φ. Shaping changes only the right-hand side of the TD equations. So the shaped fixed point exists exactly when the unshaped one does.
- *On-policy.* If D is the stationary distribution of P, then \(\|P\|_D \le 1\) and \(\|\Pi\|_D \le 1\), so \(\|\gamma\Pi P\|_D \le \gamma\), the inverse in (1) exists, and TD(0) converges to the fixed point with probability one under the usual step-size conditions (Tsitsiklis and Van Roy, 1997).
- *Other weightings.* ΠT need not be a contraction and TD(0) can diverge. Equation (1) holds whenever A is nonsingular, and describes the fixed point, not whether an algorithm reaches it.

### 2.3 Consequences

**The weight is fixed at one.** The learner's estimate is z = Fw + 1·Φ. If Φ were appended to F as a feature, its weight would be fitted and the residual could only shrink. Shaping instead fixes the weight, so the residual can grow.

**In the span.** If Φ = Fu then (I − Π)Φ = 0 and (1) is the unshaped error: the weights shift by u and nothing else changes (Bordelon et al., 2023; Lo et al., 2024).

**The correct potential is exact.** For state values, Φ = V gives z = V whether or not V is in the span. For action values a state potential cannot equal Q. With Φ = V the residual is the unrepresentable part of the advantage, \((I - \Pi)(V - Q)\).

**A wrong potential costs only its own residual.** With Φ = V + ξ the error is \((I - \gamma\Pi P)^{-1}(I - \Pi)\xi\). It does not depend on V. It is worse than no shaping exactly when the amplified residual of ξ exceeds that of V.

**Corollary 1 (two-sided bound, on-policy).** If D is the stationary distribution of P,

\[
\|(I - \Pi)(\Phi - Q)\|_D \;\le\; \|z - Q\|_D \;\le\; \frac{\|(I - \Pi)(\Phi - Q)\|_D}{\sqrt{1 - \gamma^2}} .
\]

*Proof.* In \(z - Q = \gamma\Pi P(z - Q) + (I - \Pi)(\Phi - Q)\) the first term is in the span of F and the second is D-orthogonal to it. By Pythagoras, \(\|z - Q\|_D^2 = \gamma^2\|\Pi P(z - Q)\|_D^2 + \|(I - \Pi)(\Phi - Q)\|_D^2\). The first term is at least zero and at most \(\gamma^2\|z - Q\|_D^2\). \(\square\)

The lower bound holds for every weighting, because it uses only the orthogonality. The upper bound is Tsitsiklis and Van Roy's with Q − Φ in place of Q. The error is the residual, amplified by a factor between 1 and \(1/\sqrt{1-\gamma^2}\) (3.2 at γ = 0.95), not by the horizon 1/(1 − γ) (20 at γ = 0.95).

### 2.4 Control

Shaped fitted Q-iteration with the optimality operator T* satisfies

\[
z_{k+1} = \Pi T^\ast z_k + (I - \Pi)\Phi ,
\]

because Φ depends on the state only and so passes through the maximum over actions. ΠT* is not a contraction in general, and the iteration need not converge. If it converges to z, then \(z - Q^\ast = \Pi(T^\ast z - T^\ast Q^\ast) + (I - \Pi)(\Phi - Q^\ast)\), and the same orthogonality gives \(\|z - Q^\ast\|_D \ge \|(I - \Pi)(\Phi - Q^\ast)\|_D\) for any weighting. With \(\pi_z\) the greedy policy of z, equation (1) holds exactly with Q and P replaced by those of \(\pi_z\).

For the policy we linearise around the optimal policy π*:

\[
e = (I - \gamma\Pi P_{\pi^\ast})^{-1}(I - \Pi)(\Phi - Q^\ast), \qquad \text{predicted greedy action} = \arg\max_a\,(Q^\ast + e)(s, a). \tag{2}
\]

State s is predicted to flip when some action's error advantage e(s, a) − e(s, a*) exceeds its true gap Q*(s, a*) − Q*(s, a). This is a linearisation, exact only if the shaped learner's greedy policy is π*.

### 2.5 A neural analogue

For a network there is no projection. We use two stand-ins, both of which need Q*.
- *Supervised residual.* The error of the same architecture regressed onto Q* − Φ, with no bootstrapping. This plays the role of (I − Π)(Φ − Q*).
- *In-loop evaluation.* Fitted Q-evaluation of π* on the shaped reward, with the learner's network, schedule and budget. Its error against Q* plays the role of e in (2), with Π the network as it is trained inside the bootstrapped loop.

Neither is derived. Section 6 tests them.

## 3 Related work

**Shaping.** Ng et al. (1999) prove policy invariance, and Wiewiora (2003) the equivalence with initialisation; both are tabular. Harutyunyan et al. (2015) express arbitrary rewards as potential-based advice by learning a second value function. Müller and Kudenko (2025) study how the offset and scale of a potential change its effect in practice. Cheng et al. (2021) analyse a heuristic used as a potential together with a shortened horizon, and bound the bias in terms of how far the heuristic is from the optimal value; their analysis is not about the projection error of a function approximator.

**Shaping with function approximation.** The closest work is Appendix C.1 of Lo et al. (2024), described in Section 1. We take from it the fixed point. We add the error form, the two-sided bound, the exact and ξ-only cases, the control version, the policy-level criterion, and the tests. Bordelon et al. (2023) study the learning dynamics of linear TD and treat shaping with a potential in the span. Khabibullaev and Dandekar (2026) show empirically, in navigation with a limited view, that policy invariance does not make learning invariant.

**Potentials from learned or external sources.** Bootstrapped shaping uses the agent's own value estimate as the potential (Adamczyk et al., 2025). Forbes et al. (2024) convert intrinsic-motivation rewards to potential form. Hounwanou et al. (2026) score potentials with a language model. In each case the potential is not in the span of the critic's features in general, so equation (1) describes what a linear critic would converge to.

## 4 Tests of the identity

All thresholds in Sections 4–6 were written before the corresponding runs, and are listed with their outcomes in Appendix B. Each test compares a point estimate with its threshold, as registered.

**Uncertainty.** A range in square brackets after a statistic is a 95% percentile bootstrap interval from 10,000 resamples of the independent unit of the experiment (the random process in Section 4.1, the MDP in Sections 4.2 and 5, the environment seed elsewhere), with all potentials of a resampled unit kept together. The number of units is stated in each section. Where an interval contains a test's threshold we say so.

**Hyperparameters.** No hyperparameter search was run. Step sizes, schedules and network sizes were set by hand: in Section 4 on a short smoke run, and in Sections 5 and 6 after design probes on instances outside the test sets (15 MDPs for Section 5, one gridworld for Section 6), with the aim that the learner converges. The smoke run also fixed two design choices in Section 4.2 before its test was registered: 24 features (with 8, every policy was close to random), and value error as the outcome of K2 (suboptimality was tried first; it is reported and not tested). The probes are disclosed in the repository.

### 4.1 Linear policy evaluation (K1)

Twenty random Markov reward processes with 30 states, Dirichlet(0.3) transitions, γ = 0.95, rewards uniform on [−1, 1], six Gaussian features, and stationary weighting. Twelve potentials: 0, ΠV, ½V, V, V + ηξ and ηξ, where ξ is a random direction orthogonal to the features scaled to the standard deviation of V and η ∈ {0.25, 0.5, 1, 2}. On-policy semi-gradient TD(0) on sampled transitions, step size \(0.5/(1 + t/2000)^{0.6}\), 100,000 steps, Polyak-averaged over the second half.

| Φ | \(\|z - V\|_D\) measured | from (1) |
|---|---|---|
| 0 | 2.100 | 2.099 |
| ΠV | 2.099 | 2.099 |
| ½V | 1.050 | 1.050 |
| V | 0.006 | 0.000 |
| V + ηξ, η = 0.25, 0.5, 1, 2 | 0.152, 0.302, 0.601, 1.206 | 0.151, 0.301, 0.603, 1.206 |
| ηξ, η = 0.25 → 2 | 2.099 → 2.363 | 2.100 → 2.364 |

*Table 1. Medians over 20 random processes.*

Over the 240 cases the Pearson correlation between measured and predicted error is 1.0000 and the median relative deviation is 0.08% [0.06%, 0.10%] (thresholds 0.95 and 10%). Shaping with V gives a median error of 0.006 [0.005, 0.007], against 2.10 [0.90, 2.68] without shaping, although V is not representable.

**The bound.** Over the 220 cases with a nonzero residual, the measured error divided by the residual norm has minimum 1.002, median 1.03 [1.02, 1.04] and maximum 1.20. Corollary 1 allows 1 to 3.20.

**A correction.** Before the pilot we wrote that V + ξ would be worse than no shaping. The runs contradict that. It was worse in no instance at η ≤ 0.5 and in 35% of instances at η = 2. The statement in Section 2.3 is the corrected one.

### 4.2 Linear control (K2)

Fifty random MDPs with 30 states, 3 actions and 24 random state-action features, uniform weighting over state-action pairs, and linear fitted Q-iteration with exact least squares for 300 iterations. Eleven potentials built on V* as in Section 4.1. The weighting is not on-policy, so convergence is not guaranteed; the iteration converged in 550 of 550 runs.

- **Value.** The residual \(\|(I - \Pi)(Q^\ast - \Phi)\|_D\) ranks the value error with a median within-MDP Spearman of 1.000 (threshold 0.9); it is exactly 1 in 38 of 50 MDPs and at least 0.82 in all. The value error divided by the residual has median 1.11 [1.09, 1.12] and maximum 1.33, above the lower bound of 1 in Section 2.4.
- **Policy.** The greedy action differs from that of the unshaped run in a median 37% [33%, 40%] of states. Suboptimality moves by more than 0.1 in 92% [89%, 94%] of (MDP, potential) pairs.
- **Direction.** The residual norm does not predict the direction of the policy change (median within-MDP Spearman with suboptimality 0.21 [−0.16, 0.47]). Φ = V* lowers the value error in every MDP and leaves the policy as good or better in only 46% [32%, 60%].

So invariance fails at the policy level in these problems, and a norm of the value error does not say which way.

### 4.3 A small neural critic (K3)

A 10×10 gridworld with goal reward 1, γ = 0.9 and (x, y) inputs. An MLP 2–64–64–4 trained by fitted Q-iteration (40 iterations of 200 full-batch Adam steps), 10 seeds. The predictor is the supervised residual of Section 2.5.

| Φ | supervised residual of Q* − Φ | shaped-FQI value error | seeds with a suboptimal greedy policy |
|---|---|---|---|
| V* | 0.0003 | 0.0017 | 0/10 |
| V* + linear ramp | 0.0004 | 0.0019 | 0/10 |
| none | 0.0006 | 0.0063 | 0/10 |
| Manhattan distance | 0.0012 | 0.0037 | 0/10 |
| checkerboard | 0.0067 | 0.0392 | 3/10 |
| V* + checkerboard | 0.0156 | 0.0380 | 3/10 |

*Table 2. Means over 10 seeds (network initialisations).*

The median per-seed Spearman between residual and value error is 0.80 [0.74, 0.91] (threshold 0.7). V* + checkerboard was worse than no shaping in 10 of 10 seeds and V* better in 10 of 10 (thresholds 8 of 10). The environment is easy: the unshaped error is 0.006 and only the checkerboard potentials change the policy. Section 6 uses a harder one.

## 5 The policy level, linear critics (K5, K6)

Section 4.2 showed that the residual norm does not predict the policy. Equation (2) uses the action differences of the error instead. The test uses 50 fresh MDPs from the generator of Section 4.2 and the same eleven potentials. A design probe on 15 other MDPs set the thresholds.

- **K5.** The predicted greedy action equals the shaped learner's in 87.6% [86.5%, 88.7%] of states (threshold 80%). On the shaped runs it matches 87.7%, and the invariance assumption, which predicts the unshaped learner's greedy action, matches 63.8% [62.3%, 65.4%]. The difference is 23.9 points [22.5, 25.3] (required margin 10 points).
- **K6.** The median within-MDP Spearman between predicted and actual policy suboptimality is 0.71 [0.62, 0.81] (threshold 0.5).
- **Reported.** The predicted and actual fractions of states flipped away from π* correlate at 0.86 [0.82, 0.90].

Both tests passed, and both intervals clear their thresholds. For the linear critics tested, the identity indicates which states a given potential will flip.

## 6 Neural critics

### 6.1 Per-state prediction against a single network (K7, K8)

**Environment.** Twelve 12×12 gridworlds, one per seed: a random goal (+1) and 14 traps (−1), both terminal; a terrain cost per step drawn from U(0, 0.04), so that action gaps are small; slip 0.1; γ = 0.9; (x, y) inputs.

**Learner.** An MLP 2–64–64–4 trained by shaped fitted Q-iteration with expected targets over all states, 150 iterations of 100 full-batch Adam steps, learning rate decaying from 3e-3 to 3e-4.

**Potentials.** Ten, all scaled to the standard deviation of V*: none, V*, negative Manhattan distance, a smooth random Fourier potential, V* + 0.5 smooth, checkerboard, V* + 0.5 checkerboard, and V* plus iid noise at η ∈ {0.25, 0.5, 1}. The last three stand in for a noisy external score.

**Predictor.** The supervised residual e₀ of Section 2.5, amplified by a neural Neumann series e = e₀ + Fit(γP_{π*}e).

| Φ | actions changed vs. unshaped | agreement: criterion | agreement: invariance | agreement: replicate learner | suboptimality | predicted |
|---|---|---|---|---|---|---|
| V* | 0.16 | 0.87 | 0.84 | 0.87 | 0.011 | 0.004 |
| distance | 0.16 | 0.84 | 0.84 | 0.85 | 0.006 | 0.005 |
| smooth | 0.17 | 0.84 | 0.83 | 0.83 | 0.020 | 0.006 |
| V* + 0.5 iid | 0.29 | 0.71 | 0.71 | 0.72 | 0.117 | 0.005 |
| V* + 1 iid | 0.34 | 0.66 | 0.66 | 0.67 | 0.143 | 0.020 |
| V* + 0.5 checkerboard | 0.24 | 0.75 | 0.76 | 0.69 | 0.078 | 0.018 |
| checkerboard | 0.44 | 0.55 | 0.56 | 0.51 | 0.308 | 0.054 |

*Table 3. Means over 12 environments; seven of the ten potentials. The unshaped suboptimality is 0.021.*

Shaping changes the network's greedy action in 16–44% of states.
- **K7 failed.** The criterion agrees with the shaped learner in 76.1% of states, against 75.6% for invariance. The difference is 0.5 points [−0.6, 1.7] (required margin 5 points).
- **K8 passed.** The median within-seed Spearman between predicted and actual suboptimality is 0.53 [0.46, 0.64] (threshold 0.5). The interval contains the threshold, so the pass is marginal.
- **Noise ceiling.** A second learner with the same potential and another initialisation agrees with the first in 75.2% [70.9%, 79.0%] of states. A quarter of a single network's greedy actions are set by its initialisation. The invariance baseline shares the initialisation.
- **Magnitude.** The criterion underestimates the harm by a median factor of 2.5. The gap is largest for iid noise: the supervised network nearly interpolates V* + noise on 130 states, so e₀ is small, while the bootstrapped learner leaves the noise unfit.

### 6.2 Against an ensemble, with the network in the loop (K9, K10)

This test removes both explanations of Section 6.1. Six fresh gridworlds, the same potentials and learner.
- **Target.** The greedy action of the mean Q of five shaped-FQI networks.
- **Predictor.** The in-loop evaluation of Section 2.5, averaged over five networks. It never sees the learner's output.

| Φ | actions changed vs. unshaped | agreement: criterion | agreement: invariance | agreement: replicate ensemble | suboptimality | predicted |
|---|---|---|---|---|---|---|
| V* | 0.08 | 0.90 | 0.92 | 0.92 | 0.007 | 0.001 |
| distance | 0.08 | 0.90 | 0.92 | 0.90 | 0.005 | 0.003 |
| smooth | 0.10 | 0.91 | 0.90 | 0.91 | 0.004 | 0.002 |
| V* + 0.5 iid | 0.15 | 0.84 | 0.85 | 0.85 | 0.021 | 0.004 |
| V* + 1 iid | 0.22 | 0.77 | 0.78 | 0.74 | 0.048 | 0.013 |
| V* + 0.5 checkerboard | 0.14 | 0.85 | 0.86 | 0.80 | 0.024 | 0.007 |
| checkerboard | 0.36 | 0.64 | 0.64 | 0.63 | 0.167 | 0.024 |

*Table 4. Means over 6 environments. The unshaped suboptimality is 0.026.*

- **K9 failed.** The criterion agrees with the ensemble in 84.5% of states, against 85.1% for invariance. The difference is −0.6 points [−2.0, 0.6] (required margin 3 points). Two disjoint ensembles agree in 83.1%. Shaping changes the ensemble's action in 14.9% of states, fewer than the 16.9% on which two ensembles disagree, so the ceiling still binds.
- **K10 failed.** Its ranking clause passed (median within-seed Spearman 0.65 [0.50, 0.79], threshold 0.6). Its magnitude clause did not: the predicted mean suboptimality is 0.19 [0.16, 0.23] of the actual (required 0.5–2). The missing harm comes from the maximum. The unshaped ensemble is already off π* in 11% of states, and an evaluation of π* cannot reproduce that.

After these two tests the per-state criterion is a result for linear critics only. What remained for neural critics was a ranking: the in-loop predictor's error norm ranked the learner's value error at 0.82 [0.69, 0.90] pooled, computed after the fact, and its predicted suboptimality ranked the actual one at 0.65 within seed, as the passing clause of a failed test. Neither was a test of its own.

### 6.3 Does the ranking replicate? (K11, K12)

The two rankings were run as tests on twelve fresh gridworlds (seeds 8000–8011), with the generator, potentials, learner, ensembles and in-loop predictor of Section 6.2. The thresholds were written before the runs and set below the values of Section 6.2. Our stated expectation was that K11 would pass and K12 would land near its threshold.

- **K11 passed.** The Spearman correlation between the predictor's error norm and the ensemble's value error is 0.72 [0.56, 0.84] pooled over the 120 runs (threshold 0.7; Section 6.2 had 0.82), and 0.67 [0.49, 0.78] in the median environment (threshold 0.6; Section 6.2 had 0.69). Across environments it ranges from 0.22 to 0.94. Both intervals contain their thresholds: the test passed as registered, and twelve environments do not establish that the correlation exceeds 0.7.
- **K12 failed.** The median within-environment Spearman between predicted and actual suboptimality is 0.53 [0.41, 0.78] (threshold 0.6; Section 6.2 had 0.65). Pooled it is 0.68 [0.54, 0.77].
- **Reported.** The predicted mean suboptimality is 0.08 [0.06, 0.10] of the actual. The supervised residual, which costs one regression in place of a fitted Q-evaluation, ranks value error at 0.78 [0.64, 0.88] pooled and 0.76 [0.63, 0.88] within environment, and suboptimality at 0.60 within environment. The agreement statistics repeat Section 6.2: criterion 83.8%, invariance 83.2% (difference 0.6 points [−0.3, 1.7]), replicate ensemble 84.8%.

| Φ | ensemble value error | predictor error norm | suboptimality | predicted |
|---|---|---|---|---|
| none | 0.0123 | 0.0077 | 0.0050 | 0.0011 |
| V* | 0.0126 | 0.0075 | 0.0040 | 0.0010 |
| V* + 0.5 smooth | 0.0113 | 0.0078 | 0.0019 | 0.0015 |
| V* + 0.25 iid | 0.0280 | 0.0103 | 0.0144 | 0.0024 |
| distance | 0.0312 | 0.0096 | 0.0149 | 0.0012 |
| V* + 0.5 iid | 0.0315 | 0.0125 | 0.0164 | 0.0022 |
| smooth | 0.0450 | 0.0078 | 0.0449 | 0.0015 |
| V* + 0.5 checkerboard | 0.0566 | 0.0157 | 0.0483 | 0.0037 |
| V* + 1 iid | 0.1505 | 0.0166 | 0.1034 | 0.0039 |
| checkerboard | 0.2797 | 0.0344 | 0.2472 | 0.0210 |

*Table 5. Means over 12 fresh environments, sorted by value error. Bootstrap intervals for the suboptimality column: none [0.002, 0.011], V* + 0.5 iid [0.007, 0.028], V* + 1 iid [0.055, 0.156], smooth [0.004, 0.115], checkerboard [0.195, 0.297].*

The verdict is inconclusive, and as registered the claim that the predictor ranks potentials by the suboptimality they cause is withdrawn. What stands is evidence for a ranking of value error. It is weaker than the after-the-fact number of Section 6.2 suggested (0.72 against 0.82), its interval reaches down to 0.56, and Table 5 shows where it comes from. The predictor separates the checkerboard and the noisy potentials from the rest. It does not see the smooth potential, whose predicted error equals that of no shaping while its value error is nearly four times larger and its suboptimality nine times larger. The cheaper supervised residual ranks value error at least as well, so the bootstrapped loop inside the predictor bought nothing here.

## 7 Discussion

**What invariance becomes.** With a linear critic, choosing a potential is choosing a feature whose weight cannot be learned. The useful question about a potential is how much of Q − Φ the features cannot represent, compared with how much of Q they cannot represent. A potential scored by a noisy external source adds the unrepresentable part of its noise to the value, amplified by a factor between 1 and \(1/\sqrt{1-\gamma^2}\) on-policy. For a linear critic that cost is never zero unless the noise lies in the span. For the neural critics here the statement is weaker. With iid noise at the scale of V*, a five-network ensemble's mean suboptimality rose from 0.005 [0.002, 0.011] to 0.103 [0.055, 0.156] on the twelve environments of Section 6.3. At half that scale it was 0.016 [0.007, 0.028] there, an interval that overlaps the unshaped one, and it did not rise in Section 6.2 (0.021 against 0.026 unshaped). No predictor estimated the size of the harm.

**What the identity does not give.** The greedy policy depends on action differences of the error, not on its norm. The potential V* improved the value in every linear control problem and made the greedy policy worse in about half (54% [40%, 68%]). Equation (2) predicts the flips for linear critics. It requires Q*, so it explains and does not prescribe.

**Limitations.**
- *Scale.* Random MDPs with 30 states, and gridworlds of at most 144 states with a small MLP. No benchmark with sampled data, exploration or a replay buffer.
- *Algorithms.* TD(0) for evaluation and fitted Q-iteration with exact or full-batch fits for control. Equation (1) describes a fixed point. In control with a weighting that is not on-policy, a fixed point need not exist; it did in all 550 runs.
- *Novelty of the identity.* The fixed point is that of Lo et al. (2024) and the bound that of Tsitsiklis and Van Roy (1997). The paper's contribution is the reading and the tests.
- *Predictors need the solution.* Every predictor uses Q* or V. They are instruments for analysis.
- *Neural critics.* For MLP critics neither the per-state criterion nor the size of the harm is predicted, and the ranking of suboptimality did not replicate. The ranking of value error did, with wide variation across environments (0.22–0.94). It rests on two families of potential, and the predictor misses the harm of a smooth random potential (Table 5).
- *Implementation.* The runs of Section 6.3 use a PyTorch port of the numpy code of Section 6.2. On the seed used to check it the two agree to within 0.004 in value error, 0.014 in suboptimality and 0.04 in per-state agreement for every potential, and are not bit-identical.

## References

Adamczyk, J., Makarenko, V., Tiomkin, S., and Kulkarni, R. V. (2025). Bootstrapped reward shaping. arXiv:2501.00989.

Bordelon, B., Masset, P., Kuo, H., and Pehlevan, C. (2023). Loss dynamics of temporal difference reinforcement learning. NeurIPS. arXiv:2307.04841.

Cheng, C.-A., Kolobov, A., and Swaminathan, A. (2021). Heuristic-guided reinforcement learning. NeurIPS.

Forbes, G. C., Gupta, N., Villalobos-Arias, L., Potts, C. M., Jhala, A., and Roberts, D. L. (2024). Potential-based reward shaping for intrinsic motivation. AAMAS.

Harutyunyan, A., Devlin, S., Vrancx, P., and Nowé, A. (2015). Expressing arbitrary reward functions as potential-based advice. AAAI.

Hounwanou, Eze, Gaba, et al. (2026). Policy-invariant reward shaping from LLM feedback: a framework for hybrid RL agents. arXiv:2608.18008.

Khabibullaev and Dandekar (2026). Policy invariance is not learning invariance: potential-based reward shaping for navigation with a limited view. arXiv:2611.30492.

Lo, C., Roice, K., Panahi, P. M., Jordan, S. M., White, A., Mihucz, G., Aminmansour, F., and White, M. (2024). Goal-space planning with subgoal models. Journal of Machine Learning Research, 25(330):1–57.

Müller, H. and Kudenko, D. (2025). Improving the effectiveness of potential-based reward shaping in reinforcement learning. arXiv:2502.01307.

Ng, A. Y., Harada, D., and Russell, S. (1999). Policy invariance under reward transformations: theory and application to reward shaping. ICML.

Tsitsiklis, J. N. and Van Roy, B. (1997). An analysis of temporal-difference learning with function approximation. IEEE Transactions on Automatic Control, 42(5):674–690.

Wiewiora, E. (2003). Potential-based shaping and Q-value initialization are equivalent. Journal of Artificial Intelligence Research, 19:205–208.

## Appendix A Derivations

**Equation (1) from the weight form.** The TD fixed point of the shaped problem solves \(A w' = b + F^\top D(\gamma P - I)\Phi\) with \(A = F^\top D(I - \gamma P)F\) and \(b = F^\top D r\). So \(w' = w_{\text{TD}} + A^{-1}F^\top D(\gamma P - I)\Phi\), which is the expression of Lo et al. (2024) in matrix form. Multiplying by F and using \(F A^{-1} F^\top D = (I - \gamma\Pi P)^{-1}\Pi\) (shown below),

\[
Fw' + \Phi = Fw_{\text{TD}} + \Phi - (I - \gamma\Pi P)^{-1}\Pi(I - \gamma P)\Phi = Fw_{\text{TD}} + (I - \gamma\Pi P)^{-1}(I - \Pi)\Phi ,
\]

where the last step uses \(\Pi(I - \gamma P) = (I - \gamma\Pi P) - (I - \Pi)\). Subtracting Q and using the unshaped error \(Fw_{\text{TD}} - Q = -(I - \gamma\Pi P)^{-1}(I - \Pi)Q\) gives (1).

**The identity \(F A^{-1} F^\top D = (I - \gamma\Pi P)^{-1}\Pi\).** For any vector y, let \(u = A^{-1}F^\top D y\). Then \(F^\top D(I - \gamma P)Fu = F^\top D y\). Multiplying by \(F(F^\top D F)^{-1}\) gives \(\Pi(I - \gamma P)Fu = \Pi y\), and since ΠFu = Fu, \((I - \gamma\Pi P)Fu = \Pi y\).

**The shaped operator passes through the maximum.** \((T^\ast_\Phi v)(s, a) = \mathbb E[r + \gamma\Phi(s') - \Phi(s) + \gamma\max_{a'} v(s', a')] = \mathbb E[r + \gamma\max_{a'}(v(s', a') + \Phi(s'))] - \Phi(s)\), so \(T^\ast_\Phi v = T^\ast(v + \Phi) - \Phi\).

**The lower bound in control.** If \(z = \Pi T^\ast z + (I - \Pi)\Phi\), then \(z - Q^\ast = \Pi(T^\ast z - Q^\ast) + (I - \Pi)(\Phi - Q^\ast)\), using \(Q^\ast = \Pi Q^\ast + (I - \Pi)Q^\ast\). The two terms are D-orthogonal, so \(\|z - Q^\ast\|_D \ge \|(I - \Pi)(\Phi - Q^\ast)\|_D\).

## Appendix B Pre-registered tests and outcomes

| test | statement and threshold | outcome | result |
|---|---|---|---|
| K1 | Pearson(measured, predicted error) ≥ 0.95; median relative deviation ≤ 10% | 1.0000; 0.08% | pass |
| K2 | median within-MDP Spearman(residual, value error) ≥ 0.9 | 1.000 (minimum 0.82; exactly 1 in 38 of 50 MDPs) | pass |
| K3 | median per-seed Spearman ≥ 0.7; V* + checkerboard worse, and V* better, than no shaping in ≥ 80% of seeds | 0.80; 10/10; 10/10 | pass |
| K5 | predicted action matches in ≥ 80% of states and beats invariance by ≥ 10 points | 87.6% against 63.8% | pass |
| K6 | median within-MDP Spearman(predicted, actual suboptimality) ≥ 0.5 | 0.71 | pass |
| K7 | neural criterion beats invariance by ≥ 5 points | 76.1% against 75.6% | fail |
| K8 | median within-seed Spearman(predicted, actual suboptimality) ≥ 0.5 | 0.53 | pass |
| K9 | in-loop criterion beats invariance by ≥ 3 points against an ensemble | 84.5% against 85.1% | fail |
| K10 | within-seed Spearman ≥ 0.6 and predicted/actual mean suboptimality in [0.5, 2] | 0.65; 0.19 | fail |
| K11 | fresh seeds: Spearman(predictor error norm, value error) ≥ 0.7 pooled and ≥ 0.6 median within seed | 0.72; 0.67 | pass |
| K12 | fresh seeds: median within-seed Spearman(predicted, actual suboptimality) ≥ 0.6 | 0.53 | fail |

There is no K4. Verdicts by study: pilot (K1–K3) supported; linear flip criterion (K5–K6) supported; neural criterion against a single network (K7–K8) inconclusive; against an ensemble (K9–K10) killed; rankings on fresh environments (K11–K12) inconclusive.

## Appendix C Sources of the numbers

| section | script | results |
|---|---|---|
| 4.1–4.3 | `code/r28_shaping.py` | `results/linear.csv`, `control.csv`, `deep.csv`, `verdict.txt` |
| 5 | `code/followup_flip.py` | `results/flip.csv`, `flip_verdict.txt` |
| 6.1 | `code/followup_deepflip.py` | `results/deepflip.csv`, `deepflip_verdict.txt` |
| 6.2 | `code/followup_ensflip.py` | `results/ensflip.csv`, `ensflip_verdict.txt` |
| 6.3 | `code/followup_valuerank.py` | `results/valuerank.csv`, `valuerank_verdict.txt` |
| all intervals | `code/uncertainty.py` | `results/uncertainty.txt` |

The pre-registrations, with dates and the disclosed design probes, are in `README.md`. Sections 6.1–6.2 ran on a laptop CPU. Section 6.3 trains the 200 networks of a seed as one batch on an RTX 3080, about three minutes per seed.
