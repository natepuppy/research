# Weight Decay Is a Value Prior, and the Optimiser Chooses Which

*RLC-length draft; every number is from this folder's results.*

## Abstract

Weight decay is now standard in value-based deep RL. BBF, SimBa and BRO use AdamW, and PQN needs an L2 penalty to converge without a target network. It is described as a regulariser for stability or plasticity. We show that for any parameter private to one state–action pair, decay is a prior on that pair's value, and that the prior depends on how the penalty enters the optimiser.

Coupled L2 (SGD, or Adam with the penalty in the loss) has equilibrium \(q = p\bar y/(p+\lambda)\). It shrinks values in proportion to how rarely they are sampled, which is a per-state discount \(\gamma p_s/(p_s+\lambda)\) that compounds along paths. Decoupled AdamW has equilibrium \(\mathbb{E}[g]/\sqrt{\mathbb{E}[g^2]} = \mathrm{wd}\cdot q\). That shrinks values in proportion to the noise of their targets, \(b \approx \mathrm{wd}\, q\, \sigma/\sqrt{Bp}\), with no bias at all when targets are deterministic and no dependence on the learning rate.

In a pre-registered tabular study (1,728 learners), the closed forms predict the learned values with \(r = 1.0000\) (coupled L2, median error 0.03%) and \(r = 0.9997\) (AdamW bias). They predict the greedy choice in 205 of 205 cells. Weight decay makes the agent choose the worse arm in 41 of 216 cells: always the rare arm's cells under L2, always the noisy arm's cells under AdamW. Switching Adam to AdamW therefore exchanges a novelty-averse prior for a risk-averse one. On k-sparse features, the same equilibrium law solved in mean field predicts the AdamW bias as parameters become shared (r = 0.981, slope 1.02, 240 runs). The prior shrinks 2–3× from tabular to 16-of-32 shared features, and a dense MLP shows almost none. The pilot verdict is **supported**. The follow-up verdict is recorded as inconclusive, because its monotonicity test tied its threshold exactly. In learned networks (dense, or a per-state embedding table feeding a shared MLP), a paired measurement finds the AdamW noise prior at the tabular law's shape but about one tenth of its size (r ≥ 0.997, ratio 0.10–0.12). An embedding table does not enlarge it, so the second follow-up is also recorded as inconclusive. A third pre-registered follow-up derives the attenuation. It contracts AdamW's per-parameter equilibrium with the network Jacobian, which scales the effective decay by \(\alpha \approx (L+1)/\lVert J_n\rVert_1\), so the prior shrinks as width spreads a value over more parameters. On 8 unseen configurations this predicts the size on average (ratio 0.93) and orders the attenuation (Spearman 0.74), with no fitted constant. It misses the pre-registered correlation threshold (0.864 vs 0.9) and a learning-rate effect, so it is recorded as inconclusive.

## 1 Introduction

A penalty on parameters is a prior on the function they compute. For a value function, that prior acts on decisions. The prior is rarely stated, because "weight decay" is treated as one thing. It is two:

- **Coupled L2** adds \(\lambda w\) to the gradient.
- **Decoupled** decay (Loshchilov & Hutter 2019) subtracts \(\eta\,\mathrm{wd}\,w\) after Adam has normalised the gradient.

Under SGD the two coincide. Under Adam they do not, and the difference is the normaliser \(\sqrt{v}\): it measures the noise in the gradient, so decoupled decay competes with a pull whose size is set by signal-to-noise rather than by signal.

Amit, Meir and Ciosek (2020) showed that L2 regularisation is equivalent to a smaller discount when features are orthonormal. We give the per-state, visitation-weighted form of that statement, its decoupled counterpart, and the policies each induces.

**Contributions.**
1. Equilibrium laws for coupled and decoupled decay on a private parameter, including the batch term.
2. Their fixed points as biased Bellman operators, computed from the data with no fitted constant.
3. A pre-registered tabular test with a double dissociation: rarity against noise, and depth against no depth.
4. A shared-parameter check that bounds where the AdamW law applies.

## 2 The two priors

Take a parameter \(q\) used by one pair \((s,a)\). A minibatch of \(B\) samples hits it with probability \(p\) per sample, and the TD target has mean \(\bar y\) and standard deviation \(\sigma\) (with a fixed target network). The batch-mean squared-TD gradient \(g\) has \(\mathbb{E}[g] = -p\,b\) and \(\mathbb{E}[g^2] = \bigl(p(\sigma^2+b^2) - p^2 b^2\bigr)/B + p^2 b^2\), where \(b = \bar y - q\).

**Coupled L2.** The equilibrium is \(\mathbb{E}[g] + \lambda q = 0\), so \(q = p\bar y/(p+\lambda)\). Adam does not change this, because its stationary point is still \(\mathbb{E}[g_{\text{total}}] = 0\). Along a deterministic path every state applies its own factor, giving an effective discount \(\gamma\, p_s/(p_s+\lambda)\) per state.

**AdamW.** Adam's step is \(m/\sqrt{v} \approx \mathbb{E}[g]/\sqrt{\mathbb{E}[g^2]}\), so the equilibrium solves \(\mathbb{E}[g]/\sqrt{\mathbb{E}[g^2]} = \mathrm{wd}\cdot q\). The learning rate cancels.

- For \(b \ll \sigma\), \(b \approx \mathrm{wd}\, q\, \sigma/\sqrt{Bp}\).
- For \(\sigma = 0\) the left side is a constant \(c = \sqrt{Bp/(1+(B-1)p)}\), and the bias is zero as long as \(\mathrm{wd}\cdot q < c\). Above that the value is capped at \(c/\mathrm{wd}\).

Along a deterministic path only the noisy edges are taxed; nothing compounds.

**Prediction for a dataset.** Iterate the biased operator with each pair's empirical \(p\), \(\bar y\) and \(\sigma\) (`predict_Q`).

## 3 Pre-registered study

**Design.** A fork. From \(s_0\), `Safe` and `Risky` each enter a corridor of \(D \in \{0, 3\}\) states, ending in reward 1 (Safe) or \(\mu_R + \sigma\,\mathcal{N}(0,1)\) (Risky), with \(\mu_R \in \{1.1, 1.3\}\) and \(\sigma \in \{0, 0.5, 1\}\). A share \(\rho \in \{0.5, 0.1\}\) of the 4,000-transition dataset's episodes take Risky. Learning is tabular Q with uniform replay, batch 32, \(\gamma = 0.99\), and a hard target every 1,000 updates, for 60,000 updates. The optimisers are SGD+L2 and Adam+L2 (\(\lambda \in \{10^{-3}, 10^{-2}, 3\cdot10^{-2}\}\)) and AdamW (\(\mathrm{wd} \in \{0.03, 0.1, 0.3\}\)), with 8 seeds.

- **K1:** coupled-L2 values, \(r \ge 0.95\) and median relative error ≤ 5%.
- **K2:** AdamW bias, \(r \ge 0.90\), and ≤ 2% bias without noise.
- **K3:** the greedy sign matches the predicted margin in ≥ 85% of decisive cells.

**Results.**

| test | measured | pass |
|---|---|---|
| K1 | \(r = 1.0000\), median error 0.03% (144 cells) | ✓ |
| K2 | \(r = 0.9997\); max bias without noise 0.31% (24 cells) | ✓ |
| K3 | 205/205 | ✓ |

**The dissociation.** Mean relative bias of \(Q(s_0, \text{Risky})\):

| | coupled L2 | AdamW |
|---|---|---|
| \(\sigma\) = 0 / 0.5 / 1 | 0.262 / 0.259 / 0.269 | 0.000 / 0.041 / 0.090 |
| \(\rho\) = 0.5 / 0.1 | 0.161 / 0.365 | 0.030 / 0.058 |
| \(D\) = 0 / 3 | 0.073 / 0.454 | 0.032 / 0.056 |

**Wrong policies.** The true values always favour Risky, but the greedy action is Safe in 41 of 216 cells.
- Under coupled L2 (18 SGD and 18 Adam cells, identical sets), every flip is at \(\rho = 0.1\), at every \(\sigma\) including zero.
- Under AdamW (5 cells), every flip has \(\sigma > 0\), all at wd = 0.3, including a cell where Risky is taken half the time. A noisy arm loses to a deterministic one with a 10% lower mean.

## 4 Shared parameters

On the \(D = 3\), \(\rho = 0.5\), \(\mu_R = 1.1\) fork, a one-hidden-layer ReLU network (64 units, one-hot input) behaves differently from the per-parameter law, in both directions:

- **AdamW** at wd ≤ 0.3 is unbiased without noise, and its dependence on \(\sigma\) matches the unregularised network (Q_R = 1.036–1.051 against 1.051 at \(\sigma = 1\), true 1.067, seed std 0.03). The tabular law predicts a bias of about 0.09, which this check would have detected.
- **Coupled L2** shrinks Q_R by 9% and 22% at \(\lambda\) = 0.01 and 0.03 while barely moving Q_S, and flips the policy at a visitation share where the per-parameter law predicts no flip.

Our working hypothesis is that the network carries values on shared parameters, which are sampled with probability near 1 and see averaged noise. That makes the AdamW tax small, while coupled L2 penalises whatever the shared parameters cannot express, which here is the gap between arms.

### 4.1 Interpolating with k-sparse features (pre-registered follow-up)

Each state–action pair activates k of 32 random features. We predict the AdamW bias by solving the per-parameter equilibrium E[g]/√E[g²] = −wd·w in mean field, using only per-pair target statistics; Adam's dynamics are never simulated. We swept k ∈ {1, 2, 4, 8, 16}, ρ ∈ {0.1, 0.5}, wd ∈ {0.1, 0.3} and σ ∈ {0, 1}, with 6 seeds (240 runs).

- **K9 (passed).** Measured against predicted bias of Q(s₀, Risky): Pearson 0.981, slope 1.02.
- **K10 (tie at threshold).** The noise-induced bias falls with k: median within-cell Spearman −0.80, against a pre-registered threshold of ≤ −0.8. Floating-point evaluation gave −0.7999…, and the recorded verdict is INCONCLUSIVE.

| k | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| measured (ρ = 0.1, wd = 0.3) | 0.288 | 0.190 | 0.155 | 0.116 | 0.127 |
| predicted | 0.288 | 0.187 | 0.148 | 0.109 | 0.081 |

The prior shrinks 2–3× from tabular to 16-of-32 shared features, and the equilibrium law tracks it. Its one systematic error is under-prediction at k ≥ 8, by up to 0.05, plausibly because E[m/√v] ≠ E[m]/√E[v] when per-parameter signal is weak. The dense-MLP null above is the far end of this curve. Learned routing of values onto shared parameters is a second effect, not tested here.

### 4.2 Learned networks with a per-state embedding table (pre-registered follow-up)

We asked whether a learned table of per-state embeddings, whose rows are private to a state, restores the prior in a learned network. The setup is K4's fork and settings, with three arms:
- K4's dense MLP;
- an embedding table E[s] ∈ ℝ⁸ or ℝ¹⁶ → Linear → 64 ReLU → 2 outputs;
- the tabular closed form on the same datasets.

The grid is σ ∈ {0, 1}, ρ ∈ {0.5, 0.1}, wd ∈ {0, 0.1, 0.3}, with 8 seeds (288 learners). Dataset, initialisation and minibatches are shared across wd, so the bias Q_R(wd = 0) − Q_R(wd) is paired.

- **K11 (failed, 0/8 cells).** The embedding arms' noise-induced bias does not exceed the dense arm's by the pre-registered 0.02; the gap is 0.000–0.003. K4's first layer on one-hot input is itself a per-state embedding, and the arms behave alike.
- **K12 (passed, 3/3 arms).** The noise-induced bias is proportional to the tabular law's across (ρ, wd): Pearson 0.997–0.998, through-origin ratio 0.102 (dense), 0.116 (e = 8), 0.110 (e = 16). The band [0.03, 0.3] was set from a disclosed one-seed probe.

| ρ, wd | 0.5, 0.1 | 0.5, 0.3 | 0.1, 0.1 | 0.1, 0.3 |
|---|---|---|---|---|
| tabular law | 0.051 | 0.146 | 0.102 | 0.266 |
| dense | 0.005 | 0.014 | 0.010 | 0.028 |
| embedding, e = 8 | 0.008 | 0.016 | 0.012 | 0.031 |

The σ = 0 bias is within ±0.001 in every arm. So K4's null was a matter of precision: its unpaired seed noise was 0.03. In a learned network the AdamW prior keeps its dependence on noise, rarity and decay strength, and is about 10× smaller. At this size it adds at most 2 of 16 wrong greedy choices. The attenuation factor is measured, not derived: a tangent-space version of the mean-field law was unreliable in the probe and was not used. Our working explanation is that shared parameters carry most of each value, so the decay acts on private parameters about 10× smaller than the value itself.

### 4.3 Where the attenuation comes from (pre-registered follow-up)

**The law.** AdamW's equilibrium holds for every parameter: \(\theta_j = -r_j/\mathrm{wd}\), with \(r_j = \mathbb{E}[g_j]/\sqrt{\mathbb{E}[g_j^2]}\). Contracting it with the Jacobian gives \(\sum_j J_{ij} r_j = -\mathrm{wd}\,(J\theta)_i\) for every data pair. For a ReLU network with biases, \(J\theta = (L+1)Q - b_{\text{out}}\).

In the fork only the last Risky pair \(n\) has noisy targets. If the other pairs fit, every parameter that \(n\) touches has the same normalised gradient, and pair \(n\)'s equation becomes the tabular law with \(\mathrm{wd}_{\text{eff}} = \alpha\,\mathrm{wd}\), where \(\alpha = (J\theta)_n/(Q_n \lVert J_n\rVert_1) \approx (L+1)/\lVert J_n\rVert_1\). For one-hot features \(\alpha = 1\).

The intuition is that Adam moves every parameter by about the same step. A value spread over many parameters therefore needs only a small error to balance the decay. We measure \(\alpha\) on the noise-free (\(\sigma = 0\)) network with the same configuration, seed and decay. A one-seed probe chose this predictor and the thresholds.

**Test.** Eight configurations not used before: \(H \in \{16, \dots, 256\}\), one or two hidden layers, \(\mathrm{lr} \in \{5\cdot10^{-4}, 10^{-3}, 2\cdot10^{-3}\}\), \(D \in \{1, 3, 5\}\), \(\rho \in \{0.1, \dots, 0.5\}\). The grid is \(\sigma \in \{0, 1\}\) × wd ∈ {0, 0.1, 0.3} × 6 fresh seeds, 288 learners, with paired measurement.

- **K13 (failed).** Pearson(predicted, measured NIB) over 16 cells is 0.864, against a threshold of 0.9. The through-origin ratio of measured to predicted is 0.93, inside [0.6, 1.5].
- **K14 (passed).** \(\alpha\) orders the measured attenuation across the 8 configurations: Spearman 0.74, threshold 0.7.

| config | H16 | H32, D = 5 | H64, D = 1 | H64, lr 2e-3 | H32, 2 layers | H128, lr 5e-4 | H128, 2 layers | H256 |
|---|---|---|---|---|---|---|---|---|
| measured attenuation | 0.151 | 0.127 | 0.103 | 0.163 | 0.057 | 0.056 | 0.061 | 0.011 |
| predicted \(\alpha\) | 0.138 | 0.102 | 0.077 | 0.083 | 0.080 | 0.055 | 0.041 | 0.046 |

**Reading.**
- The law halves the error of a constant 0.1 factor: RMSE 0.0061 against 0.0103, and Pearson 0.86 against 0.56.
- It accounts for the attenuation's dependence on width and depth.
- It has no learning rate in it, yet the attenuation grows with the learning rate: 2× \(\alpha\) at lr \(2\cdot10^{-3}\), as also seen in the probe.
- It over-predicts at \(H = 256\), where the measured prior is indistinguishable from zero.

So the attenuation is partly derived rather than merely fitted. It also implies that at production widths the AdamW noise prior on shared-torso values is small, and that the prior matters where values sit on parameters private to a pair.

## 5 Discussion

**Scope.** The laws are exact for parameters private to a state–action pair: per-action output heads, embedding tables, tile and sparse codes, linear RL on one-hot or near-orthogonal features. In dense networks the coupled-L2 effect persists in a different form, and the AdamW effect fades. §4.1 shows the AdamW effect decays smoothly and predictably between the two. §4.2 shows that in learned networks it keeps the law's shape at about a tenth of its size, with or without an embedding table, and §4.3 traces that factor to \((L+1)/\lVert J_n\rVert_1\), which shrinks with width.

**Relation to prior work.**
- Amit et al. (2020) cover coupled L2 globally.
- Manek & Kolter (2022) show regularisation can harm off-policy TD.
- Lyle et al. (2024) and NaP (2024) study decay as a plasticity and learning-rate mechanism; SimbaV2 (2025) replaces it with projection.
- R16 in this series showed a risk preference that comes from the loss (Huber). Here the risk preference comes from the optimiser.

**Practice.** If an agent's private parameters carry its values, the choice between Adam+L2 and AdamW is a choice between averseness to novelty and averseness to risk. The decay strength sets its size: \(\lambda/p\) and \(\mathrm{wd}\,\sigma/\sqrt{p}\) respectively.

## References

Amit, Meir & Ciosek 2020 (2007.02040); Loshchilov & Hutter 2019 (AdamW); Gallici et al. 2025, PQN (2407.04811); Schwarzer et al. 2023, BBF; Lee et al. 2025, SimbaV2 (2502.15280); Nauman et al. 2024, BRO; Lyle et al. 2024 (2402.18762); Lyle et al. 2024, NaP (2407.01800); Manek & Kolter 2022.
