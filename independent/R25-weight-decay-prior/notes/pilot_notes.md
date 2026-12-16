# R25 pilot notes

Run: `code/r25_weight_decay.py`, 216 cells × 8 seeds = 1 728 vectorised tabular learners, 60 000 updates; then `--mlp`, 160 MLP learners, 40 000 updates. Both on CPU. Logs in `logs/`.

**Probe before the README** (scratch, not kept): a single tabular parameter with Bernoulli(p) sampling and N(1, σ²) targets, 64 replicates, 400 000 steps.
- SGD+L2 at λ = 0.01: q = 0.499 / 0.909 for p = 0.01 / 0.1, against p/(p+λ) = 0.500 / 0.909, flat in σ.
- AdamW at wd = 0.01: q = 0.9995 / 0.948 / 0.901 for σ = 0 / 0.5 / 1 at p = 0.01, against 1.000 / 0.952 / 0.909.
- Adam+L2 followed the SGD law to within 6 % at p = 0.01 with noise, and to within 0.2 % at p = 0.1.

## Verdict (pre-registered)

**SUPPORTED.**
- K1 (coupled-L2 law): Pearson r = 1.0000, median relative error 0.03 % over 144 cells.
- K2 (AdamW noise law): r(measured bias, predicted bias) = 0.9997 over 72 cells; the largest relative bias in σ = 0 cells below the cap is 0.31 %.
- K3: the greedy choice at s₀ has the predicted sign in 205/205 cells with |margin| > 0.02.

## What happened

- **A double dissociation.** Mean relative bias of Q(s₀, Risky):

  | factor | coupled L2 (SGD and Adam identical to 0.001) | AdamW |
  |---|---|---|
  | σ = 0 / 0.5 / 1 | 0.262 / 0.259 / 0.269 | 0.000 / 0.041 / 0.090 |
  | ρ = 0.5 / 0.1 (rarity) | 0.161 / 0.365 | 0.030 / 0.058 |
  | D = 0 / 3 (depth) | 0.073 / 0.454 | 0.032 / 0.056 |

  Coupled L2 is a prior against rare actions and long paths, as a per-state discount γ·p/(p+λ) that compounds along the corridor. AdamW is a prior against noise: zero bias without noise, independent of the learning rate, mildly dependent on rarity (through 1/√p), and not compounding along deterministic transitions.
- **The policy is wrong in 41/216 cells.** Truth always favours Risky.
  - Coupled L2 (18 + 18 cells): every flip is at ρ = 0.1 (the rare action), at every σ, including σ = 0.
  - AdamW (5 cells): every flip has σ > 0. All are at wd = 0.3, and one has ρ = 0.5 (a common action). Under AdamW a noisy action loses to a deterministic one with a 10 % lower mean.
- **Adam+L2 equals SGD+L2.** Coupled L2 enters the gradient, Adam's equilibrium is E[g] = 0, and the normaliser does not matter. Decoupled decay is what changes the prior. That is the practical content: switching Adam → AdamW (as BBF, SimBa and BRO did) silently replaces a novelty-averse prior with a risk-averse one.

## K4 (shared-parameter MLP, reported): the AdamW law does not transfer at these settings

One hidden layer, 64 ReLU units, one-hot input plus a constant, D = 3, ρ = 0.5, μ_R = 1.1, 8 seeds. True values are Q_S = 0.970 and Q_R = 1.067.

| config | σ = 0: Q_S / Q_R | σ = 1: Q_S / Q_R | σ = 2: Q_S / Q_R |
|---|---|---|---|
| no regularisation | 0.970 / 1.067 | 0.977 / 1.051 | 0.968 / 1.029 |
| AdamW 0.1 | 0.970 / 1.067 | 0.964 / 1.036 | 0.974 / 1.040 |
| AdamW 0.3 | 0.970 / 1.066 | 0.979 / 1.051 | 0.975 / 1.046 |
| SGD+L2 0.01 | 0.992 / 0.969 | 0.992 / 0.962 | 0.972 / 0.940 |
| SGD+L2 0.03 | 0.977 / 0.833 | 0.970 / 0.827 | 0.970 / 0.828 |

- **AdamW:** there is no bias at σ = 0, and the σ dependence is the same as with no regularisation. The decline with σ there is dataset noise in the empirical mean reward; seed std is 0.03 at σ = 1 and about 0.1 at σ = 2. The tabular law predicts about 9 % (≈ 0.09) at wd = 0.3, σ = 1, which this check would have seen. **In this dense network the noise prior is absent.**
  - The likely reason, a hypothesis not yet tested: the value can be carried by shared parameters (W₂, b₂, the constant input's W₁ row). Their effective sampling probability is ≈ 1, and their gradient noise is averaged over states, so the per-parameter bias wd·q·σ/√p is small. The network routes the value around the decayed per-state parameters.
- **Coupled L2:** shrinks Q_R by 9 % and 22 % and flips the greedy policy at λ ≥ 0.01, even at ρ = 0.5 where the tabular law predicts no flip. Q_S is barely moved. So in a network, coupled L2 erases the *difference* between the arms more than it shrinks values. This needs its own analysis (minimum-norm interpolation of the value table); it is not covered by the per-parameter law.

## Honest reading

The tabular laws are exact (r ≥ 0.9997, 205/205 policy predictions) and the dissociation is clean. Tabular here means linear on one-hot features, i.e. any parameter used by one (s, a).

The deep-RL claim "AdamW makes BBF risk-averse" is **not** supported by K4. The paper must not make it from this pilot. The defensible claim at this stage is:
1. For parameters private to an (s, a), weight decay is a prior whose content depends on the optimiser: rarity for coupled L2, noise for AdamW. The latter is the setting of per-action output heads, tile/sparse codes, and embedding tables.
2. In a dense MLP the AdamW prior largely disappears, while coupled L2 becomes a gap-eraser. That transfer pattern is itself a finding, but it needs a mechanism and more seeds.

## For the paper version

1. **Interpolate between one-hot and dense:** sparse random features with k active units out of n. Predict the AdamW bias from each parameter's effective p and σ (averaged over the states that use it), and test it as sparsity varies.
2. **The per-action output head:** DQN-style shared torso, per-action linear head, with one action rare and noisy. The head is the parameter set the law covers.
3. **MinAtar:** BBF-style AdamW (0.1) vs Adam+L2 at matched shrinkage, with a sticky-action noise manipulation. Measure the learned Q of noisy vs deterministic actions against Monte Carlo returns. About 20 GPU-hours.
4. **Mechanism for coupled L2 in the MLP** (gap erasure), via the minimum-norm solution of the value table.

## Odds

The tabular result is crisp, new as far as the three literature scans could find (Amit et al. 2020 cover only the global coupled-L2 equivalence), and about an optimiser choice nearly every recent value-based agent made without comment. As it stands it is a clean "here is a law and its policy consequence" paper with a caveat on transfer. 20–30 % standalone. 40 %+ if item 1 or 2 shows the AdamW prior returning in a predicted way as features become sparse; that would turn K4's null into the paper's second law.

## Follow-up 1 result (7 Dec 2026): the AdamW prior on k-sparse features

**Recorded verdict: INCONCLUSIVE** (`results/sparse_verdict.txt`).
- **K9 passed.** The mean-field AdamW law predicts the bias of Q(s₀, Risky) with Pearson 0.981 and slope 1.02 over 240 runs. The prediction uses no Adam dynamics: only the per-parameter equilibrium E[g]/√E[g²] = −wd·w, solved from per-pair target statistics.
- **K10 tied exactly at its threshold.** The per-cell Spearmans were −0.70, −1.00, −0.40 and −0.90. The median is −0.80 in exact arithmetic, which meets "≤ −0.8", but −0.7999999999999998 in floating point, so the script recorded False. I did not overrule the recorded verdict after the fact.

Noise-induced bias (σ = 1 minus σ = 0), measured | predicted, for k = 1, 2, 4, 8, 16:

| cell | measured | predicted |
|---|---|---|
| ρ = 0.1, wd = 0.3 | 0.288, 0.190, 0.155, 0.116, 0.127 | 0.288, 0.187, 0.148, 0.109, 0.081 |
| ρ = 0.5, wd = 0.3 | 0.149, 0.087, 0.073, 0.065, 0.046 | 0.144, 0.089, 0.072, 0.057, 0.043 |
| ρ = 0.1, wd = 0.1 | 0.110, 0.068, 0.059, 0.040, 0.068 | 0.112, 0.068, 0.053, 0.019, 0.034 |
| ρ = 0.5, wd = 0.1 | 0.054, 0.022, 0.022, 0.029, 0.020 | 0.049, 0.028, 0.021, 0.007, 0.010 |

**Reading.**
- The law is quantitatively right across sharing levels: tabular (k = 1) to 16-of-32 shared features.
- The effect falls 2–3× as features densify, which is the predicted direction and explains K4's null in a dense network.
- The mean-field form under-predicts at k ≥ 8, by up to 0.05 absolute. This was seen in the design probe and is plausibly Adam's E[m/√v] ≠ E[m]/√E[v] when the per-parameter signal is weak.
- K10 failed to be clean only in the wd = 0.1 cells, where the effect at k ≥ 4 is 0.02–0.07 and seed noise reorders adjacent k.

**What this changes.** The scope claim in the README ("private parameters only") can be replaced by a quantitative one: the AdamW prior has the size the per-parameter equilibrium gives, and that size falls predictably as parameters are shared. K4's dense-MLP null is the far end of this curve. A learned torso can additionally route values onto shared parameters, which this follow-up does not test.

**Odds revision.** 30–35 % (from 20–30 %). The law now survives sharing quantitatively. It is not 40 %+ because K10 is a tie and the learned-torso case is still a null.

## Follow-up 2 result (7 Dec 2026): learned networks with a per-state embedding table

**Recorded verdict: INCONCLUSIVE** (`results/embed_verdict.txt`). K11 failed (0/8) and K12 passed (3/3). There were 288 learners: 3 arms × σ ∈ {0, 1} × ρ ∈ {0.5, 0.1} × wd ∈ {0, 0.1, 0.3} × 8 seeds, on K4's fork and settings. The bias is paired: wd = 0 vs wd > 0 with the same dataset, initialisation and minibatches.

Noise-induced bias of Q(s₀, Risky) (bias at σ = 1 minus at σ = 0; seed s.e. 0.002–0.005):

| cell | tabular law | dense (K4) | emb8 | emb16 |
|---|---|---|---|---|
| ρ = 0.5, wd = 0.1 | 0.051 | 0.005 | 0.008 | 0.008 |
| ρ = 0.5, wd = 0.3 | 0.146 | 0.014 | 0.016 | 0.017 |
| ρ = 0.1, wd = 0.1 | 0.102 | 0.010 | 0.012 | 0.011 |
| ρ = 0.1, wd = 0.3 | 0.266 | 0.028 | 0.031 | 0.029 |
| ratio to tabular (through origin) | 1 | 0.102 | 0.116 | 0.110 |
| Pearson with tabular (4 cells) | | 0.997 | 0.997 | 0.998 |

At σ = 0 every arm's bias is within ±0.001.

- **K11 (the embedding hypothesis) failed.** The embedding arms exceed the dense arm by 0.000–0.003, never by the pre-registered 0.02. With hindsight this is not surprising. K4's first layer on one-hot input already is a 64-wide per-state embedding, so all three arms have private per-state rows feeding shared layers, and they behave alike.
- **K12 passed.** In every network arm the noise-induced bias is the tabular law scaled by about 0.1. It tracks wd (≈ 2.7× from 0.1 to 0.3, tabular 2.6–2.9×) and rarity (ρ = 0.1 vs 0.5: 2.06× dense, tabular 1.99× at wd = 0.1). So both the noise dependence and the 1/√p dependence survive in the learned network, attenuated 9–10×. The ratio band was set from a disclosed one-seed probe.
- **K4 was a precision null, not an absence.** K4's unpaired comparison had seed std 0.03 and could not see a 0.01–0.03 effect. With pairing the largest cell is about 9 standard errors from zero (0.028 ± 0.003).
- **Policy.** Decay adds at most 2/16 extra wrong greedy choices at σ = 1, and none at σ = 0. Most σ = 1 flips (4–5/16) are already present at wd = 0, from dataset noise in the empirical mean reward. At these settings the attenuated prior is too small to drive the policy.
- **The tangent-space mean-field prediction** (the follow-up-1 law on the network linearised at its wd = 0 solution) was unreliable in the probe (nonzero at σ = 0) and was not used. So there is still no first-principles derivation of the ≈ 0.1 attenuation factor. A plausible mechanism: the noisy pair (the last Risky corridor state) is served mostly by shared parameters, the shared head and hidden layer, while its private row carries only the residual difference. The AdamW tax wd·θ·σ/√(Bp) therefore acts on a parameter about 10× smaller than the value.

**What this changes.** The claim "the AdamW prior disappears in a dense network" (K4) is wrong as stated. It persists with the tabular law's shape (noise × rarity) at about one tenth of its size, in dense and embedding networks alike. An embedding table does not restore the full private-parameter prior. The per-parameter law is exact for linear/sparse features (pilot, follow-up 1). For learned torsos it predicts the dependence correctly but not the scale.

**Odds revision.** 30–35 %, unchanged. In favour: a clean, pre-registered "law shape survives in learned networks" result (r ≥ 0.997 in 3/3 arms) replaces a null. Against: the hypothesised embedding route failed, the attenuation factor is fitted rather than derived, and at ~10 % of tabular the effect does not move the policy here. 40 %+ still needs the factor derived, or a per-action-head / MinAtar setting where it moves decisions.

## Follow-up 3 result (8 Dec 2026): predicting the attenuation in learned networks

**Recorded verdict: INCONCLUSIVE** (`results/atten_verdict.txt`). K13 failed on Pearson (0.864 against ≥ 0.9; its ratio, 0.927, was inside [0.6, 1.5]). K14 passed (Spearman 0.738 against ≥ 0.7). There were 288 learners: 8 new configs × σ ∈ {0, 1} × wd ∈ {0, 0.1, 0.3} × fresh seeds 100–105, with paired measurement.

**Law (pre-registered).** The AdamW per-parameter equilibrium is contracted with the Jacobian, and only one pair (the last Risky state) is noisy. For that pair this gives the tabular law with wd_eff = α·wd, where α = (Jθ)_n / (Q_n‖J_n‖₁) ≈ (L+1)/‖J_n‖₁. α is measured on the noise-free (σ = 0) network with the same config, seed and wd. No constant is fitted.

| config | tabular NIB (wd = 0.3) | measured NIB (wd = 0.3) | law | measured attenuation | predicted α |
|---|---|---|---|---|---|
| H16 | 0.289 | 0.045 | 0.048 | 0.151 | 0.138 |
| H32, D = 5, ρ = 0.2 | 0.248 | 0.032 | 0.030 | 0.127 | 0.102 |
| H64, D = 1 | 0.225 | 0.023 | 0.020 | 0.103 | 0.077 |
| H64, lr 2e-3, ρ = 0.3 | 0.176 | 0.027 | 0.016 | 0.163 | 0.083 |
| H32, 2 layers | 0.289 | 0.018 | 0.028 | 0.057 | 0.080 |
| H128, lr 5e-4 | 0.289 | 0.016 | 0.019 | 0.056 | 0.055 |
| H128, 2 layers, ρ = 0.5 | 0.142 | 0.008 | 0.006 | 0.061 | 0.041 |
| H256 | 0.289 | 0.004 (s.e. 0.012) | 0.015 | 0.011 | 0.046 |

Measured attenuation is the through-origin ratio of measured to tabular NIB over the config's two wd cells. At σ = 0 every bias is within 0.003.

**Reading.**
- **The law gets the size right on average.** Over the 16 cells the ratio of measured to predicted is 0.93. The OLS slope is 0.88.
- **It explains part of what the constant factor misses.** Its RMSE is 0.0061, against 0.0103 for follow-up 2's constant 0.102 × tabular. Its Pearson is 0.86, against 0.56 for the constant.
- **It orders the configs** (K14, Spearman 0.74). The 14-fold range of measured attenuation (0.011 at H = 256 to 0.16) is tracked in direction by α, which ranges 0.04–0.14 across configs.
- **Width is the main lever.** Attenuation falls from 0.15 at H = 16 to about 0.1 at H = 64, 0.056 at H = 128 and about 0.01 at H = 256. The law predicts the fall, through ‖J_n‖₁ growing with width, but less steeply.
- **Where it fails.**
  - At H = 256 the measured NIB is indistinguishable from zero (s.e. 0.007–0.012), while the law predicts 0.006–0.015.
  - At lr 2e-3 the measured attenuation is twice α (0.163 against 0.083). The probe showed the same residual learning-rate effect (lr 3e-3: 0.127 against 0.094). The law has no learning rate in it, so this is a real omission, not seed noise. A likely candidate is Adam's E[m/√v] ≠ E[m]/√E[v] (follow-up 1's high-k under-prediction), or parameter jitter adding noise to the deterministic pairs.
- **K13's miss is mostly these two configs.** The probe ran one seed, and the threshold was set without knowing the lr effect would recur at a new lr.
- **Same-network α** (reported, not tested) does no better: Pearson 0.858, ratio 0.84.
- **Policy.** Decay adds at most 1 of 6 extra wrong greedy choices in any config. As in follow-up 2, the attenuated prior does not move the policy at these settings.

**What this changes.** The ≈ 0.1 factor is no longer a bare constant. To first order it is (L+1)/‖J_n‖₁: Adam takes roughly equal steps on every parameter, so a value spread over many parameters needs only a small error to balance the decay. That explains why the prior shrinks with width and depth. It also predicts the right size on average and the ordering across eight unseen configs without a fitted constant. It does not reach the pre-registered precision, and it misses a learning-rate effect, so it is a partial derivation, not a closed law. It also implies that at production widths (hundreds of units, several layers) the AdamW noise prior on shared-torso values is likely to be at most a few percent of the tabular law. The prior matters in practice only where values sit on parameters private to a pair (per-action heads, tables, sparse codes).

**Disclosures.**
- The law's form, the choice to measure α on the σ = 0 network, and both thresholds were chosen after a one-seed probe (seed 999, 8 configs), as stated in the pre-registration.
- A full 8-equation version was tried in the probe and dropped because it had no consistent solution.
- Because of external load (load average about 350), part 1 was restarted split into two processes, with identical seeds and code. Total wall-clock time was about 17 h against the planned ~45 min; the H128 two-layer config alone took 60 500 s.

**Odds revision.** 30–35 %, unchanged. In favour: a mechanism for the attenuation that sets its order of magnitude and ordering with no fitted constant, and beats the constant factor. Against: the pre-registered size test missed (0.864 against 0.9); there is an unexplained learning-rate effect; and the law itself says the prior vanishes at realistic widths (H = 256: ≈ 0). The paper's AdamW claim is therefore best scoped to private parameters, with this follow-up as the account of why shared torsos suppress it.
