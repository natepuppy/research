# R28 pilot notes

Run: `code/r28_shaping.py --linear --control --deep`.
- Part 1: 20 instances × 12 potentials, 100 000 sampled TD steps.
- Part 2: 50 MDPs × 11 potentials, linear fitted Q-iteration.
- Part 3: 6 potentials × 10 seeds, MLP fitted Q-iteration, plus the matched supervised fits.

All on CPU. Log: `logs/pilot.log`.

## Verdict (pre-registered)

**SUPPORTED.**
- K1: Pearson 1.0000, median relative deviation 0.08 %.
- K2: median within-MDP Spearman 1.000 over 50 MDPs; FQI converged in 100 % of runs.
- K3: median per-seed Spearman 0.80. V* + checkerboard was worse than no shaping in 10/10 seeds; V* was better in 10/10.

## What happened

- **The identity is exact in practice.** Median ‖z − V‖_D, measured against predicted:

  | potential | measured | predicted |
  |---|---|---|
  | none | 2.100 | 2.099 |
  | ΠV (representable) | 2.099 | 2.099 |
  | ½V | 1.050 | 1.050 |
  | V | 0.006 | 0.000 |
  | V + 0.25ξ / 0.5ξ / 1ξ / 2ξ | 0.152 / 0.302 / 0.601 / 1.206 | 0.151 / 0.301 / 0.603 / 1.206 |
  | ξ alone (0.25 → 2) | 2.099 → 2.363 | 2.100 → 2.364 |

  - A representable potential changes nothing (the known case).
  - Half the right potential halves the error.
  - The right potential removes it, even though V is not in the span.
  - For V + ηξ the error is linear in η and does not depend on V.
- **My pre-pilot claim 2 was wrong as stated.** "V + unrepresentable is worse than no shaping" holds only when ξ's amplified residual exceeds V's own. Here: worse in 0 % of instances at η ≤ 0.5, 10 % at η = 1, 35 % at η = 2. In the deep test V* is almost representable (supervised residual 0.0003), so any checkerboard makes it worse: 10/10 seeds. The README now states the correct condition and records the correction.
- **Linear control, value level.** The residual ranks the value error of z perfectly in every MDP. Shaped FQI is z ← ΠT*z + (I − Π)Φ, the same structure as evaluation.
- **Linear control, policy level: invariance fails, and its direction is not predictable from norms.**
  - The greedy action differs from the unshaped run in a median 37 % of states.
  - Suboptimality moves by > 0.1 in 92 % of (MDP, potential) pairs.
  - Spearman(residual, suboptimality) is only 0.21.
  - Φ = V* lowers the value error in 100 % of MDPs, yet leaves the greedy policy as good or better in only 46 %.

  The policy depends on the *action differences* of the error. With state-action features, Q* − V* = A*, and Π mixes the state and action parts, so a smaller error norm does not mean better-ordered actions. An action-centred residual did not predict it either (0.23 in the smoke probe).
- **Deep.** The ordering of the supervised residual (V* + ramp ≈ V* < none < Manhattan < checkerboard < V* + checkerboard) matches the shaped-FQI value error well (0.80 per seed). The checkerboard potentials also made the greedy policy suboptimal in 3/10 seeds each; the smooth potentials did so in none.

## Honest reading

- K1 and K2 test an identity in the setting where it is exact. Their value is showing that sampled TD sits at the identity's prediction to 0.1 %, and that FQI with T* behaves the same way. The novel content is the identity itself, its consequences, and K3: the neural-network analogue, where "representable" becomes "what this network fits well by regression".
- The deep gridworld is easy (unshaped value error 0.006). The effect sizes there are large in ratio (6× worse with V* + checkerboard) but small in absolute terms, and only the checkerboard arms change the policy. A harder environment is needed for a policy-level deep claim.
- The policy-level result is the honest limit of the law. Shaping under function approximation changes the greedy policy often, and the value-error law does not say whether for better or worse. That is a reason not to trust "policy-invariant" shaping under function approximation, not a predictive rule.

## For the paper version

1. **Policy-level predictor.** Derive the error in action differences, Δ(s, a, a′) = e(s, a) − e(s, a′) with e the closed-form error. Test whether the fraction of states where |Δ| exceeds the true action gap predicts the flip fraction. This is computable, and the right object for a flip criterion.
2. **A harder deep environment.** MinAtar or a procedurally generated maze with DQN. Potentials: a learned value from a different seed (close to V*), the same plus high-frequency noise, a smooth heuristic, and an LLM-style noisy score (V* + structured noise at several SNRs). Predict the ordering from the supervised residual.
3. **LLM shaping.** Process-reward potentials in RLVR, where the "features" are the policy network. Measure the supervised residual of (return − potential) on held-out prompts as the predictor of whether a PRM potential helps.

## Odds

- **Strengths:** a short exact law that corrects a theorem everyone cites, a striking corollary (the right potential is free even when unrepresentable), a clean deep analogue, and topical relevance to LLM-derived potentials.
- **Risks:** reviewers may call the identity obvious (it is a few lines); the deep environment is easy; the policy-level claim is negative.

25–30 % as is. 40 % with item 1, a validated flip criterion, which turns "invariance fails" into "here is when it fails".

## Follow-up 1 result (7 Dec 2026): the policy-level flip criterion

**SUPPORTED** (`results/flip_verdict.txt`, 50 fresh MDPs, seeds 5000+). The criterion linearises the error identity around Q*, e = (I − γΠP_{π*})⁻¹(I − Π)(Φ − Q*), and predicts the greedy action as argmax(Q* + e).
- **K5:** the predicted greedy action equals the shaped learner's in 87.6 % of states. On shaped runs that is 87.7 %, against 63.8 % for the invariance baseline (assume the action matches the unshaped run).
- **K6:** median within-MDP Spearman(predicted suboptimality, actual) = 0.71.
- **Reported:** Pearson(predicted, actual fraction of states flipped away from π*) = 0.86.

The pilot's negative ("norms don't predict the policy") is resolved. The policy is governed by the action differences of the same error, and the identity gives them. "Invariance fails" becomes "invariance fails at the states where e(s, a) − e(s, a*) exceeds the true gap, and those states can be computed". The pilot's honest limit, that the value law does not predict the policy, no longer applies to linear control.

**Odds revision.** 35–40 % (from 25–30 %). The deep, policy-level version (a harder environment) is the remaining gap.

## Follow-up 2 result (7 Dec 2026): the flip criterion for a neural critic

**INCONCLUSIVE** (`results/deepflip_verdict.txt`; 12 fresh gridworlds, seeds 6000–6011; 10 potentials). The environment is a 12 × 12 grid with traps, slip, terrain costs and γ = 0.9. The learner is an MLP trained by shaped FQI. Predictor (b), the neural Neumann series e = e₀ + Fit(γP_{π*}e) on the supervised residual e₀, predicts argmax(Q* + e). Run: `code/followup_deepflip.py --job SEED`, then `--summarize`. Logs: `logs/deepflip_*.log`.
- **K7 failed.** Predictor (b) agrees with the shaped learner's greedy action in 76.1 % of states on shaped runs. The invariance baseline agrees in 75.6 %, a margin of +0.5 points against a threshold of 5.
- **K8 passed, narrowly.** The median within-seed Spearman(predicted, actual suboptimality) is 0.527 (threshold 0.5). Per-seed values run from 0.18 to 0.76.
- **Reported:**
  - Predictor (a), the unamplified supervised residual, has agreement 76.7 % and Spearman 0.38.
  - On the 24 % of states where shaping changed the action, (b) predicts the new action in 35.7 % and (a) in 32.3 %. Invariance gets 0 there by construction; chance is about 33 % among the 3 other actions.
  - Pooled Spearman(predicted, actual fraction of states off π*): (a) 0.54, (b) 0.62.

Means over 12 seeds. "Changed" is the fraction of states whose greedy action differs from the unshaped learner's. "Replicate" is a second learner with the same potential and another initialisation.

| Φ | changed | off π* | agree (b) | agree (a) | agree invariance | agree replicate | suboptimality | predicted (b) |
|---|---|---|---|---|---|---|---|---|
| none | 0.00 | 0.13 | 0.82 | 0.85 | 1.00 | 0.83 | 0.021 | 0.007 |
| V* | 0.16 | 0.11 | 0.87 | 0.87 | 0.84 | 0.87 | 0.011 | 0.004 |
| distance | 0.16 | 0.12 | 0.84 | 0.86 | 0.84 | 0.85 | 0.006 | 0.005 |
| smooth | 0.17 | 0.13 | 0.84 | 0.84 | 0.83 | 0.83 | 0.020 | 0.006 |
| V* + 0.5 smooth | 0.17 | 0.10 | 0.85 | 0.87 | 0.83 | 0.86 | 0.008 | 0.005 |
| checkerboard | 0.44 | 0.44 | 0.55 | 0.54 | 0.56 | 0.51 | 0.308 | 0.054 |
| V* + 0.5 checkerboard | 0.24 | 0.22 | 0.75 | 0.76 | 0.76 | 0.69 | 0.078 | 0.018 |
| V* + 0.25 iid | 0.23 | 0.18 | 0.78 | 0.79 | 0.77 | 0.77 | 0.044 | 0.011 |
| V* + 0.5 iid | 0.29 | 0.27 | 0.71 | 0.72 | 0.71 | 0.72 | 0.117 | 0.005 |
| V* + 1 iid | 0.34 | 0.33 | 0.66 | 0.64 | 0.66 | 0.67 | 0.143 | 0.020 |

**Reading.**
- **The environment works.** Shaping changes the neural learner's greedy action in 16–44 % of states, against none for the smooth potentials in the pilot. Mean suboptimality orders as the law suggests: distance, V* + 0.5 smooth, V* (0.006–0.011) < smooth ≈ none (0.020) < V* + 0.25 iid < V* + 0.5 checkerboard < V* + 0.5 iid < V* + 1 iid < checkerboard (0.308).
- **The per-state test cannot be won here, and the reason is not the criterion.** A replicate learner, with the same potential and data but another initialisation, agrees with the learner in only 75.2 % of states on shaped runs. That is the same level as the invariance baseline (75.6 %) and the predictor (76.1 %). About a quarter of the neural learner's greedy actions are set by its initialisation, not by Φ.
  - No predictor that depends only on (Φ, Q*, the architecture) can exceed that ceiling by much.
  - The invariance baseline shares the learner's initialisation, because all potentials in a seed use one init. That gives it the same seed-specific noise for free.
  - I did not measure this noise ceiling before setting K7. Probe 3 showed it (replicate agreement 0.36–0.67 in the unstable configuration), but I did not carry it into the threshold.
- **The ranking survives, the magnitude does not.**
  - Predicted suboptimality ranks the potentials within a seed at 0.53, and the actual flip fraction across all runs at 0.62.
  - It underestimates the size of the effect, by a median factor of 2.5 and by 6× for checkerboard (0.054 against 0.308).
  - The clearest failure is LLM-like iid noise. The supervised network almost interpolates V* + 0.5 iid on 130 states (residual 0.012), so e₀ is small. The FQI learner does not interpolate it (value error 0.09) and loses 0.117 in suboptimality.
  - The supervised regression is therefore a weaker "Π" stand-in than the network inside FQI. FQI's moving targets, the max over small action gaps, and the decaying learning rate leave more of the potential unfit than a fixed regression does.
- **The value-level analogue of K3 still holds** in this harder environment: Spearman(supervised residual, value error) is 0.71 pooled and 0.64 within seeds (computed after the verdict, not pre-registered).

**What this means for the paper.** The deep claim stays at the value level and at ranking potentials. The per-state flip criterion is exact for linear FA (follow-up 1). For a neural critic, its per-state predictions are swamped by initialisation noise, and its supervised stand-in for Π underestimates how much of a noisy potential FQI leaves unfit. A neural criterion would need a Π measured inside the bootstrapped learner, for example the residual of a fitted-Q-evaluation run of π* on the shaped reward, and a comparison at the level of the policy distribution over initialisations, not a single run.

**Odds revision.** 33–37 % (from 35–40 %). Nothing in the paper's core is contradicted. The K8 pass and the ranking add a little to the deep story. But the hoped-for "flip criterion works for neural critics" claim is not available, so the paper must present the criterion as a linear result with a neural ranking analogue.

## Follow-up 3 result (7 Dec 2026): ensemble target, in-loop Π

**KILLED** (`results/ensflip_verdict.txt`; 6 fresh gridworlds, seeds 7000–7005; 10 potentials; environment as in follow-up 2). Here the target is the greedy action of a 5-network shaped-FQI ensemble (mean Q). The primary predictor C is a 5-network fitted Q-evaluation of π* on the shaped reward. It uses the same network, schedule and budget as the learner, so Π is the network inside the bootstrapped loop. C never sees the learner's output. Run: `code/followup_ensflip.py --job SEED`, then `--summarize`. Logs: `logs/ensflip_*.log`. The design was pre-registered in the README after a probe on seed 999.
- **K9 failed.** On shaped runs, C agrees with the ensemble's greedy action in 84.5 % of states and invariance in 85.1 %, a margin of −0.6 points (threshold +3). C beats invariance in 2 of 6 seeds.
- **K10 failed.** The ranking clause passed: the median within-seed Spearman(predicted, actual suboptimality) is 0.648 (threshold 0.6; per seed 0.66, 0.49, 0.89, 0.50, 0.64, 0.70). The magnitude clause failed: the pooled ratio of mean predicted to mean actual suboptimality is 0.19 (required: 0.5–2).
- **Reported:**
  - The ensemble replicate ceiling is 83.1 %. The single-network replicate is 76.6 %.
  - Invariance measured against the *other* ensemble's unshaped run agrees in 85.2 %, so invariance's score does not come from a shared initialisation.
  - On the 14.9 % of states where shaping changed the ensemble's action, C predicts the new action in 39.7 %.

Means over 6 seeds. "Changed" is the fraction of states whose ensemble greedy action differs from the unshaped ensemble's. "Replicate (ens.)" compares the disjoint ensembles A and B; "replicate (1 net)" compares one member of each.

| Φ | changed | off π* | agree C | agree invariance | replicate (ens.) | replicate (1 net) | suboptimality | predicted C |
|---|---|---|---|---|---|---|---|---|
| none | 0.00 | 0.11 | 0.91 | 1.00 | 0.92 | 0.85 | 0.026 | 0.002 |
| V* | 0.08 | 0.09 | 0.90 | 0.92 | 0.92 | 0.87 | 0.007 | 0.001 |
| distance | 0.08 | 0.10 | 0.90 | 0.92 | 0.90 | 0.82 | 0.005 | 0.003 |
| smooth | 0.10 | 0.08 | 0.91 | 0.90 | 0.91 | 0.85 | 0.004 | 0.002 |
| V* + 0.5 smooth | 0.08 | 0.08 | 0.92 | 0.92 | 0.90 | 0.86 | 0.004 | 0.002 |
| checkerboard | 0.36 | 0.38 | 0.64 | 0.64 | 0.63 | 0.57 | 0.167 | 0.024 |
| V* + 0.5 checkerboard | 0.14 | 0.16 | 0.85 | 0.86 | 0.80 | 0.70 | 0.024 | 0.007 |
| V* + 0.25 iid | 0.13 | 0.13 | 0.89 | 0.88 | 0.85 | 0.80 | 0.015 | 0.002 |
| V* + 0.5 iid | 0.15 | 0.14 | 0.84 | 0.85 | 0.85 | 0.77 | 0.021 | 0.004 |
| V* + 1 iid | 0.22 | 0.23 | 0.77 | 0.78 | 0.74 | 0.67 | 0.048 | 0.013 |

**Reading.**
- **Ensembling raised the ceiling, but not above the signal.** Five-network ensembles agree with each other in 83.1 % of states, against 76.6 % for single networks. But shaping changes the ensemble's action in only 14.9 % of states, while two ensembles disagree in 16.9 %. So most per-state "changes" are still initialisation noise. Invariance (85.1 %) sits above the replicate ceiling, and C (84.5 %) sits at it.
- **The in-loop Π did not fix the magnitude.** Predicted suboptimality is 0.19 of the actual, pooled. Follow-up 2's supervised predictor, recomputed the same way, gives 0.18, so there is no improvement. The median per-run underestimate is 2.95× here and 2.4× there. An evaluation of π* stays close to π*. It cannot produce the error that the max operator adds: the unshaped ensemble is already off π* in 11 % of states (suboptimality 0.026), while C predicts 0.002. That error is the dominant term, and it is outside the linearisation around π*.
- **The ranking holds and improves.** C ranks potentials within a seed at a median 0.65 (follow-up 2: 0.53). Pooled, it ranks suboptimality at 0.68 and the fraction of states off π* at 0.70. Its error norm ranks the learner's value error at 0.82. The order of the potentials, with smooth and V*-based potentials best and checkerboard and large iid noise worst, is the same as in follow-up 2.
- **Probe vs. test.** On seed 999, C beat invariance by 7 points. On the 6 test seeds it did not. Seed 999's learners were less converged (unshaped ensemble off π* in 27 % of states, against 11 % here), so shaping moved them more. One probe seed was not enough to set expectations for K9.
- Exploratory statistics are in `logs/ensflip_summary.log`, computed after the verdict.

**What this means for the paper.** Two follow-ups have now tested the per-state neural criterion; this one fixed both stated causes of the first failure, and it still fails. At the per-state level, a neural critic's greedy actions under shaping are not predictable from (Φ, Q*, architecture) above the invariance baseline in this environment, and a linearisation around π* misses most of the harm, which comes from the max operator. The neural claim is now firmly a ranking claim: the in-loop predictor ranks potentials at 0.65 within seeds and the value error at 0.82. The per-state flip criterion is a linear-FA result only. A future attempt would need to linearise around the learner's own greedy policy, not π*, which would use the learner's output.

**Odds revision.** 31–35 % (from 33–37 %). The paper's core, the identity and the linear criterion, is untouched. The neural ranking result gets a little stronger. A clean negative closes the per-state neural question, which costs some ambition but removes an open end that reviewers would push on.
