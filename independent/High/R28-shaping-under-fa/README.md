# R28: Under function approximation, a shaping potential is a feature with its weight fixed at 1

**Question.** Potential-based reward shaping (Ng, Harada & Russell 1999) adds γΦ(s′) − Φ(s) to the reward and is taught as *policy-invariant*. It is used everywhere: distance heuristics, intrinsic-motivation potentials (Forbes et al. 2024), bootstrapped shaping (2501.00989), and LLM-scored potentials sold as "policy-invariant reward shaping from LLM feedback" (2608.18008). The invariance theorem is tabular. What is known under function approximation:
- if Φ is linear in the features, the TD fixed point just shifts by Φ's weights (Bordelon et al., NeurIPS 2023, 2307.04841);
- otherwise invariance "cannot be assumed" (JMLR 2024, 24-0040, App. C.1).

Nobody states what happens otherwise. It is one line. For linear TD with D-weighted projection Π, the implied estimate z = (shaped estimate) + Φ satisfies z = ΠTz + (I − Π)Φ. So

  **z − Q^π = (I − γΠP)⁻¹ (I − Π)(Φ − Q^π).**

The same structure holds for shaped fitted Q-iteration with T* in place of T. A potential is a feature whose weight is fixed at 1. It helps exactly when it removes unrepresentable structure from the value, and hurts exactly when it adds some, amplified by the horizon factor (I − γΠP)⁻¹. Three consequences that the tabular theorem hides:
1. Φ = V^π gives *exact* values even when V^π is not representable.
2. With Φ = V^π + ξ the error depends on ξ alone, as (I − γΠP)⁻¹(I − Π)ξ. It is worse than no shaping exactly when ξ's unrepresentable part, after amplification, exceeds that of V^π itself. *(This item was corrected after the pilot. The pre-pilot text said "worse than no shaping" unconditionally, which the linear runs contradict: worse in 0 % of instances at η ≤ 0.5 and 35 % at η = 2.)*
3. A noisy potential, such as LLM scores, is never free: its unrepresentable noise enters the value one-for-one, times the horizon.

For a neural critic, the analogue predictor is how badly the same network fits Q* − Φ by regression.

**Status.** Laptop pilot run 7 Dec 2026. **SUPPORTED**.
- K1: the closed form predicts the sampled-TD error with Pearson 1.0000 and median deviation 0.08 % (240 cases). Φ = V gives error 0.006 against 2.10 with no shaping, although V is not representable.
- K2: in linear control, the residual ‖(I − Π)(Q* − Φ)‖ ranks the value error with a median within-MDP Spearman of 1.000 over 50 MDPs (exactly 1 in 38 of them, minimum 0.82; an earlier version of this line said "1.000 in 50/50", which was wrong).
- K3, deep: the supervised residual ranks shaped-FQI value error with Spearman 0.80. V* + checkerboard is worse than no shaping in 10/10 seeds, and V* is better in 10/10.

**Follow-up 1 (flip criterion): SUPPORTED on 50 fresh MDPs.**
- The linearised identity predicts the shaped learner's greedy action in 87.6 % of states, against 63.8 % for the invariance baseline.
- It ranks policy suboptimality with Spearman 0.71.
- It predicts the flipped fraction with r = 0.86.

**Follow-up 2 (flip criterion, neural critic): INCONCLUSIVE on 12 fresh gridworlds.** The environment has traps, slip and terrain costs; the learner is MLP shaped FQI. Shaping changed the neural learner's greedy action in 16–44 % of states.
- K7 failed. The neural Neumann-series predictor agrees with the shaped learner in 76.1 % of states, against 75.6 % for invariance (threshold +5 points).
- K8 passed narrowly: the within-seed suboptimality Spearman is 0.527 (threshold 0.5).
- A replicate learner with another initialisation agrees with the learner in only 75.2 % of states. Per-state actions are dominated by initialisation noise, which no predictor of this kind can beat, and which the threshold did not anticipate.
- The predictor ranks potentials but underestimates the harm by a factor of about 2.5 (6× for checkerboard). For LLM-like iid noise it fails outright, because the supervised network nearly interpolates the noise while the FQI learner does not.
- The per-state flip criterion is a linear result. The neural claim stays at ranking potentials.

**Follow-up 3 (ensemble target, in-loop Π): KILLED on 6 fresh gridworlds (seeds 7000–7005).** The target is the greedy action of a 5-network shaped-FQI ensemble. The predictor is a 5-network fitted Q-evaluation of π* on the shaped reward, so Π is the network inside the bootstrapped loop.
- K9 failed. The predictor agrees with the ensemble in 84.5 % of states, against 85.1 % for invariance (threshold +3 points). Two disjoint ensembles agree in only 83.1 %: shaping changes the ensemble's action in 14.9 % of states, less than the 16.9 % on which two ensembles disagree.
- K10 failed on magnitude. The ranking clause passed (median within-seed Spearman 0.648, threshold 0.6), but mean predicted suboptimality is 0.19 of the actual (required 0.5–2). The missing harm comes from the max operator: the unshaped ensemble is already off π* in 11 % of states, and a linearisation around π* cannot reproduce that.
- Taken together, follow-ups 2 and 3 settle it. The per-state flip criterion holds for linear FA only. For a neural critic, the in-loop predictor ranks potentials (0.65 within seed) and value error (0.82 pooled), and that is the neural claim.

**Follow-up 4 (rankings as tests, fresh seeds): INCONCLUSIVE on 12 fresh gridworlds (seeds 8000–8011), run 17 Dec 2026 on an RTX 3080.**
- K11 passed. The in-loop predictor's error norm ranks the ensemble's value error with Spearman 0.723 pooled over 120 runs (threshold 0.7; follow-up 3 had 0.822) and 0.673 in the median seed (threshold 0.6; 0.691). Within-seed values range from 0.22 to 0.94.
- K12 failed. The median within-seed Spearman between predicted and actual suboptimality is 0.527 (threshold 0.6; follow-up 3 had 0.648). Pooled it is 0.677.
- Reported: predicted mean suboptimality is 0.08 of the actual. The supervised residual ranks value error at 0.783 pooled and 0.758 within seed, and suboptimality at 0.601 within seed, so the in-loop predictor is no better than the cheaper one. The predictor does not see the smooth random potential: predicted error 0.0078 (0.0077 with no shaping), value error 0.045 (0.012), suboptimality 0.045 (0.005).
- As registered, "ranks potentials by the suboptimality they cause" is out of the abstract. The neural claim is a ranking of value error.
- The PyTorch port was checked on seed 7000 against follow-up 3's numpy run before the fresh seeds: per-potential differences of at most 0.0035 in value error, 0.0025 in ‖e_C‖, 0.014 in suboptimality and 0.039 in per-state agreement (`logs/valuerank_check.log`). It is not bit-identical.

**Prior art found on 17 Dec 2026, which narrows the novelty claim.** Appendix C.1 of Lo et al. (2024, JMLR 25(330), "Goal-Space Planning with Subgoal Models"; this is the "JMLR 24-0040" entry below) already writes the shaped linear-TD fixed point in weight form for any potential, w′ = w_TD + A⁻¹E[x(S,A)(γΦ(S′) − Φ(S))], proves that a potential linear in the features preserves the greedy policy, and gives a four-state counterexample outside the span. The line "Nobody states what happens otherwise" at the top of this README is therefore wrong. The identity here is that fixed point multiplied by the features, with Φ added and Q subtracted, and it is also the classical projected-fixed-point error applied to the shaped problem, whose value function is Q − Φ. The paper now says so and claims the error reading, the two-sided bound, the tests and the policy-level criterion.

**Paper status (18 Dec 2026).** `paper/paper_rlc.md` is built into the RLJ template at `paper/latex/main.pdf`: 12 pages, of which one cover page, 9 pages of main text (limit 12), references, and supplementary sections A–C (derivations, the pre-registered tests with their outcomes, sources of the numbers). Every statistic in the paper has a 95% bootstrap interval from `code/uncertainty.py` (`results/uncertainty.txt`).

**Things to check before submitting.**
- Read Appendix C.1 of Lo et al. (2024) against Section 3 of the paper. The paper's novelty claim rests on what that appendix does and does not contain.
- The paper's hyperparameter paragraph says no search was run and that settings were set by hand on smoke runs and on probe instances outside the test sets. Confirm that this is the whole history.
- Two references lack initials (Hounwanou, Eze, Gaba et al. 2026, arXiv:2608.18008; Khabibullaev and Dandekar 2026, arXiv:2611.30492). Fill them in from the arXiv pages.
- The PDF is anonymous. Supply the code as an anonymised archive.

**Two corrections made in the paper on 17 Dec 2026.**
- "Amplified by the horizon 1/(1 − γ)" is replaced by the on-policy bound: the error is between 1 and 1/√(1 − γ²) times the residual norm (3.20 at γ = 0.95). In `results/linear.csv` the ratio is 1.002–1.203 (median 1.032) over the 220 cases with a nonzero residual.
- The identity's conditions are stated. Shaping does not change the matrix A = FᵀD(I − γP)F, so the shaped fixed point exists when the unshaped one does. Part 2 uses uniform weighting, where convergence is not guaranteed; fitted Q-iteration converged in 550 of 550 runs, and value error over residual is 1.11 in the median (maximum 1.33).

Reported: tabular invariance fails at the policy level. In linear control the greedy action differs from the unshaped run in a median 37 % of states, and the potential changes suboptimality by > 0.1 in 92 % of (MDP, potential) pairs. But the direction is not predicted by residual norms (Spearman 0.21), and V* lowers value error in 100 % of MDPs while leaving the policy as good or better in only 46 %. See `notes/pilot_notes.md`.

Prior work:
- Ng, Harada & Russell 1999; Wiewiora 2003 (shaping ≡ Q-initialisation, tabular).
- Bordelon, Masset, Kuo & Pehlevan 2023 (2307.04841; representable potentials shift the fixed point).
- Lo, Roice, Panahi, Jordan, White, Mihucz, Aminmansour & White 2024 (JMLR 25(330), paper 24-0040, App. C.1): the shaped linear-TD fixed point in weight form, the in-span case, and a counterexample. An earlier version of this line said "no analysis", which was wrong.
- Cheng, Kolobov & Swaminathan 2021 (heuristic-guided RL: a heuristic as a potential with a shortened horizon).
- Adamczyk, Makarenko, Tiomkin & Kulkarni 2025 (2501.00989, bootstrapped reward shaping); Forbes et al. 2024 (potential-based intrinsic motivation).
- Harutyunyan et al. 2015 (arbitrary rewards as potential-based advice).
- Müller & Kudenko 2025 (2502.01307; potential offsets).
- 2611.30492 ("policy invariance is not learning invariance", empirical).
- 2608.18008 (LLM potentials).
- Classical linear-TD error bounds (Tsitsiklis & Van Roy 1997), of which the identity is the shaped generalisation.

Novelty checks (7 Dec 2026: four queries by a prior-art agent plus two of mine) found the representable case and the warning, but no general closed form, no test, and no deep analogue.

## Pre-registered kill test (written before the pilot ran)

**Part 1, linear policy evaluation.** 20 random Markov reward processes: 30 states, Dirichlet(0.3) transitions, γ = 0.95, rewards U(−1, 1), 6 random Gaussian features, stationary weighting. Potentials:
- 0, V, ½V, and ΠV (representable);
- V + ηξ and ηξ, where ξ is a random direction orthogonal to the features, scaled to std(V), with η ∈ {0.25, 0.5, 1, 2}.

On-policy sampled semi-gradient TD(0), step 0.5/(1 + t/2000)^0.6, 100 000 steps, Polyak-averaged over the second half. The outcome is ‖z − V‖_D, against the closed form.

**Part 2, linear control.** 50 random MDPs: 30 states, 3 actions, 24 random state-action features, uniform full-coverage weighting. Linear fitted Q-iteration (300 iterations, exact least squares), with the same family of potentials built on V*. Predictor: ‖(I − Π)(Q* − Φ)‖_D. Outcome: the value error of z against Q*.

**Part 3, deep.** A 10 × 10 gridworld, goal reward 1, γ = 0.9, inputs are (x, y) coordinates. MLP 2 → 64 → 64 → 4 trained by fitted Q-iteration (40 iterations × 200 full-batch Adam steps, lr 3e-3), 10 seeds. Potentials:
- none;
- V*;
- Manhattan distance;
- V* + checkerboard (unrepresentable for a smooth network);
- checkerboard alone;
- V* + a linear ramp (representable).

Predictor: the RMSE of the same network trained by regression on Q* − Φ for the same total number of steps. Outcome: the value error of z against Q*.

- **K1.** Part 1: Pearson(measured, predicted ‖z − V‖_D) ≥ 0.95, and median relative deviation ≤ 10 %.
- **K2.** Part 2: median within-MDP Spearman(residual, value error) ≥ 0.9.
- **K3.** Part 3: median per-seed Spearman(supervised residual, value error) ≥ 0.7. V* + checkerboard is worse than no shaping in ≥ 80 % of seeds, and V* is better than no shaping in ≥ 80 %.

SUPPORTED if K1, K2 and K3. INCONCLUSIVE if two. KILLED otherwise. Reported: greedy-policy suboptimality in parts 2 and 3, and the fraction of states whose greedy action changes under shaping in part 2 (a direct measure of invariance failure).

**Smoke-test changes (before this README).** The first smoke run used greedy suboptimality as the part-2 outcome with 8 features. Every policy was near-random (suboptimality 6–10), and the Spearman with the residual was −0.23 over 4 MDPs.
- With 24 features, the residual predicts the *value error* perfectly (Spearman 1.00 in 8/8 MDPs).
- Neither the plain residual nor an action-centred residual predicts *greedy suboptimality* (median Spearman 0.13 and 0.23 over 12 MDPs).
- So K2 is stated on value error with a 0.9 threshold. The policy-level result is reported, not tested. The paper will say that the law governs the value, and that the policy follows only through which action differences the residual happens to flip.

## Layout

| folder | contents |
|---|---|
| `code/` | `r28_shaping.py`, `followup_flip.py`, `followup_deepflip.py`, `followup_ensflip.py`, `followup_valuerank.py` (PyTorch, GPU); `uncertainty.py` (bootstrap intervals for every statistic in the paper; reads the CSVs, trains nothing); `code/lib/io_utils.py` |
| `results/` | `linear.csv`, `control.csv`, `deep.csv`, `verdict.txt`, `details.txt`; follow-ups: `flip.csv`, `flip_verdict.txt`, `deepflip.csv`, `deepflip_verdict.txt`, `deepflip_parts/`, `ensflip.csv`, `ensflip_verdict.txt`, `ensflip_parts/`, `valuerank.csv`, `valuerank_verdict.txt`, `valuerank_parts/`; `uncertainty.txt` |
| `logs/` | `pilot.log`; `deepflip_probe.log`, `deepflip_seed_*.log`, `deepflip_summary.log`, `ensflip_probe.log`, `ensflip_seed_*.log`, `ensflip_summary.log`; `valuerank_check.log`, `valuerank_run.log` (UTF-16, written by PowerShell) |
| `notes/` | `pilot_notes.md` |
| `paper/` | `paper_rlc.md` (source of the paper); `latex/main.tex` and `latex/main.pdf`, the RLJ-template build made by `independent/tools/build_rlj.ps1` (do not edit by hand) |

## Run

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python code/r28_shaping.py --smoke
.venv/bin/python code/r28_shaping.py --linear --control --deep

# follow-up 4 (needs PyTorch; about 3 minutes per seed on an RTX 3080, falls back to CPU)
python code/followup_valuerank.py --check     # port against follow-up 3's numpy run on seed 7000
python code/followup_valuerank.py --all       # seeds 8000-8011, then the verdict

# 95% bootstrap intervals for the paper (about two minutes, CPU)
python code/uncertainty.py

# RLJ-template PDF (needs pandoc, the RLJ style files and tectonic; see the header of the script)
powershell -File ../../tools/build_rlj.ps1 -Paper .
```

## Follow-up 1: a policy-level flip criterion (pre-registered 7 Dec 2026, before running)

The pilot showed that shaping changes the greedy policy in 37 % of states, and that residual norms do not predict the direction. The policy follows the *action differences* of the error. Linearise the shaped fitted-Q fixed point around Q*, with P_{π*} the state-action transition matrix under the optimal policy:

  e = (I − γΠP_{π*})⁻¹ (I − Π)(Φ − Q*),   predicted greedy action = argmax_a (Q* + e)(s, a).

State s flips exactly when some action's error advantage e(s, a) − e(s, a*) exceeds its true gap Q*(s, a*) − Q*(s, a). A design probe on 15 MDPs (seeds 1000+, overlapping the pilot's) found 88 % agreement against 67 % for the invariance baseline, and a suboptimality Spearman of 0.67. The thresholds below are set under those numbers. The test uses 50 fresh MDPs (seeds 5000+), the same generator as part 2 (30 states, 3 actions, 24 features), and the same 11 potentials. Script: `code/followup_flip.py`.

- **K5.** The predicted greedy action equals the shaped-FQI greedy action in ≥ 80 % of states pooled. On shaped runs it beats the invariance baseline (shaped greedy = unshaped greedy) by ≥ 10 points.
- **K6.** The median within-MDP Spearman(predicted suboptimality, actual suboptimality) is ≥ 0.5.

SUPPORTED if both. INCONCLUSIVE if one. KILLED if neither.

## Follow-up 2: the flip criterion for a neural critic in a harder environment (pre-registered 7 Dec 2026 14:35, before running)

The pilot's deep gridworld was too easy: only the checkerboard potentials changed its policy. This test asks whether the follow-up 1 criterion, with a neural stand-in for Π, predicts the greedy action of an MLP critic trained by shaped fitted Q-iteration. Script: `code/followup_deepflip.py`.

**Environment.** One 12 × 12 gridworld per seed:
- a random goal (+1 on entry, terminal) and 14 random traps (−1 on entry, terminal);
- a random terrain cost U(0, 0.04) per step, so action gaps are small;
- slip 0.1 (a uniformly random action), γ = 0.9;
- inputs are (x, y) in [−1, 1]; terminal states are not trained on.

**Learner.** MLP 2 → 64 → 64 → 4, shaped fitted Q-iteration with expected targets, 150 iterations × 100 full-batch Adam steps, lr decaying geometrically from 3e-3 to 3e-4. The 10 learners of a seed share one initialisation.

**Potentials (10).** All scaled to std(V*):
- none, V*;
- distance (negative Manhattan distance to the goal, ignoring traps);
- smooth (a random low-frequency Fourier potential), and V* + 0.5 smooth;
- checkerboard, and V* + 0.5 checkerboard;
- LLM-like scores V* + η·iid noise, η ∈ {0.25, 0.5, 1}.

**Seeds.** 6000–6011 (12 fresh environments).

**Predictors.** Both use network initialisations different from the learner's.
- **(a)** e₀ = f + Φ − Q*, where f is the same architecture regressed on Q* − Φ for the same 15 000 steps, with no bootstrapping. This is the neural (I − Π)(Φ − Q*).
- **(b), primary.** The neural Neumann series e = e₀ + Fit(γP_{π*}e): a second network of the same architecture is iterated 150 × 100 steps on the target γP_{π*}e. This is the neural (I − γΠP_{π*})⁻¹e₀.
- The predicted greedy action is argmax_a(Q* + e).
- The baseline is invariance: the shaped learner's greedy action equals the unshaped learner's.

**Kill tests**, on predictor (b). Both thresholds were written into the code before any probe ran and have not been changed.
- **K7.** Over shaped runs (9 potentials × 12 seeds), mean agreement with the shaped learner's greedy action beats the invariance baseline by ≥ 5 points.
- **K8.** The median within-seed Spearman(predicted, actual policy suboptimality) across the 10 potentials is ≥ 0.5.

SUPPORTED if both. INCONCLUSIVE if one. KILLED if neither.

**Reported, not tested:**
- predictor (a) on the same metrics;
- agreement on the states whose action shaping changed relative to the unshaped learner (the invariance baseline scores 0 there by construction);
- a replicate learner per potential with another initialisation, the noise ceiling on agreement;
- value error and supervised residual.

**Probes disclosed** (seed 999 only, never used in the test; `logs/deepflip_probe.log`):
1. γ = 0.95, slip 0.2, 30 × 150 steps, constant lr. The unshaped learner had not converged: 47 % of states off π*.
2. 150 × 100 steps. FQI value error was about 20× the supervised residual.
3. Adds lr decay and replicate learners. Replicate agreement was only 0.36–0.67, so the learner was unstable.
4. γ = 0.9, slip 0.1. This is the configuration above. Learner error is comparable to the supervised residual. Shaping changes 11–31 % of greedy actions relative to the unshaped run.

The environment changes were chosen to make the learner converge, not to favour the predictor. On probe 4, predictor (b) tied the invariance baseline (0.788 vs 0.788; K7 would fail) and had a suboptimality Spearman of 0.59. **I expect K7 to fail.**

## Follow-up 3: the neural flip criterion against an ensemble learner, with an in-loop Π (pre-registered 7 Dec 2026 16:08, before running)

Follow-up 2 left two problems. A single network's greedy actions are about a quarter set by its initialisation (replicate agreement 0.752, the same as the invariance baseline). And supervised regression on Q* − Φ is a weaker Π than the network inside FQI, so the predictor underestimated harm about 2.5×. This test removes the first problem and replaces the stand-in for Π. Script: `code/followup_ensflip.py`. Environment, potentials, network and FQI schedule are those of follow-up 2 (imported unchanged).

**Target.** For each (seed, potential), an ensemble A of K = 5 shaped-FQI learners. The shaped greedy action is argmax_a of the ensemble-mean Q. Ensemble members share their 5 initialisations across the 10 potentials of a seed, as in follow-up 2. This keeps the invariance baseline's shared-initialisation advantage, which makes the test harder for the predictor.

**Ceiling.** A second, disjoint ensemble B (5 other initialisations). Agreement(A, B) is the ensemble replicate ceiling.

**Predictor C (primary).** Fitted Q-*evaluation* of π* on the shaped reward: the same network, the same initialisation family (5 initialisations disjoint from A and B), the same 150 × 100 Adam steps and lr schedule as the learner, with target R_Φ + γ P Q̂(s′, π*(s′)) instead of the max. Its ensemble mean plus Φ, minus Q*, is the neural e = (I − γΠP_{π*})⁻¹(I − Π)(Φ − Q*), with Π the network as it is trained inside the bootstrapped loop. This is the linearisation of follow-up 1, without the supervised stand-in and without a separate Neumann series. Predicted greedy action = argmax_a(Q* + e). It uses Q*, π*, Φ and the architecture, never A's or B's output.

**Baseline.** Invariance: ensemble A's greedy action under Φ equals ensemble A's greedy action under Φ = none.

**Seeds.** 7000–7005 (6 fresh environments; fewer than follow-up 2 because each seed now trains 150 networks, and the run must fit in about 30 minutes with 3 processes).

**Kill tests**, on predictor C. Thresholds written into the code before the probe ran; not changed.
- **K9.** Over shaped runs (9 potentials × 6 seeds), mean agreement with ensemble A's greedy action beats the invariance baseline by ≥ 3 points. The ensemble replicate ceiling is reported alongside.
- **K10.** The median within-seed Spearman(predicted, actual suboptimality of the greedy policy) over the 10 potentials is ≥ 0.6, **and** the pooled ratio mean(predicted suboptimality) / mean(actual suboptimality) over all 60 runs lies in [0.5, 2].

SUPPORTED if both. INCONCLUSIVE if one. KILLED if neither.

**Reported, not tested:** agreement on states whose action shaping changed; invariance against B's unshaped ensemble (no shared initialisation); single-network replicate agreement; value error.

**Probe disclosed** (seed 999 only, not in the test; `logs/ensflip_probe.log`). The code, with K = 5 and both thresholds, was written before the probe. The probe also ran a secondary predictor S, follow-up 2's supervised residual plus neural Neumann series, ensembled over 5 initialisations.
- Ensemble replicate ceiling 0.773, against 0.693 for single networks on the same seed. Ensembling removes some, not all, initialisation noise.
- C agreed with ensemble A in 0.767 of states on shaped runs, against 0.696 for invariance (K9 margin +7.1 points, would pass). S agreed in 0.771. On the probe, the per-state gain comes from the ensemble target, not from the in-loop Π.
- C ranked suboptimality at Spearman 0.37 and predicted only 0.10 of the actual mean suboptimality (S: 0.24 and 0.08). K10 would fail on both clauses. The unshaped ensemble itself was off π* in 27 % of states (suboptimality 0.048), which an evaluation of π* cannot reproduce: the linearisation around π* misses the error that the max operator generates.
- Choices from the probe: C stays primary (it was primary in the code before the probe, and S was no better); S is dropped from the main run to save 40 % of the compute; 6 seeds instead of 9 for time.

**I expect K9 to pass and K10 to fail (INCONCLUSIVE).**

## Follow-up 4: does the neural predictor rank value error and harm on fresh seeds? (pre-registered 17 Dec 2026, before running)

Follow-up 3 left one neural claim: the in-loop predictor ranks potentials. Neither number behind it was a test. The suboptimality ranking (0.648) was the passing clause of a kill test that failed, and the value-error ranking (0.82 pooled) was computed afterwards. This follow-up runs both as tests on environments that have not been used. Script: `code/followup_valuerank.py`.

**Setup.** Environment generator, ten potentials, network, FQI schedule, ensembles A and B and predictor C are those of follow-up 3, imported from `followup_deepflip.py` and `followup_ensflip.py`. A fourth group of 5 networks per potential is regressed on Q* − Φ with no bootstrapping (follow-up 2's predictor (a), ensembled); it is reported, not tested.

**Implementation.** The batched MLP, its hand-written gradients and its Adam step are ported from numpy to PyTorch (float64) so that the 200 networks of a seed train on the GPU. Initialisations still come from the numpy generators of follow-up 3. Before the fresh seeds are run, the port is run on seed 7000 and compared with `results/ensflip_parts/seed_7000.csv`; that seed is not part of this test.

**Seeds.** 8000–8011 (12 fresh environments).

**Kill tests**, on predictor C. Follow-up 3's values, on seeds 7000–7005, are in brackets.
- **K11 (value error).** Spearman between the norm of the predictor's error ‖e_C‖ and the ensemble learner's value error: pooled over the 120 runs ≥ 0.7 [0.822], **and** median within-seed over the 10 potentials ≥ 0.6 [0.691].
- **K12 (harm).** The median within-seed Spearman(predicted, actual suboptimality of the greedy policy) is ≥ 0.6 [0.648]. This is K10's first clause, unchanged.

SUPPORTED if both. INCONCLUSIVE if one. KILLED if neither.

**Reported, not tested:** the same two statistics for the supervised residual; the ratio of predicted to actual mean suboptimality; follow-up 3's agreement statistics; every statistic by potential.

**What the outcome does to the paper.** If K11 fails, the neural claim goes back to part 3 of the pilot (the easy gridworld) and the paper says the harder environment did not replicate it. If K12 fails, "ranks potentials by the suboptimality they cause" leaves the abstract. **I expect K11 to pass and K12 to land near its threshold.**
