# R26 pilot notes

Run: `code/r26_clock.py`, 140 cells × 200 prompts (Bernoulli-logit), then `--softmax` (18 cells × 100 prompts, M = 8). A few minutes on the M1 Pro CPU. Logs in `logs/`.

## Verdict (pre-registered)

**SUPPORTED.**
- K1: median T / T_pred is in [0.8, 1.25] in 70/70 cells. The actual range is 0.989–1.022, with median 1.004 and Spearman 1.000.
- K2: 60/60 local exponents are within 0.15 of prediction. All are within 0.02 except one at 0.016.
- K3: the slope of log T on log G at p₀ = 3·10⁻⁴ is −0.538 for GRPO (predicted −0.533) and −0.098 for Dr. GRPO (predicted −0.093).

Reported checks:
- At η = 0.5 (the jump regime) the ratio ranges 0.98–1.14 with median 1.028. The mean-field clock survives steps ten times larger.
- K4, the 8-answer softmax with η·M/(M−1): ratio 0.987–1.012 over 18 cells.

## What happened

- **The hard-prompt speed-up of std normalisation is √G, and nothing else.** At p₀ = 3·10⁻⁴, T_Dr/T_GRPO = 2.32, 2.99, 4.06, 5.66, 7.77 for G = 4, 8, 16, 32, 64 (√G = 2.00, 2.83, 4.00, 5.66, 8.00). The ratio falls with p₀ toward ≈ 2.1 at p₀ = 0.3 for every G. That value is 1/√(p(1−p)) near the stopping point, as the easy-regime limit says. (`results/posthoc.txt`)
- **Hard prompts have exponent −1 under both advantages.** For GRPO the hardest-pair exponent is −0.98, −0.99, −0.99, −0.97, −0.94 for G = 4…64. For Dr. GRPO it is −1.00 throughout. Std normalisation does not give hard prompts a 1/√p₀ clock; it gives them a constant factor √G.
- **The −½ regime is real but narrow.** It needs 1/(4G) ≪ p₀ ≪ ½. On this grid it shows only for large G: GRPO G = 64 reaches −0.62 over p₀ ∈ [0.01, 0.1], against −0.91 for Dr. GRPO over the same range. For G ≤ 8 the window between the crossover and the stopping point is empty. The README's "T ≈ 2/(η√p₀)" is an asymptote, and the paper must say that the observable statement is the speed-up ratio, not the −½ exponent. K2 tested against the exact ODE, which contains this, so the verdict is unaffected.
- **Samples to solve rise with G for both advantages** at a fixed step size. At p₀ = 3·10⁻⁴, G·T runs from 1.6·10⁵ to 5.6·10⁵ for GRPO (∝ √G) and from 3.6·10⁵ to 4.3·10⁶ for Dr. GRPO (∝ G). Larger groups buy wall-clock updates, not samples, unless the step size can grow with G.
- **Spread across prompts is small** (q90/q10 = 1.13–1.35 for GRPO at p₀ = 3·10⁻⁴). The clock is a deterministic function of p₀ to within ±15 %. The waiting time for the first success is not the bottleneck in this regime.

## Honest reading

The verdict is clean because the testbed is the theory's own model: independent prompts, exact sampling, plain SGD on logits. The pilot establishes that the closed form is exactly right, with no fitted constant and across two orders of magnitude of step size. It does not establish that LLM prompts behave like independent logits. Three things break independence in a real run:
1. shared parameters (interference between prompts, as in Fan et al. 2601.15609);
2. Adam, whose per-parameter normalisation is shared across prompts, so it should rescale all clocks together but not change their ratio;
3. the PPO clip, which caps the per-update logit move at about log(1+ε) and turns the hard-regime jump into a speed limit when η√G·p is large.

These are the paper-version tests.

## For the paper version

1. A log-linear policy over shared random features, with 1 000 prompts and a heavy-tailed p₀. Does the per-prompt clock survive interference, and is the GRPO/Dr ratio still √G on hard prompts?
2. Adam and the PPO clip in the same testbed.
3. An LLM check: Qwen2.5-0.5B or 1.5B on MATH with G ∈ {4, 16, 64}. Measure per-prompt p₀ from base-model samples (64 per prompt) and the update at which each prompt first reaches pass ≥ ½. Predict the GRPO/Dr.GRPO ratio by p₀ bin. About 40 GPU-hours on the 3080 with LoRA.
4. DAPO's dynamic sampling. Resampling until a group is mixed removes the all-wrong waiting time and should restore a −½ exponent in update count, but not in sample count. This is derivable from the same binomial sum conditioned on 0 < k < G.

## Odds

The contribution is a law, and a precise reading of a live dispute: is the std a curvature-adaptive step (2601.23135) or a bias (Dr. GRPO)? On hard prompts it is neither; it is a √G gain. The law is simple enough that a reviewer may call it obvious once seen. The defence is that three 2026 papers on exactly this quantity did not state it (`README.md`). Standalone: 25–35 % as a short RLC paper. Much stronger if the LLM check (item 3) shows the √G ratio by difficulty bin.

## Follow-up 1 result (7 Dec 2026): sharing dose-response

**Verdict: INCONCLUSIVE** (`results/shared_verdict.txt`).
- **K12 passed.** The fraction of cells within [0.8, 1.25] falls monotonically with sharing: λ = 0, 0.1, 0.3, 1 gives 0.92, 0.61, 0.33, 0.08.
- **K11 failed at λ = 0.1.** At λ = 0 the clock and the √G speed-up hold for every G: hardest-bin speed-up 2.14, 3.93 and 7.62 against 2, 4 and 8. At λ = 0.1 (10 % of each prompt's drift routed through shared features) only 58–67 % of cells are within band. Hard prompts are solved 1.3–2× faster than their own clock, and the G = 64 hardest-bin speed-up falls to 4.1 (√G = 8). The largest λ tested at which the clock holds is 0.

**What sharing does.**
- Hard prompts are carried along by other prompts' updates: T/T_pred is 0.02–0.2 at λ = 1.
- About 31 % of prompts are never solved at λ = 1 (solved fraction 0.67–0.69), and 6–9 % at λ = 0.1. This is negative interference.
- The GRPO/Dr. GRPO speed-up collapses to about 2–2.5 whatever G is. The √G law is a law for private parameters.

**Adam (reported).** With Adam on the private parameters (λ = 0), the GRPO/Dr. GRPO speed-up is 0.90–1.00 at every G and every difficulty. Solve times are 1.5–17× slower than the SGD clock, increasingly so on hard prompts. Reason: a scalar parameter's Adam step is about lr·m/√v, which removes the magnitude of the advantage. Dividing by the group std then changes nothing, and the step no longer scales with the expected drift. The pilot paper's claim that "Adam rescales every prompt's step by the same per-parameter factor and should leave the ratios alone" was wrong, and has been corrected.

**Clip (reported).** At η = 0.05 the PPO clip (ε = 0.2, 4 epochs) never binds enough to matter. The runs are not byte-identical to SGD, but every summary statistic agrees to two decimals at λ = 0 and λ = 1.

**What this changes.** R26's clock is exact for independent prompts under SGD, a narrower scope than the pilot suggested. Two practically relevant changes break it: even modest parameter sharing, and Adam, the optimiser actually used. This makes the predicted √G ratio for an LLM unlikely to appear cleanly. The LLM check is still the decisive test, and still needs a GPU.

**Odds revision.** 15–20 % (from 25–35 %). As a standalone law it is now clearly scoped to a setting practitioners don't use. The defensible paper is "the clock holds for private parameters, and here is how sharing and Adam destroy it". That is honest but weaker. I'd hold R26 until the LLM check is done.

## Follow-up 2 result (7 Dec 2026): the Adam clock

**SUPPORTED** (`results/adam_verdict.txt`). Fresh seeds 200–202; 10 configurations, including G = 8 and 32, lr = 3·10⁻² and β₂ = 0.99, none of which were seen when deriving the law.
- **K13:** 96.7 % of (configuration, normaliser, bin) cells have median T/T_pred in [0.8, 1.25]. Outside the hardest bin the ratios are 1.00–1.10. The misses are all in the hardest bin at small G or at the larger step: 1.31 (G = 8, β₂ = 0.99) and 1.34 (G = 4, lr = 3·10⁻²).
- **K14:** the hardest-bin Dr. GRPO/GRPO speed-up is 0.97–1.00 in all 10 configurations, against √G = 2–8 under SGD. The hardest-bin G-slope is −0.507 for GRPO (predicted −0.469) and −0.520 for Dr. GRPO (predicted −0.481).
- **Reported:** the quasi-static form, lr·(B/M)·E[Δ]/√E[Δ²], over-predicts T by up to 1.6× (T/T_qs from 0.61 to 1.22). Adam's v lags behind a rising pass rate, so Adam's history has to be modelled. The recursion on expected moments does that, with no fitted constant.

**Reading.** There are two clocks, and the optimiser picks one.
- **SGD:** T_GRPO ≈ 1/(η√G·p₀) and T_Dr ≈ 1/(η·p₀) on hard prompts. Dividing by the group std is the whole √G effect.
- **Adam:** T ∝ 1/√(G·p₀) for both normalisers. The exponent in p₀ is −½, the group size gives √G to both methods, and dividing by the std does nothing. Adam's per-parameter normalisation already removes the advantage scale that the std division adjusts.

So the GRPO vs Dr. GRPO dispute about the std term is, for hard prompts, a question about the optimiser. Under Adam the std term should matter only through parameter sharing, where one coordinate's v mixes prompts of different difficulty. That is the one part this model leaves open. The remaining misses (hardest bin, few informative events per v-window) are Jensen effects of a noisy v. Measured T always exceeds predicted there, so the direction is known.

**Odds revision.** 25–30 % (from 15–20 %). The paper is now "the optimiser decides what the std division does", with two exact clocks, and that is more interesting than the SGD clock alone. The LLM check matters even more now. Its prediction is that under Adam the GRPO/Dr. GRPO solve-time ratio by difficulty bin is near 1, not √G, to the extent that per-prompt signal lives in parameters that are effectively private.

## Follow-up 3 result (7 Dec 2026): a mean-field clock for shared parameters

**SUPPORTED** (`results/mf_verdict.txt`). Fresh seeds 300–302; SGD and Adam; (G, λ) ∈ {(4, 0.1), (4, 1), (64, 0.1), (64, 1), (16, 0.3)}.
- **K15:** 93.3 % of (configuration, normaliser, bin) cells have median T/T_pred in [0.8, 1.25].
- **K16:** every configuration's solved fraction is predicted to within 0.021, and per-prompt solved/unsolved status agrees for 93.6 % of prompts.

Medians land exactly on 1.00 in many SGD cells because T is recorded every 50 updates and many prompts solve within a few hundred. The per-prompt spread is real:
- T/T_pred 10th–90th percentiles: 0.80–1.26 (SGD, G = 64, λ = 0.1), 0.50–2.13 (SGD, G = 4, λ = 1) and 0.84–1.24 (Adam, G = 16, λ = 0.3).
- Exact matches at 50-update resolution: 11–33 % of prompts.

**Reading.** Shared parameters do not make the dynamics unpredictable. Replacing every sampled quantity by its expectation and integrating all prompts jointly predicts:
- which prompts are never solved (a third at λ = 1; the never-solved share is 0.15–0.48 per bin);
- when the others are solved, including hard prompts carried by the shared vector at 2–50× their own clock's speed.

Sampling noise, the very thing that defines GRPO's binomial clock, is second order once parameters are shared. The fate of a hard prompt is set by the alignment of its features with the population's expected gradient.

**Reported, not tested: the hardest-bin speed-up.** Measured against predicted:
- full sharing: 2.00 against 2.12–2.20 (SGD) and 1.08–1.33 against 0.95–1.04 (Adam);
- SGD, λ = 0.1: 1.80 against 1.98 (G = 4) and 3.94 against 3.74 (G = 64);
- SGD, G = 16, λ = 0.3: 2.78 against 1.97, a miss.

With full sharing, the GRPO/Dr. GRPO ratio is set by the shared vector's growth rate, which mid-difficulty prompts dominate; there the std division is worth about 1/√(p(1−p)) ≈ 2, whatever G is. That accounts for follow-up 1's collapse of √G to about 2.

**Odds revision.** 30–35 % (from 25–30 %). R26 now has three exact-in-their-regime results:
1. the SGD clock for private parameters;
2. the Adam clock, under which the std division does nothing;
3. a mean-field law that handles sharing for both optimisers and predicts which prompts starve.

The remaining gap is an LLM, where the features are learned rather than fixed and random.
