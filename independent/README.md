# Reinforcement learning experiments

There are 24 ranked projects, 10 supporting studies and 3 [archived dead ends](dead_ends/README.md). The tiers reflect relative prospects for RLJ acceptance and RLC presentation after a feasible follow-up on a single RTX 3080. They are not probabilities or replacements for the original experimental verdicts.

Each paper has one lead folder. Supporting studies live directly inside it, with their own code, dependencies, results, notes and drafts. Run commands from the folder containing the relevant study's README. Use the lead project's `paper/paper_rlc.md` for the combined submission where available.

## High · prioritize for submission

1. [R28 — Reward shaping under function approximation](High/R28-shaping-under-fa/README.md)
2. [R29 — Credit assignment and value propagation](High/R29-latency-law/README.md) (formerly `latency-law`)
   - [R12 — Hard targets](High/R29-latency-law/R12-bootstrap-speed-limit/README.md), [R19 — GAE](High/R29-latency-law/R19-gae-speed-limit/README.md), [R20 — Exploration](High/R29-latency-law/R20-exploration-is-propagation/README.md)
   - [R21 — Soft targets](High/R29-latency-law/R21-soft-target-horizon/README.md), [R22 — Generalisation](High/R29-latency-law/R22-generalisation-hops/README.md), [R24 — Choosing n](High/R29-latency-law/R24-nstep-rule/README.md)
3. [R26 — GRPO difficulty clock](High/R26-difficulty-clock/README.md)
   - [R33 — Fixation and drift](High/R26-difficulty-clock/R33-fixation-drift/README.md) (formerly T2)
4. [R30 — Anytime-valid seed comparisons](High/R30-anytime-validity/README.md) (formerly S4-46)
5. [R27 — Simplicial critic stability](High/R27-averager-head/README.md)

## Medium · retain for targeted follow-up

- [R25 — Weight decay as a value prior](Medium/R25-weight-decay-prior/README.md)
- [R11 — Forgetting how to fail](Medium/R11-forgetting-how-to-fail/README.md) with [R17 — Replay decorrelation](Medium/R11-forgetting-how-to-fail/R17-decorrelation/README.md)
- [R7 — Fork test](Medium/R7-fork-test/README.md) with [R9 — Rescue window](Medium/R7-fork-test/R9-rescue-window/README.md)
- [R3 — Preprocessing and offline evaluation](Medium/R3-fictional-mdp/README.md) with [R2 — Falsification tests](Medium/R3-fictional-mdp/R2-falsify-ope/README.md) and a comparison from [archived R1](dead_ends/R1-timing-sensing-ope/README.md)
- [R31 — Off-policy TD divergence](Medium/R31-td-divergence/README.md) (formerly N1-1)
- [R8 — Mixing barrier](Medium/R8-mixing-barrier/README.md)
- [R16 — Huber risk](Medium/R16-huber-risk/README.md)

## Low · revisit after redesign

The [Low index](Low/README.md) lists all 12 projects and preserves the previous shelving notes. It includes R13–R15, R23 and the following renamed studies:

- T1 → [R32](Low/R32-generative-policy/README.md), T3 → [R34](Low/R34-reset-plasticity/README.md)
- L1-29 → [R35](Low/R35-pathwise-vs-ppo/README.md), S3-27 → [R36](Low/R36-sobolev-critic/README.md), S4-1 → [R37](Low/R37-td-stability-edge/README.md)
- CV1 → [R38](Low/R38-zoom-dead-ends/README.md), CV2 → [R39](Low/R39-grpo-sees-or-talks/README.md), CV3 → [R40](Low/R40-test-time-rl-prior/README.md)

## Dead ends · outside the rankings

The [archive](dead_ends/README.md) contains R1 (timing and sensing), R10 (critic lag) and R18 (value-error yardstick).

## Naming and reproducibility

Keep R numbers stable when changing tiers. The next unused ID above the current series is R41. Historical proposal IDs, script names and recorded outputs retain their original identifiers so older commands and logs remain interpretable.

The [shared probes](../other/utilities/probes/README.md) are diagnostic scripts for R30, R31 and R37, not a separate study.
