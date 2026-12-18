# Low likelihood · RLC

These projects need a different experiment, a correction, or stronger evidence before submission. The verdict in each project's `results/` scores its original test; this grouping doesn't change it. Run each project from its own directory. [All RL projects](../README.md)

## Revisit after a redesign

- [R13 — Mismatch coefficient](R13-mismatch-coefficient/README.md)
- [R14 — Churn and exploration](R14-churn-exploration/README.md)
- [R15 — Multi-step bias](R15-nstep-bias/README.md)
- [R23 — Categorical support and myopia](R23-vmax-myopia/README.md)
- [R38 — Sequential zoom](R38-zoom-dead-ends/README.md) (CV1)
- [R39 — GRPO perception versus reasoning](R39-grpo-sees-or-talks/README.md) (CV2)

## Shelved: needs a different experiment

- [R32 — Generative policies](R32-generative-policy/README.md) (T1, INCONCLUSIVE): the point-mass tasks did not reproduce the mean flow-policy advantage. Establish the gap before trying to explain it.
- [R34 — Reset plasticity](R34-reset-plasticity/README.md) (T3, INCONCLUSIVE): the positive control failed and the resets did not improve late learning. Validate the probe first.
- [R40 — Test-time RL prior](R40-test-time-rl-prior/README.md) (CV3, KILLED): the synthetic classifier did not show the predicted monotone harm, and the gate lost to confidence. No VLM was tested.

## Supported pilots, not in active development

- [R35 — Pathwise updates vs. PPO](R35-pathwise-vs-ppo/README.md) (L1-29)
- [R36 — Sobolev critics](R36-sobolev-critic/README.md) (S3-27)
- [R37 — TD and the edge of stability](R37-td-stability-edge/README.md) (S4-1)

The [shared probes](../../other/utilities/probes/README.md) include follow-up checks for R37. The versions used by [R31](../Medium/R31-td-divergence/README.md) remain in that project.
