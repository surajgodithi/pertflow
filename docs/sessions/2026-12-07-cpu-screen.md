# 2026-12-07 (late night) — Noise ceiling, a better yardstick, and a CPU screen of three flow designs

Status: **done.** The screen's winner (conditioning dropout) works with the cheap latent-1 model, but
**fails as design D on the GPU**: `runs/d2000_dropout` was stopped at step ~3,800 (about 50 min, roughly
$1.60), worse than ridge, and even than no change, on `energy_distance` from step 1,000 on.

## What happened

- **Yardstick** (commit `7450570`): `scripts/evaluate.py` now writes `paired.csv` (per-knockdown
  differences from ridge, with 95% bootstrap intervals over knockdowns) and, with `--ceiling`,
  `ceiling.csv` (split-half noise ceiling). The code is `paired_differences` and `split_half_ceiling` in
  [evaluation.py](../../src/pertflow/evaluation.py). `train.keep_every` keeps `step_<n>.pt` so a run's
  trajectory can be scored with the full yardstick. [configs/screen.yaml](../../configs/screen.yaml) is the
  screen's control: the cheap model (`tokenizer: latent`, `n_latent_tokens: 1`), ESM2-conditioned
  correction to the ridge drift, 10,000 steps, about 10 min on 2–3 laptop threads.
- **Screen:** I specced each variant and three agents implemented and ran them in separate worktrees, on
  real data, laptop CPU only. Every run uses the same seed and batches as the control. Each was scored at
  steps 2,500, 5,000 and 10,000 on **all 183 validation knockdowns × up to 200 cells**.
  - **A**: `model.pert_encoding: none | none_time`. f gets no knockdown information, only constant
    context tokens or the time vector. Branch `worktree-agent-a619272ae5e5b6443`.
  - **B**: `model.pert_encoding: drift | drift_ln`. f is conditioned on ridge's own prediction d(p),
    scaled by its RMS, in place of ESM2. Branch `worktree-agent-a5b6b98b328fbb8c5`.
  - **C**: `model.cond_dropout: 0.5`. During training each cell's knockdown conditioning is replaced by a
    learned null with probability 0.5. Variants: alone, with `lr: 1e-4`, and with `weight_decay: 0.1`.
    Branch `worktree-agent-a6140cc99ad257c43`.

## Results

### Yardstick (val, 183 knockdowns, ≤200 cells; `evaluate.py runs/yardstick --baselines-only --config configs/d2000.yaml --split val --ceiling`)

| | pearson_delta | pearson_delta_de | mse_de | energy_distance |
|---|---|---|---|---|
| ridge | 0.169 | 0.338 | 0.0855 | 0.563 |
| mean shift | 0.125 | 0.263 | 0.0946 | 0.609 |
| no change | 0.003 | −0.001 | 0.1067 | 0.657 |
| *strongest quarter: ridge / mean shift* | *0.354 / 0.255* | *0.609 / 0.506* | *0.227 / 0.255* | *1.303 / 1.456* |

Mean shift minus ridge, paired: `pearson_delta` −0.044 [−0.058, −0.031]; `energy_distance` +0.046
[+0.026, +0.068]. So ridge > mean shift is real. The old 32 × 64 numbers (0.114 vs 0.072) were noisy
and biased down, and `energy_distance` falls with more cells (ridge 0.724 at 64 cells, 0.563 at 200).
Only paired comparisons at the same settings mean anything.

**Noise ceiling of pearson_delta** (mean over knockdowns):

| | all | strongest quarter |
|---|---|---|
| split-half r (halves of the ≤200 scored cells) | 0.368 | 0.765 |
| ceiling, matched noise (Spearman–Brown 2r/(1+r)) | **0.473** | **0.860** |
| ceiling, noise-free prediction (√ of the above) | 0.635 | 0.926 |
| split-half r at 32 cells per half (171 knockdowns) | 0.262 | 0.636 |
| split-half r at 64 cells per half (96 knockdowns) | 0.400 | 0.794 |

Every predictor here moves a matched sample of control cells, so it pays the same sampling noise as the
truth. The realistic ceiling is therefore 0.47 overall (0.86 on the strongest quarter). Ridge reaches
0.169, about a third of it (0.354 vs 0.86 on the strongest quarter, about 40%). There is real headroom
on means, but none of it is reachable from a weak conditioning signal.

### Screen (val, 183 knockdowns, ≤200 cells; `evaluate.py runs/screen_<v> --split val --checkpoint step_<n>.pt`)

Δ = flow minus ridge, paired, [95% interval]. For `pearson_delta` higher is better; for `mse_de` and
`energy_distance` lower is better.

| run | step | pearson_delta | Δ pearson_delta | Δ pearson_delta_de | Δ mse_de | Δ energy_distance | Δ energy_distance, strongest quarter |
|---|---|---|---|---|---|---|---|
| control (ESM2) | 2500 | 0.156 | −0.013 [−0.017, −0.009] | −0.022 [−0.033, −0.010] | +0.0007 [−0.0001, +0.0015] | −0.013 [−0.019, −0.007] | −0.043 [−0.062, −0.025] |
| control | 5000 | 0.158 | −0.012 [−0.020, −0.004] | −0.040 [−0.058, −0.022] | −0.0000 [−0.0018, +0.0016] | −0.011 [−0.024, +0.003] | −0.035 [−0.079, +0.007] |
| control | 10000 | 0.161 | −0.008 [−0.023, +0.006] | −0.054 [−0.090, −0.019] | +0.0000 [−0.0041, +0.0041] | +0.024 [−0.017, +0.070] | −0.007 [−0.149, +0.164] |
| A none | 2500 | 0.160 | −0.009 [−0.013, −0.005] | −0.022 [−0.032, −0.011] | +0.0005 [−0.0002, +0.0013] | −0.007 [−0.014, −0.001] | −0.045 [−0.063, −0.029] |
| A none | 5000 | 0.160 | −0.009 [−0.014, −0.005] | −0.019 [−0.030, −0.009] | +0.0003 [−0.0006, +0.0012] | −0.009 [−0.016, −0.003] | −0.039 [−0.061, −0.019] |
| A none | 10000 | 0.159 | −0.010 [−0.016, −0.005] | −0.024 [−0.038, −0.010] | +0.0002 [−0.0012, +0.0015] | −0.004 [−0.014, +0.005] | −0.031 [−0.066, −0.001] |
| A none_time | 5000 | 0.160 | −0.010 [−0.014, −0.005] | −0.020 [−0.031, −0.009] | +0.0003 [−0.0006, +0.0012] | −0.009 [−0.016, −0.003] | −0.039 [−0.061, −0.018] |
| B drift | 2500 | 0.166 | −0.003 [−0.007, −0.000] | −0.012 [−0.021, −0.003] | −0.0008 [−0.0018, +0.0001] | −0.017 [−0.026, −0.009] | −0.074 [−0.100, −0.051] |
| B drift | 5000 | 0.164 | −0.005 [−0.013, +0.002] | −0.023 [−0.039, −0.007] | −0.0009 [−0.0028, +0.0008] | −0.017 [−0.030, −0.004] | −0.059 [−0.101, −0.019] |
| B drift | 10000 | 0.157 | −0.012 [−0.027, +0.001] | −0.051 [−0.082, −0.022] | +0.0005 [−0.0025, +0.0035] | +0.015 [−0.015, +0.047] | +0.001 [−0.096, +0.104] |
| B drift_ln | 2500 | 0.161 | −0.009 [−0.012, −0.005] | −0.019 [−0.030, −0.008] | +0.0001 [−0.0008, +0.0010] | −0.015 [−0.023, −0.008] | −0.061 [−0.085, −0.039] |
| B drift_ln | 10000 | 0.162 | −0.007 [−0.022, +0.007] | −0.054 [−0.089, −0.020] | +0.0010 [−0.0021, +0.0040] | +0.018 [−0.012, +0.053] | −0.008 [−0.103, +0.100] |
| **C p=0.5** | **2500** | **0.168** | **−0.001 [−0.003, +0.002]** | **−0.007 [−0.015, +0.002]** | **−0.0010 [−0.0018, −0.0002]** | **−0.015 [−0.022, −0.007]** | **−0.077 [−0.096, −0.058]** |
| C p=0.5 | 5000 | 0.158 | −0.012 [−0.018, −0.006] | −0.033 [−0.048, −0.019] | +0.0002 [−0.0013, +0.0015] | −0.015 [−0.026, −0.005] | −0.050 [−0.086, −0.017] |
| C p=0.5 | 10000 | 0.157 | −0.013 [−0.027, +0.000] | −0.061 [−0.096, −0.028] | +0.0003 [−0.0036, +0.0041] | +0.014 [−0.021, +0.050] | −0.016 [−0.137, +0.115] |
| C p=0.5, lr 1e-4 | 2500 | 0.164 | −0.005 [−0.008, −0.003] | −0.010 [−0.017, −0.002] | −0.0004 [−0.0011, +0.0002] | −0.013 [−0.020, −0.007] | −0.060 [−0.078, −0.044] |
| C p=0.5, lr 1e-4 | 5000 | 0.166 | −0.004 [−0.007, +0.000] | −0.015 [−0.024, −0.005] | −0.0012 [−0.0025, −0.0001] | −0.017 [−0.027, −0.007] | −0.078 [−0.109, −0.050] |
| C p=0.5, lr 1e-4 | 10000 | 0.159 | −0.010 [−0.021, +0.000] | −0.052 [−0.075, −0.030] | −0.0009 [−0.0038, +0.0017] | −0.001 [−0.026, +0.022] | −0.051 [−0.137, +0.033] |
| C p=0.5, wd 0.1 | 2500 | 0.168 | −0.001 [−0.004, +0.001] | −0.007 [−0.016, +0.001] | −0.0009 [−0.0018, −0.0002] | −0.014 [−0.022, −0.007] | −0.076 [−0.095, −0.058] |
| C p=0.5, wd 0.1 | 5000 | 0.158 | −0.011 [−0.017, −0.005] | −0.032 [−0.047, −0.019] | +0.0002 [−0.0013, +0.0015] | −0.015 [−0.026, −0.005] | −0.049 [−0.084, −0.019] |
| C p=0.5, wd 0.1 | 10000 | 0.156 | −0.014 [−0.028, −0.001] | −0.063 [−0.096, −0.032] | +0.0002 [−0.0036, +0.0038] | +0.011 [−0.023, +0.048] | −0.015 [−0.138, +0.121] |

Final train loss was about 0.236 for every run; the loss does not tell the variants apart.

**Reading:**

- **Every variant beats ridge on `energy_distance` early and loses it by step 10,000**, while
  `pearson_delta_de` falls steadily. The decay is the same memorisation seen on the GPU, and it happens
  even with no knockdown conditioning at all (A), though A decays least. So part of the damage comes from
  f's shared, unconditioned component, not only from the knockdown-specific part.
- **C p=0.5 at step 2,500 is the only checkpoint that meets the win rule**: it ties ridge on every mean
  metric (`mse_de` slightly better) and beats it on `energy_distance` (−0.015 overall, −0.077 on the
  strongest quarter). B drift at 2,500 is close but loses slightly on means. C with lr 1e-4 holds up
  longest: at 5,000 it is within noise on `pearson_delta` and gives the best `energy_distance` (−0.017).
  Weight decay 0.1 changes nothing measurable (C wd 0.1 matches C to three decimals).
- The gains are small: about 3% of ridge's `energy_distance`, 10–20× smaller than the
  ridge-vs-no-change gap. Picking a checkpoint by validation and reporting on validation is optimistic,
  but equally so for every variant.

### GPU: design D + conditioning dropout (`configs/d2000_dropout.yaml`, 2026-12-08 00:06–00:46 PT)

Scored on all 183 val knockdowns with **≤100 cells** (≤200 was too slow beside training) and `--ode-steps 10`.
Ridge on this setting: `pearson_delta` 0.136, `energy_distance` 0.625; no change 0.718.

| step | pearson_delta | Δ pearson_delta | Δ pearson_delta_de | energy_distance | Δ energy_distance | Δ energy_distance, strongest quarter |
|---|---|---|---|---|---|---|
| 1000 | 0.121 | −0.015 [−0.019, −0.011] | −0.030 [−0.039, −0.021] | 0.771 | +0.146 [+0.125, +0.168] | +0.282 [+0.225, +0.339] |
| 2000 | 0.058 | −0.078 [−0.092, −0.065] | −0.097 [−0.121, −0.070] | 0.991 | +0.365 [+0.343, +0.387] | +0.319 [+0.254, +0.383] |

train.py's own check at step 2,500 (32 × 64): `pearson_delta` 0.051, `energy_distance` 0.823 (ridge 0.114 / 0.724).
Loss 0.157 at 2,400, versus 0.236 for latent-1 on the CPU: the gene-token model fits the training cells far
better and generalises far worse. **The cell-level spread that latent-1 gets right, design D gets wrong
within 1,000 steps.** This matches the earlier ridge-drift GPU run (`energy_distance` 0.774 vs ridge 0.724
at step 5,000). So the failure belongs to the gene tokenizer at this data size, not to the conditioning.

## Decisions and why

- **Paired, full-val yardstick.** The 32 × 64 in-loop validation cannot separate differences of 0.01.
  The paired intervals over 183 knockdowns can.
- **Ceiling reported as matched-noise Spearman–Brown**, because the predictors carry control-sample noise
  just as the truth carries perturbed-sample noise.
- **Winner: `model.cond_dropout: 0.5`**, merged (`6b62d87`). For the GPU run it is paired with
  `lr: 1e-4`, because that setting kept the gain over two checkpoints (2,500 and 5,000), not one, so a
  checkpoint inside the window is easier to catch. The win only holds early, so the run keeps a checkpoint
  every 1,000 steps and scores each with the full yardstick.
- A (`none`) and B (`drift`) are not merged. Their switches stay on branches
  `worktree-agent-a619272ae5e5b6443` and `worktree-agent-a5b6b98b328fbb8c5`.
- `ec2.sh push` now skips `.claude/` (the agents' worktrees live there).
- **Stopped the GPU run at ~3,800 steps** (Suraj had delegated the call overnight). Every screen run only
  got worse with steps, and design D was already far below ridge at the first two checkpoints.
- **Scoring beside training is too slow for design D**: one ≤200-cell yardstick pass did not finish in 13 min
  and cut training from 423 to 179 cells/s. Use ≤100 cells and every 2,000 steps, or score after training.

## What broke

- The agent for B first launched its run script before its configs existed. It reran cleanly.
- `train.py`'s in-loop `val_energy_distance` (32 × 64) moves the opposite way from the full yardstick at
  some steps. Do not use it to pick checkpoints.

## State

- Pushed: `7450570` (yardstick, `configs/screen.yaml`, `train.keep_every`), `6b62d87` + `c89203f`
  (`cond_dropout` and its screen configs), `ee7e5ab` ([configs/d2000_dropout.yaml](../../configs/d2000_dropout.yaml)).
- `runs/d2000_dropout`: laptop has the logs and `eval_val_1000/2000` (no checkpoints). The instance disk has
  `step_1000/2000/3000.pt`, `last.pt` and `best.pt`, plus `~/pertflow/score.sh` and `status.py` (not in the repo).
  Instance `i-037c99370340e16d4` **stopped** at 00:55 PT.
- Local only (gitignored): `runs/yardstick/eval_val/`, `runs/screen_*` (checkpoints at 2.5k / 5k / 7.5k / 10k,
  scored at 2.5k / 5k / 10k). Per-agent notes are in the session notes folder (`screen-A.md`, `screen-B.md`,
  `screen-C.md`).
- The test split has not been touched.

## Next

1. **Decision for Suraj: what goes in the write-up as "the model".** The only configuration that beats
   ridge on `energy_distance` while tying it on means is latent-1 + conditioning dropout at an early checkpoint
   (`runs/screen_C_p50`, step 2,500; CPU-trained). Design D does not, in two GPU runs. An honest framing:
   ridge for the means, plus a small flow (latent-1) for the cell-level shape, with design D as a negative
   ablation.
2. Cheap CPU checks before any more GPU: `n_latent_tokens: 64` with dropout (does the latent model keep the
   gain as it grows toward D?), and B + C together (drift-conditioned and dropout).
3. The test split is untouched. Score the chosen configuration on test once, at the end.
