# Experiment Results (`mystuff`)

Concise summary of exploratory experiment results for this fork. All numbers below are **exploratory lab notes** tied to the git commit where they were recorded, not validated benchmark claims.

- **Dated debug notes, full pipelines, raw logs, & compatibility timeline:** [`debug/README.md`](debug/README.md)
- **VideoSAUR YAML configs:** [`config/`](config/)

> **Reproducibility caveat (`2026-12-16`):** PR #3 (`04e593d`, merging `b5c5ea3` and `87ec970`) changed default masking to `per_sample`, excluded the `t=0` anchor from masked-history loss, and fixed the multi-frame rollout loop. Results dated before `2026-12-16` were collected under the earlier defaults (pass `legacy_shared_mask=true`, `legacy_include_anchor_loss=true`, and `rollout.legacy_rollout_loop=true` to compare). PR #2 (`5465468`) added `causal.*` masking and `scripts/pendulum/infer_causal_slots.py`; PR #4 (`7cdbd83`) added `scripts/pendulum/compare_obs_frames_mc.py`.

---

## 1. Pendulum — Parent/Child Masking (In Progress)

Source: [`debug/07_2026-12-16_c53c138_pendulum_parent_child_handoff.md`](debug/07_2026-12-16_c53c138_pendulum_parent_child_handoff.md) (`2026-12-16`, `c53c138` / PR #5 `e9b30ab`)

- **Heuristic roles** (onset order over frames `[96, 160)` on `240` intervention rows, `0` skipped; not proof of physical causality): 1 parent + 3 children per video — parent slot counts `0=50, 1=78, 2=55, 3=57`; child slot counts `0=190, 1=162, 2=185, 3=183`.
- **Training status** (`causal_child`, `num_masked_slots=1`, `child_reveal_frames=0`, `30` epochs configured, `348,000` train / `87,000` val samples, `wandb/offline-run-20261216_140002-xbkcn41p`): **Epoch 1, `200 / 10875` batches** — loss `~0.0413`, future loss `~0.0218`. No final rollout or VQA evaluation yet.

---

## 2. Pendulum — Intervention $L_{\text{future}}$ (Slot MSE)

Source: [`debug/06_2026-12-02_94a3956_pendulum_pipeline.md`](debug/06_2026-12-02_94a3956_pendulum_pipeline.md) (`2026-12-02`, `94a3956`, **pre-PR #3**)  
Setup: 4-slot VideoSAUR (`step=100000`), C-JEPA predictor (`pendulum_cjepa_100k`, `lr=5e-4`, `num_masked_slots=1`, `history_size=6`, `num_preds=10`; `epoch_7_predictor.ckpt` referenced in script).

### No-Intervention Baseline vs. Intervened (`OBS_FRAMES=128`, frames `128–159`)

| Intervention | $n$ | No intervention MSE | Intervened MSE | $\Delta$ (Shift − Orig) |
|---|---:|---:|---:|---:|
| `light_shift` | 120 | `0.005539 ± 0.002730` | `0.050850 ± 0.021201` | `+0.045311` |
| `torque_push` | 120 | `0.005475 ± 0.002883` | `0.020160 ± 0.003348` | `+0.014685` |

### `OBS_FRAMES` Sweep on `intervened/` (MSE over `[obs:160]`)

*Note: evaluating `[obs:160]` mixes forecast horizons (`64`, `60`, and `32` frames). The `obs=128` column comes from the Step 7.3 sweep run and differs slightly from Step 6.3 above.*

| Intervention | `obs=96` (`96..159`) | `obs=100` (`100..159`) | `obs=128` (`128..159`) |
|---|---:|---:|---:|
| `torque_push` | `0.038855 ± 0.007391` | `0.035007 ± 0.007482` | `0.020461 ± 0.003451` |
| `light_shift` | `0.049945 ± 0.016218` | `0.053721 ± 0.016729` | `0.052986 ± 0.022406` |

---

## 3. Pendulum — Earlier C-JEPA & ALOE VQA (No Intervention)

Source: [`debug/05_2026-11-11_dba42e0_pendulum_wandb_aloe_notes.md`](debug/05_2026-11-11_dba42e0_pendulum_wandb_aloe_notes.md) (`2026-11-11`, `dba42e0`, **pre-PR #3**)

- **C-JEPA training** (`offline-run-20261111_113727-w8a3kgko`, epochs 1–4): `train/epoch_loss` `0.009843` → `0.003866`; `val/loss_future` `0.009927` → `0.009380`.
- **ALOE VQA** (`aloe_pendulum_cjepa100k_ep4`, rolled-out frames `128–159`, `max_n_objects=3`, 2,400 train / 600 val scenes):

| Metric | Accuracy |
|---|---:|
| Descriptive | `76.25%` |
| Explanatory | `98.00%` |
| Predictive | `82.50%` |
| Counterfactual | `97.08%` |
| **Overall Multiple-Choice** | **`92.53%`** |

- **Detached-shadow variant** (`pendulum_cjepa_6k`, epochs 1–3): `Val Loss` `0.0078` → `0.0075` → `0.0074`.

---

## 4. Push-T — Training & CEM Planning

Source: [`debug/01_2026-10-05_8d29fa6_pusht_and_env_setup.md`](debug/01_2026-10-05_8d29fa6_pusht_and_env_setup.md) (`2026-10-05`, `8d29fa6`, **pre-PR #3**)

- **Predictor training** (`pusht_cjepa`, steps 0–24): `val/loss` `0.005252` → `0.003598`; `val/loss_future` `0.003017` → `0.002330` (min `0.002324` at step 22).
- **Planning evaluation** (seeds `0, 1, 2`; `50` episodes each = `150` total; `pusht_expert_train`, `horizon=5`, `receding_horizon=5`, `action_block=5`, `goal_offset_steps=25`):

| Policy | Successes | Success Rate (%) | Mean CEM Time (s) |
|---|---:|---:|---:|
| `pusht_videosaur_0` | `112 / 150` | `74.7 ± 10.1` | `837.2` |
| `pusht_videosaur_1` | `135 / 150` | `90.0 ± 3.46` | `827.9` |
| `pusht_videosaur_2` | `124 / 150` | `82.7 ± 5.0` | `831.0` |

---

## 5. Slot-Extraction Visual Reports

Standalone HTML explorers (open locally in a browser) and overlay scripts live under `debug/extraction_reports/`:

- Pendulum (4 slots): [`debug/extraction_reports/2026-10-23_86f5890_PENDULUM.html`](debug/extraction_reports/2026-10-23_86f5890_PENDULUM.html) (`2026-10-23`, `86f5890`)
- CLEVRER `step=100000` (7 slots): [`debug/extraction_reports/2026-10-23_86f5890_CLEVRER_videosaur_step100000.html`](debug/extraction_reports/2026-10-23_86f5890_CLEVRER_videosaur_step100000.html) (`2026-10-23`, `86f5890`)
- Overlay renderers: [`2026-10-28_4959534_pendulum_plot.py`](debug/extraction_reports/2026-10-28_4959534_pendulum_plot.py), [`2026-10-15_fa17c2f_clevrer_plot.py`](debug/extraction_reports/2026-10-15_fa17c2f_clevrer_plot.py)
