# Debug Notes, Runbooks, & Archived Logs

This folder holds all dated experiment runbooks, handoffs, troubleshooting notes, raw terminal dumps, and slot-extraction visualization artifacts (including everything previously in `mystuff/dump/` and the long Pendulum pipeline previously in `mystuff/README.md`).

For the short summary of recorded results, see [`mystuff/README.md`](../README.md).

## Naming Convention

Files are stamped with the **UTC date and 7-char git commit when their content was last written or updated** (not when a file was merely moved untouched, such as the `7c73a5f` relocation into `mystuff/dump/`):

- **Notes & runbooks:** `NN_YYYY-MM-DD_<commit>_<topic>.md`
  - `NN` is a 2-digit chronological index so same-day entries (e.g., `02`–`04` on `2026-10-23`) sort in exact UTC commit order without needing to renumber earlier files.
- **Extraction reports & overlay scripts:** `extraction_reports/YYYY-MM-DD_<commit>_<name>.<ext>`

When adding a new note, increment `NN`, include the UTC date and base/authoring commit SHA in the filename, and add a short `> **Snapshot:**` block at the top (plus a row in the table below).

## Notes & Runbooks (`01`–`07`)

| # | Date (UTC) | Content Commit | File | Previous Location | Summary & Notes |
|---:|---|---|---|---|---|
| 01 | `2026-10-05` | `8d29fa6` | [`01_2026-10-05_8d29fa6_pusht_and_env_setup.md`](01_2026-10-05_8d29fa6_pusht_and_env_setup.md) | `mystuff/dump/prev_exp.md` (lines 1–350; orig. `mystuff/exp.md`, restored `e4d19ff`) | Push-T training/eval logs (`pusht_videosaur_{0,1,2}`), MKL/PyTorch/submodule env fixes, `custom_models/__init__.py` notes, Miniconda setup. Pre-PR #3. |
| 02 | `2026-10-23` | `ac5f3ad` | [`02_2026-10-23_ac5f3ad_clevrer_pipeline.md`](02_2026-10-23_ac5f3ad_clevrer_pipeline.md) | `mystuff/dump/clevrer_README.md` (orig. `mystuff/clevrer_README.md`, moved `7c73a5f`) | CLEVRER download, WebDataset sharding, VideoSAUR training, overlay rendering, slot extraction. Update `clevrer_plot.py` path in Step 4. |
| 03 | `2026-10-23` | `6c51fcb` | [`03_2026-10-23_6c51fcb_pendulum_finetune_videosaur.md`](03_2026-10-23_6c51fcb_pendulum_finetune_videosaur.md) | `mystuff/dump/prev_exp.md` (orig. `mystuff/finetune_videosaur.md`, merged `1ec7d57`) | Fine-tuning Pendulum VideoSAUR from the official CLEVRER checkpoint via `model.load_weights`. Update `pendulum_plot.py` path in Step 3. |
| 04 | `2026-10-23` | `8a865ff` | [`04_2026-10-23_8a865ff_blue_pendulum_videosaur.md`](04_2026-10-23_8a865ff_blue_pendulum_videosaur.md) | `mystuff/dump/prev_exp.md` (orig. `mystuff/blue_pendulum_README.md`, merged `119009c`) | Blue Pendulum dataset, VideoSAUR training, and slot extraction (plus commented-out C-JEPA draft). Update `pendulum_plot.py` path; Step 2 `OUT` differs from intro/Step 3. |
| 05 | `2026-11-11` | `dba42e0` | [`05_2026-11-11_dba42e0_pendulum_wandb_aloe_notes.md`](05_2026-11-11_dba42e0_pendulum_wandb_aloe_notes.md) | `mystuff/dump/README.md` (verbatim snapshot of `mystuff/README.md` at `dba42e0`) | Raw terminal dump: offline W&B parser, epochs 1–4 losses, ALOE `max_n_objects=4->3` fix & VQA accuracies, detached-shadow `pendulum_cjepa_6k` epochs 1–3. Pre-PR #3. |
| 06 | `2026-12-02` | `94a3956` | [`06_2026-12-02_94a3956_pendulum_pipeline.md`](06_2026-12-02_94a3956_pendulum_pipeline.md) | `mystuff/README.md` (consolidated `7c73a5f`..`94a3956`) | Full Pendulum C-JEPA pipeline (Steps 1–7): deps, VideoSAUR, checkpoint archiver, extraction, C-JEPA, combined-vocab ALOE, intervention $L_{\text{future}}$, `OBS_FRAMES` sweep, cautions. Pre-PR #2/#3/#4. |
| 07 | `2026-12-16` | `c53c138` | [`07_2026-12-16_c53c138_pendulum_parent_child_handoff.md`](07_2026-12-16_c53c138_pendulum_parent_child_handoff.md) | `mystuff/debug/pendulum_parent_child_handoff.md` (PR #5 `e9b30ab`) | Active Pendulum parent/child masking handoff (`causal_child`, heuristic roles, run recovery, next steps). On `main` at `e9b30ab`, `causal.*` keys already exist (drop leading `+` or use `++`). |

## Extraction Reports & Overlay Scripts

| Date (UTC) | Content Commit | File | Previous Location | Notes |
|---|---|---|---|---|
| `2026-10-15` | `fa17c2f` | [`extraction_reports/2026-10-15_fa17c2f_clevrer_plot.py`](extraction_reports/2026-10-15_fa17c2f_clevrer_plot.py) | `mystuff/dump/extraction_reports/clevrer_plot.py` | Renders CLEVRER MP4 with 7-slot VideoSAUR overlays. |
| `2026-10-23` | `86f5890` | [`extraction_reports/2026-10-23_86f5890_CLEVRER_videosaur_step100000.html`](extraction_reports/2026-10-23_86f5890_CLEVRER_videosaur_step100000.html) | `mystuff/dump/extraction_reports/CLEVRER_videosaur_step100000.html` | Standalone HTML explorer (6 CLEVRER videos, 7 slots, ~5.8 MiB). |
| `2026-10-23` | `86f5890` | [`extraction_reports/2026-10-23_86f5890_PENDULUM.html`](extraction_reports/2026-10-23_86f5890_PENDULUM.html) | `mystuff/dump/extraction_reports/PENDULUM.html` | Standalone HTML explorer (6 Pendulum videos, 4 slots, ~5.1 MiB). |
| `2026-10-28` | `4959534` | [`extraction_reports/2026-10-28_4959534_pendulum_plot.py`](extraction_reports/2026-10-28_4959534_pendulum_plot.py) | `mystuff/dump/extraction_reports/pendulum_plot.py` | Renders Pendulum MP4 with 4-slot VideoSAUR overlays (created `fa17c2f`, updated `7fd59a9`, `4959534`). |

## Recent Changes & Potential Breakages

Use this timeline to check whether an older writeup matches the current codebase:

| Date (UTC) | Commit / PR | What Changed | Earlier Notes Affected |
|---|---|---|---|
| `2026-10-21` | `e8e67a1` (`34130d1`, PR #1) | Routed CLEVRER/Pendulum README outputs into `*_output` directories. | `01` (pre-PR #1 layout). |
| `2026-12-02` | `7c73a5f` | Moved legacy docs and `extraction_reports/` into `mystuff/dump/`. | `02`, `03`, `04`, `06` still show `mystuff/extraction_reports/*_plot.py` inside code blocks. |
| `2026-12-02` | `4245f59` | Committed `OBS_FRAMES = int(os.environ.get("OBS_FRAMES", 128))` to `src/train/train_causalwm_from_clevrer_slot.py`. | `06` Step 7.1 inline `replace(...)` patch is now a no-op. |
| `2026-12-16` | `5465468` (`b7f3060`, PR #2) | Added causal/parent-child/partial-hint/ratio masking, directed/temporal attention masks, `causal:` YAML block in `configs/config_train_causal_clevrer_slot.yaml`, and `scripts/pendulum/infer_causal_slots.py`. | `07` (`+causal.*` and inline role fallback were for a local checkout lacking PR #2). |
| `2026-12-16` | `7cdbd83` (`7045561`, PR #4) | Added deterministic `scripts/pendulum/compare_obs_frames_mc.py` and `src/custom_codes/obs_eval_utils.py`. | `06` Step 7.4 ad-hoc `method.validation_epoch` snippet (superseded for deterministic sweeps). |
| `2026-12-16` | `04e593d` (`b5c5ea3`, `87ec970`, PR #3) | Switched default masking to `per_sample`, excluded `t=0` anchor from masked-history loss, fixed multi-frame rollout loop, and integrated with PR #2 causal masking. | `01`, `04`, `05`, `06` (pass `legacy_shared_mask=true`, `legacy_include_anchor_loss=true`, and `rollout.legacy_rollout_loop=true` to reproduce older behavior). |
| `2026-12-16` | `e9b30ab` (`c53c138`, PR #5) | Added the Pendulum parent/child masking handoff and linked `mystuff/debug/` from root `README.md`. | Renamed to `07_2026-12-16_c53c138_pendulum_parent_child_handoff.md` in the reorganization below. |
| `2026-12-16` | Base `e9b30ab` (branch `arena/63278463-cjepa`) | Moved `mystuff/dump/` and the long `mystuff/README.md` pipeline into `mystuff/debug/` with `NN_YYYY-MM-DD_<commit>` prefixes, split `prev_exp.md` into `01`/`03`/`04`, shortened `mystuff/README.md` to results only, and updated references in `README.md` and `scripts/pendulum/compare_obs_frames_mc.py`. | All `mystuff/dump/*` paths removed; `mystuff/debug/pendulum_parent_child_handoff.md` renamed to `07_*`. |

## Reference Configs (`mystuff/config/`)

Kept in [`../config/`](../config/) with their original filenames so copy commands stay valid:

| File | Last Updated (UTC) | Commit | Sync Status vs. `src/third_party/videosaur/configs/videosaur/` |
|---|---|---|---|
| `clevrer_dinov2_hf.yml` | `2026-10-15` | `d737c8b` | Identical |
| `pendulum_dinov2_hf_1.yml` | `2026-11-04` | `ff841f1` | Identical to `pendulum_dinov2_hf.yml` |
| `pendulum_dinov2_hf.yml` | `2026-12-02` | `7c73a5f` | Adds `hf_dataset_id: jimchen2/pendulum-cjepa-3k-clevrer` |
| `bouncing_balls_hf.yml` | `2026-12-03` | `26349dd` | Identical |

## Earlier Deleted Notes (Git History Only)

These older files were already deleted prior to this reorganization and are not restored here; inspect them with `git show <commit>^:<path>` if needed:

- `mystuff/dump` (plain file, `d6f0009`..`d7d4475`, `2026-11-11`, removed in `7c73a5f`)
- `mystuff/pendulum_README.md` (last updated `074459e`, `2026-11-11`, removed in `82a737f` when merged into `mystuff/README.md`)
- `mystuff/whatever_writeup.md` (`fecc64a`, `2026-11-18`, removed in `82a737f`)
