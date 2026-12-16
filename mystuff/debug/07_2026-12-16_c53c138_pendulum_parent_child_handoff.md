# Pendulum C-JEPA Parent/Child Masking — Handoff

> **Snapshot:** Content written `2026-12-16` at commit `c53c138` (`2026-12-16T20:03:40Z`, merged via PR #5 `e9b30ab` on `2026-12-16`; previously `mystuff/debug/pendulum_parent_child_handoff.md`).
> - **Commit / checkout note:** The training run documented here was launched from an older local checkout that lacked `scripts/pendulum/infer_causal_slots.py` and the `causal:` block in `configs/config_train_causal_clevrer_slot.yaml`, which is why it used an inline Python fallback and `+causal.*` Hydra overrides. On `main` at `e9b30ab` (after PR #2 `5465468` and PR #3 `04e593d`), both the helper script and the `causal:` YAML keys are present—drop the leading `+` when overriding existing keys (`causal.mask_mode=causal_child`, `"causal.causal_roles_path='${ROLEPATH}'"`) or use `++` to handle both old and new configs.

This is an experiment handoff for continuing the Pendulum C-JEPA parent/child masking run. It records the commands, paths, observed results, and unresolved caveats discussed so far. It is an experiment note, not a claim that the inferred graph is ground-truth causality.

## Current status (last user report)

The training command has successfully started after fixing a missing checkpoint directory. The latest output reported:

- Training samples: `348000`; validation samples: `87000`.
- Device: `cuda:0`; DDP disabled.
- Epoch 1 at `200 / 10875` batches, loss about `0.0413`, future loss about `0.0218`.
- W&B is offline; this run's local log directory was `wandb/offline-run-20261216_140002-xbkcn41p`.
- Training was configured for 30 epochs.

**Do not launch a duplicate run while this one is active.** Check its tmux session/log first. The ALE warning (`ale-py not found`) is unrelated to Pendulum training and is not the error that stopped the earlier run.

## Paths on the user's machine

```bash
REPO="$HOME/Downloads/cjepa"
OUT="$HOME/Downloads/pendulum_output"
EXT="$OUT/model/pendulum-videosaur-20261022-194905/extraction"
```

Inputs confirmed present:

```text
$EXT/pendulum_videosaur_4slots_step=100000.pkl
$EXT/pendulum_intervened_4slots_step=100000.pkl
$OUT/intervened/index_intervention.csv
```

The top-level `~/Downloads/model/clevrer-videosaur-...` is a separate model directory; this experiment uses the Pendulum run below `pendulum_output/model/`.

## What the mask experiment means

C-JEPA hides selected slot-history entries (the initial history anchor at `t=0` remains visible) and predicts the missing representations and future. In `causal_child` mode the supplied graph determines which slots are parents and which are eligible children: parent context stays available while child slots are masked. With `num_masked_slots=1`, one eligible child slot is masked per sample. This experiment does **not** enable a graph-constrained attention mask; its causal intervention is the parent/child choice of masked slots.

A later, separate ablation can add a sparse history hint to some masked children with `causal.child_reveal_frames=1`. Keep that off in the first run so the graph-aware mask is tested by itself.

## Inferred roles file

The user's `main` checkout did not contain `scripts/pendulum/infer_causal_slots.py`, and the shell was on `main` rather than the Arena working branch. The roles file was therefore created with an inline Python fallback that uses paired original/intervened slot differences. No source helper was restored. The local checkout also showed modified third-party submodules (`src/third_party/nerv`, `stable-pretraining`); do not reset/clean those as part of this experiment.

The generated file is:

```text
$EXT/causal_roles_pendulum.json
```

The fallback considered frames `[96, 160)`, ordered active slot changes by onset, and assigned the earliest-changing active slot as the single parent, with remaining active slots as children. It matched all `240` intervention rows (`skipped_rows: 0`). Reported counts:

```text
parent slot counts: 0=50, 1=78, 2=55, 3=57
child slot counts:  0=190, 1=162, 2=185, 3=183
```

These totals mean one inferred parent and three children per video. Counts spread across slot IDs are expected when slot indices are not globally semantic across videos. This is a heuristic: earliest-changing latent is being treated as parent; it is **not proof** of a physical causal parent. The current JSON combines the intervention rows rather than reporting separate role models by intervention type. Inspect example per-video scores/overlays and treat results as exploratory.

## Training configuration and recovery history

An initial attempt failed while saving its first checkpoint because `$HOME/.stable_worldmodel_parentchild` did not exist. The directory was then created with:

```bash
mkdir -p "$HOME/.stable_worldmodel_parentchild"
```

The later attempt successfully began training. The local Hydra config did not define a `causal` section, so the command had to add those keys with `+` overrides. The successful command was:

```bash
cd "$HOME/Downloads/cjepa"
OUT="$HOME/Downloads/pendulum_output"
EXT="$OUT/model/pendulum-videosaur-20261022-194905/extraction"

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cudnn/lib:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export WANDB_MODE=offline
export PYTHONPATH="$(pwd)"
export HYDRA_FULL_ERROR=1
export SLOTPATH="$EXT/pendulum_videosaur_4slots_step=100000.pkl"
export ROLEPATH="$EXT/causal_roles_pendulum.json"

python src/train/train_causalwm_from_clevrer_slot.py \
    cache_dir="$HOME/.stable_worldmodel_parentchild" \
    output_model_name="pendulum_cjepa_parentchild" \
    dataset_name="pendulum" \
    num_workers=4 \
    batch_size=32 \
    trainer.max_epochs=30 \
    num_masked_slots=1 \
    predictor_lr=5e-4 \
    dinowm.history_size=6 \
    dinowm.num_preds=10 \
    frameskip=1 \
    videosaur.NUM_SLOTS=4 \
    videosaur.SLOT_DIM=128 \
    predictor.heads=8 \
    "embedding_dir='${SLOTPATH}'" \
    +causal.mask_mode=causal_child \
    "+causal.causal_roles_path='${ROLEPATH}'"
```

Expected checkpoint location pattern:

```text
$HOME/.stable_worldmodel_parentchild/pendulum_cjepa_parentchild_epoch_<N>_predictor.ckpt
```

The earlier failed save happened before the parent directory existed, so that attempt did not produce a usable checkpoint. The later successful run started fresh. Verify checkpoints and logs before deciding to resume or rerun:

```bash
ls -lt "$HOME/.stable_worldmodel_parentchild"/*pendulum_cjepa_parentchild*.ckpt
```

## Suggested next steps after training

1. Let the active 30-epoch run finish. Save its terminal/tmux log and list the checkpoints. Use the actual best/latest epoch file; do not assume epoch 30 is best.
2. Compare against the ordinary Pendulum C-JEPA baseline using the same data, seed/settings where possible, and evaluation split. Record mask settings and checkpoint path with each result.
3. Roll out slots with the selected checkpoint and evaluate both slot future error and ALOE VQA separately. Do not conflate slot MSE with multiple-choice accuracy.
4. For an `OBS_FRAMES` sweep (e.g. 96, 100, 128), compare multiple-choice results on the same questions/checkpoint. Report both the intended common absolute post-intervention window and the forecast horizon, since evaluating `[obs:160]` changes the horizon across OBS settings.
5. Only after the no-reveal parent/child run is evaluated, do a separate `child_reveal_frames=1` ablation. Change one factor at a time.

The Arena checkout contains additional Pendulum helper scripts, but the user's local `main` checkout previously lacked the role-inference helper. Before relying on any such script locally, check that it exists in that checkout; do not assume files in another working tree are present there.
