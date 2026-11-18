### 1. Problems Encountered & Required Fixes

1. **Empty `train` Split in Extracted `.pkl` (`ValueError: num_samples=0`)**:
   * **Cause**: `jimchen2-pendulum-shift-2` only contained `README` files (no `.mp4`s), so `extract_videosaur.py` extracted `{'train': 0, 'val': 600}`.
   * **Fix**: Download the full dataset with `hf download` before running extraction.
2. **Rollout Tensor Shape Mismatch (`96` vs `128`)**:
   * **Cause**: `rollout_video_slots` in `src/train/train_causalwm_from_clevrer_slot.py` hardcodes `OBS_FRAMES = 128`. Slicing slots to `[:96]` caused `RuntimeError: The expanded size of the tensor (128) must match the existing size (96)`.
   * **Fix**: Slice the extracted `.pkl` arrays to `[:128]` before running `rollout.rollout_only=true`. (To roll out from frame 96 directly, `OBS_FRAMES` in `train_causalwm_from_clevrer_slot.py` must be changed.)
3. **Evaluation Key Mismatch (`n=0` / `Mean of empty slice`)**:
   * **Cause**: Extracted `.pkl` keys include `.mp4` (e.g., `video_01850.mp4`), while `index_intervention.csv` stores `video_id` without `.mp4` (`video_00000`).
   * **Fix**: Format keys as `f"{row['video_id']}.mp4"` when looking up slots.
4. **Hydra `=` Parsing**:
   * **Fix**: Wrap any Hydra CLI override containing `=` in nested quotes: `"embedding_dir='${SLOTPATH}'"`.

---

### 2. Complete Working Pipeline Commands

#### Step 1: Download Intervened Dataset & Extract VideoSAUR Slots
```bash
conda activate cjepa
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cudnn/lib:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
cd "$HOME/Downloads/cjepa"

OUT="$HOME/Downloads/pendulum_output"
SHIFT_RAW="$OUT/jimchen2-pendulum-shift-2"
SHIFT_ROOT="$HOME/.stable_worldmodel_shift"

hf download jimchen2/jimchen2-pendulum-shift-2 \
  --repo-type dataset \
  --local-dir "$SHIFT_RAW"

mkdir -p "$SHIFT_ROOT/pendulum_train"
ln -sfn "$SHIFT_RAW/videos/train" "$SHIFT_ROOT/pendulum_train/videos"

export WEIGHT="$OUT/model/pendulum-videosaur-20261022-194905/videosaur_pendulum/20261022-194905_pendulum_dinov2/checkpoints/step=100000.ckpt"
export SAVE_DIR="$OUT/extraction/pendulum_shift2_4slots.pkl"

PYTHONPATH=. python src/third_party/slotformer/base_slots/extract_videosaur.py \
  --weight "$WEIGHT" \
  --data_root "$SHIFT_ROOT" \
  --save_path "$SAVE_DIR" \
  --dataset pendulum \
  --videosaur_config src/third_party/videosaur/configs/videosaur/pendulum_dinov2_hf.yml
# Outputs: $OUT/extraction/pendulum_shift2_4slots_step=100000.pkl
```

#### Step 2: Slice Slots (`160 -> 128`) & Run C-JEPA Rollout (`128 -> 160`)
```bash
python -c "
import pickle
src = '$HOME/Downloads/pendulum_output/extraction/pendulum_shift2_4slots_step=100000.pkl'
dst = '$HOME/Downloads/pendulum_output/extraction/pendulum_shift2_4slots_100k_obs128.pkl'
with open(src, 'rb') as f:
    d = pickle.load(f)
d_128 = {split: {k: v[:128] for k, v in vids.items()} for split, vids in d.items()}
with open(dst, 'wb') as f:
    pickle.dump(d_128, f)
"

export WANDB_MODE=offline
export PYTHONPATH="$(pwd)"
export CKPTPATH="$HOME/.stable_worldmodel/pendulum_cjepa_100k_epoch_4_predictor.ckpt"
export SLOTPATH="$HOME/Downloads/pendulum_output/extraction/pendulum_shift2_4slots_100k_obs128.pkl"

python src/train/train_causalwm_from_clevrer_slot.py \
    rollout.rollout_only=true \
    "rollout.rollout_checkpoint='${CKPTPATH}'" \
    rollout.rollout_batch_size=64 \
    cache_dir="$HOME/.stable_worldmodel_shift" \
    dataset_name="pendulum" \
    num_workers=4 \
    batch_size=32 \
    dinowm.history_size=6 \
    dinowm.num_preds=10 \
    frameskip=1 \
    videosaur.NUM_SLOTS=4 \
    videosaur.SLOT_DIM=128 \
    predictor.heads=8 \
    predictor_lr=5e-4 \
    num_masked_slots=1 \
    "embedding_dir='${SLOTPATH}'"
# Outputs: $OUT/extraction/rollout_pendulum_shift2_4slots_100k_obs128_lr0.0005_mask1.pkl
```

#### Step 3: Compute $L_{\text{future}}$ (Frames 128–159) vs. No-Intervention Baseline
```bash
python - <<'PY'
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

ext = Path.home() / "Downloads/pendulum_output/extraction"
idx_path = Path.home() / "Downloads/pendulum_output/jimchen2-pendulum-shift-2/index_intervention.csv"
df = pd.read_csv(idx_path)

with open(ext / "pendulum_videosaur_4slots_step=100000.pkl", "rb") as f:
    orig_gt = pickle.load(f)["train"]
with open(ext / "rollout_pendulum_videosaur_4slots_100k_obs128_lr0.0005_mask1.pkl", "rb") as f:
    orig_ro = pickle.load(f)["train"]

with open(ext / "pendulum_shift2_4slots_step=100000.pkl", "rb") as f:
    shift_gt = pickle.load(f)["train"]
with open(ext / "rollout_pendulum_shift2_4slots_100k_obs128_lr0.0005_mask1.pkl", "rb") as f:
    shift_ro = pickle.load(f)["train"]

for itype in ["light_shift", "torque_push"]:
    sub = df[df["intervention_type"] == itype]
    mse_orig, mse_shift = [], []
    for _, row in sub.iterrows():
        vid = f"{row['video_id']}.mp4"
        if vid in orig_gt and vid in shift_gt:
            mse_orig.append(np.mean((orig_ro[vid][128:160] - orig_gt[vid][128:160]) ** 2))
            mse_shift.append(np.mean((shift_ro[vid][128:160] - shift_gt[vid][128:160]) ** 2))
    print(f"[{itype}] n={len(mse_orig)}")
    print(f"  No intervention   : {np.mean(mse_orig):.6f} ± {np.std(mse_orig):.6f}")
    print(f"  Intervened        : {np.mean(mse_shift):.6f} ± {np.std(mse_shift):.6f}")
    print(f"  Delta (Shift-Orig): {np.mean(mse_shift) - np.mean(mse_orig):+.6f}")
PY
```

---

### 3. Reference Results & Cautions

* **Verified Output ($L_{\text{future}}$ on frames 128–159)**:
  * `light_shift` ($n=120$): `0.005539 ± 0.002730` (orig) $\rightarrow$ `0.050850 ± 0.021201` (intervened), $\Delta = +0.045311$
  * `torque_push` ($n=120$): `0.005475 ± 0.002883` (orig) $\rightarrow$ `0.020160 ± 0.003348` (intervened), $\Delta = +0.014685$
* **Cautions**:
  * Always verify `.mp4` files exist in the symlink target (`ls -la "$SHIFT_ROOT/pendulum_train/videos/" | head`) before running `extract_videosaur.py`.
  * Keep `cache_dir` separate (`~/.stable_worldmodel_shift`) so you do not overwrite the original `~/.stable_worldmodel` dataset caches.
