# Pendulum C-JEPA Pipeline

## Output Layout

Everything generated below goes under `~/Downloads/pendulum_output/`:

```
~/Downloads/pendulum_output/
├── model/
│   └── pendulum-videosaur-<RUN>/               # VideoSaur --log-dir
│       └── videosaur_pendulum/<timestamp>_pendulum_dinov2/
│           └── checkpoints/, metrics/, tb/, settings.yaml
├── checkpoint-archive/
│   └── pendulum-videosaur-<RUN>/
│       ├── step=<STEP>.ckpt                    # Archived checkpoints
│       └── step=<STEP>_video_*_4slot_overlay.mp4
├── logs/
├── extraction/
│   └── pendulum_videosaur_4slots*.pkl          # Extracted & rolled-out slots
├── aloe_data/                                  # Converted VQA JSONs & vocab
└── aloe_runs/                                  # ALOE checkpoints & logs
```

Copy the Pendulum VideoSAUR config into place before starting:
```bash
cp ~/Downloads/cjepa/mystuff/config/pendulum_dinov2_hf.yml \
  ~/Downloads/cjepa/src/third_party/videosaur/configs/videosaur/pendulum_dinov2_hf.yml
```

---

## Step 1: Install Third-Party Dependencies & Patch `nerv`

```bash
conda activate cjepa
cd "$HOME/Downloads/cjepa/src/third_party"

rm -rf stable-pretraining stable-worldmodel nerv

git clone https://github.com/galilai-group/stable-pretraining.git
cd stable-pretraining && git checkout 92b584174e48a43644ac747a85db8e5599043a1d
pip install -e . --no-deps && cd ..

git clone https://github.com/galilai-group/stable-worldmodel.git
cd stable-worldmodel && git checkout 221ac820a1adea75bed99df45ab592bb5f42306c
pip install -e . --no-deps && cd ..

git clone https://github.com/Wuziyi616/nerv.git
cd nerv && git checkout v0.1.0
pip install -e . --no-deps && cd "$HOME/Downloads/cjepa"

cp src/custom_codes/misc.py src/third_party/nerv/nerv/utils/misc.py
```

---

## Step 2: Train VideoSAUR & Archive Checkpoints

Dataset: `https://huggingface.co/datasets/jimchen2/pendulum_output/pendulum-cjepa-3k-new/tree/main`

```bash
conda activate cjepa
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cudnn/lib:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
cd "$HOME/Downloads/cjepa" || exit 1

OUT="$HOME/Downloads/pendulum_output"
DATA="$OUT/pendulum-cjepa-3k-new/wds"
RUN="$(date +%Y%m%d-%H%M%S)"
MODEL="$OUT/model/pendulum-videosaur-$RUN"
LOG="$OUT/logs/videosaur-training-$RUN.log"

mkdir -p "$MODEL" "$OUT/logs"

tmux new -d -s "pendulum-train" \
"env PYTHONPATH=. CUDA_VISIBLE_DEVICES=4 NCCL_NVLS_ENABLE=0 python src/third_party/videosaur/videosaur/train.py \
  --log-dir '$MODEL' \
  src/third_party/videosaur/configs/videosaur/pendulum_dinov2_hf.yml \
  'dataset.train_shards=$DATA/train/pendulum-train-{000000..000018}.tar' \
  'dataset.val_shards=$DATA/val/pendulum-val-{000000..000004}.tar' \
  'dataset.num_val_workers=5'; exec bash" \; \
  pipe-pane -o "cat >> $LOG" \; \
  attach
```

### Archive Checkpoints Every 10k Steps (Optional)
```bash
OUT="$HOME/Downloads/pendulum_output"
MODEL="$(find "$OUT/model" -mindepth 1 -maxdepth 1 -type d \
  -name 'pendulum-videosaur-*' -printf '%T@ %p\n' |
  sort -nr | head -1 | cut -d' ' -f2-)"

ARCHIVE="$OUT/checkpoint-archive/$(basename "$MODEL")"
SESSION="pendulum-train"
WATCH_SESSION="checkpoint-copy-$(date +%H%M%S)"
WATCH_SCRIPT="$OUT/logs/$WATCH_SESSION.sh"

mkdir -p "$ARCHIVE" "$OUT/logs"

cat > "$WATCH_SCRIPT" <<'BASH'
#!/usr/bin/env bash
model="$1" archive="$2" train_session="$3"
deadline=$((SECONDS + 7 * 24 * 60 * 60))

scan_checkpoints() {
  while IFS= read -r -d '' f; do
    dest="$archive/$(basename "$f")"
    [ -f "$dest" ] && continue
    size1=$(stat -c%s "$f" 2>/dev/null) || continue
    sleep 5
    [ -f "$f" ] || continue
    size2=$(stat -c%s "$f" 2>/dev/null) || continue
    if [ "$size1" = "$size2" ] && [ "$size2" -gt 0 ]; then
      cp -- "$f" "$dest.tmp" && mv -- "$dest.tmp" "$dest"
      echo "[$(date +%H:%M:%S)] Archived $(basename "$f")"
    fi
  done < <(find "$model" -type f -regex '.*/step=[1-9][0-9]*0000\.ckpt' -print0)
}

while (( SECONDS < deadline )); do
  scan_checkpoints
  [ -f "$archive/step=100000.ckpt" ] && exit 0
  if ! tmux has-session -t "$train_session" 2>/dev/null; then
    sleep 6 && scan_checkpoints && exit 0
  fi
  sleep 3
done
BASH

chmod +x "$WATCH_SCRIPT"
tmux new-session -d -s "$WATCH_SESSION" "bash '$WATCH_SCRIPT' '$MODEL' '$ARCHIVE' '$SESSION'; exec bash"
tmux attach -t "$WATCH_SESSION"
```

---

## Step 3: Extract VideoSAUR Slots

`extract_videosaur.py` automatically appends `_step=<STEP>` to `--save_path`.

```bash
conda activate cjepa
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cudnn/lib:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
cd "$HOME/Downloads/cjepa"

OUT="$HOME/Downloads/pendulum_output"
RAW="$OUT/pendulum-cjepa-3k-new"
ROOT="$HOME/.stable_worldmodel"

export WEIGHT="$OUT/checkpoint-archive/pendulum-ft-videosaur-20261022-201603/step=100000.ckpt"
export SAVE_DIR="$OUT/extraction/pendulum_videosaur_4slots.pkl"

mkdir -p "$ROOT/pendulum_train" "$ROOT/pendulum_val" "$(dirname "$SAVE_DIR")"
ln -sfn "$RAW/videos/train" "$ROOT/pendulum_train/videos"
ln -sfn "$RAW/videos/val" "$ROOT/pendulum_val/videos"

PYTHONPATH=. python src/third_party/slotformer/base_slots/extract_videosaur.py \
  --weight "$WEIGHT" \
  --data_root "$ROOT" \
  --save_path "$SAVE_DIR" \
  --dataset pendulum \
  --videosaur_config src/third_party/videosaur/configs/videosaur/pendulum_dinov2_hf.yml
# Outputs: $OUT/extraction/pendulum_videosaur_4slots_step=100000.pkl
```

### Generate Slot Overlay Videos (Optional)
```bash
PYTHONPATH=. python mystuff/extraction_reports/pendulum_plot.py \
  --video "$RAW/videos/train/video_00046.mp4" \
  --checkpoint "$WEIGHT" \
  --config src/third_party/videosaur/configs/videosaur/pendulum_dinov2_hf.yml \
  --output "$OUT/extraction/video_00046_4slot_overlay.mp4" \
  --device cuda
```

---

## Step 4: Train C-JEPA Predictor

```bash
mkdir -p "$HOME/Downloads/pendulum_output/logs"

tmux new -s cjepa-train "
conda activate cjepa
cd \"$HOME/Downloads/cjepa\"
export LD_LIBRARY_PATH=\"\$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cudnn/lib:\$CONDA_PREFIX/lib:\$LD_LIBRARY_PATH\"
export WANDB_MODE=offline
export PYTHONPATH=\"\$(pwd)\"
export HYDRA_FULL_ERROR=1
export SLOTPATH=\"\$HOME/Downloads/pendulum_output/extraction/pendulum_videosaur_4slots_step=100000.pkl\"

python src/train/train_causalwm_from_clevrer_slot.py \
    cache_dir=\"\$HOME/.stable_worldmodel\" \
    output_model_name=\"pendulum_cjepa_100k\" \
    dataset_name=\"pendulum\" \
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
    \"embedding_dir='\${SLOTPATH}'\" 2>&1 | tee \"\$HOME/Downloads/pendulum_output/logs/cjepa_100k.log\"; exec bash"
```

---

## Step 5: Rollout & ALOE VQA Evaluation

### 5.1 Slice Slots (`160 -> 128`) & Rollout (`128 -> 160`)
```bash
conda activate cjepa
cd "$HOME/Downloads/cjepa"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cudnn/lib:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export WANDB_MODE=offline
export PYTHONPATH="$(pwd)"

python -c "
import pickle
src = '$HOME/Downloads/pendulum_output/extraction/pendulum_videosaur_4slots_step=100000.pkl'
dst = '$HOME/Downloads/pendulum_output/extraction/pendulum_videosaur_4slots_100k_obs128.pkl'
with open(src, 'rb') as f:
    d = pickle.load(f)
d_128 = {split: {k: v[:128] for k, v in vids.items()} for split, vids in d.items()}
with open(dst, 'wb') as f:
    pickle.dump(d_128, f)
"

export CKPTPATH="$HOME/.stable_worldmodel/pendulum_cjepa_100k_epoch_30_predictor.ckpt"
export SLOTPATH="$HOME/Downloads/pendulum_output/extraction/pendulum_videosaur_4slots_100k_obs128.pkl"

python src/train/train_causalwm_from_clevrer_slot.py \
    rollout.rollout_only=true \
    "rollout.rollout_checkpoint='${CKPTPATH}'" \
    rollout.rollout_batch_size=64 \
    cache_dir="$HOME/.stable_worldmodel" \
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
```

### 5.2 Convert VQA Schema, Build Vocab, & Generate ALOE Config
```bash
python - <<'PY'
import json, os, shutil
from pathlib import Path

home = Path.home()
raw_dir = home / "Downloads/pendulum_output/pendulum-cjepa-3k-new"
aloe_data_root = home / "Downloads/pendulum_output/aloe_data"
(aloe_data_root / "questions").mkdir(parents=True, exist_ok=True)

q_words, a_answers = set(), set()
max_q_len = max_c_len = 0

def tok(s):
    return [w for w in s.lower().replace('?', '').split(' ') if w]

video_fn2path = {"train": {}, "val": {}, "test": {}}

for split in ["train", "val"]:
    with open(raw_dir / "questions" / f"questions_{split}.json") as f:
        raw = json.load(f)
    scenes = raw["scene_annotation"] if isinstance(raw, dict) else raw

    out_scenes = []
    for scene in scenes:
        vid_fn = os.path.basename(scene["video_filename"])
        scene_idx = int(vid_fn.split("_")[1].split(".")[0])
        video_fn2path[split][vid_fn] = str(raw_dir / "videos" / split / vid_fn)

        out_qs = []
        for q in scene["questions"]:
            qtype, q_str = q["question_type"], q["question"]
            q_tokens = tok(q_str)
            q_words.update(q_tokens)
            max_q_len = max(max_q_len, len(q_tokens))

            if qtype == "descriptive":
                ans = q["answer"]
                ans = str(q["choices"][ans]) if ("choices" in q and isinstance(ans, int)) else str(ans)
                a_answers.add(ans)
                out_qs.append({
                    "question_id": q["question_id"],
                    "question_type": "descriptive",
                    "question": q_str,
                    "answer": ans,
                })
            else:
                ans_idx = int(q["answer"])
                choices_out = []
                for cid, c_str in enumerate(q["choices"]):
                    c_str = str(c_str)
                    c_tokens = tok(c_str)
                    q_words.update(c_tokens)
                    max_c_len = max(max_c_len, len(c_tokens))
                    choices_out.append({
                        "choice_id": cid,
                        "choice": c_str,
                        "answer": "correct" if cid == ans_idx else "wrong",
                    })
                out_qs.append({
                    "question_id": q["question_id"],
                    "question_type": qtype,
                    "question": q_str,
                    "choices": choices_out,
                })

        out_scenes.append({"scene_index": scene_idx, "video_filename": vid_fn, "questions": out_qs})

    with open(aloe_data_root / "questions" / f"{split}.json", "w") as f:
        json.dump(out_scenes, f)

q_vocab = {"PAD": 0}
for w in sorted(q_words):
    if w not in q_vocab:
        q_vocab[w] = len(q_vocab)
a_vocab = {a: i for i, a in enumerate(sorted(a_answers))}

vocab_path = aloe_data_root / "pendulum_vocab.json"
with open(vocab_path, "w") as f:
    json.dump({"q_vocab": q_vocab, "a_vocab": a_vocab}, f, indent=2)

cache_file = home / "Downloads/cjepa/src/third_party/slotformer/clevrer_vqa/datasets/cache/CLEVRER_video_fn2video_path.json"
backup_file = cache_file.with_suffix(".json.bak")
if cache_file.exists() and not backup_file.exists():
    shutil.copy2(cache_file, backup_file)
with open(cache_file, "w") as f:
    json.dump(video_fn2path, f)

q_pad, c_pad = max_q_len + 4, max_c_len + 4
cfg_path = home / "Downloads/cjepa/src/third_party/slotformer/clevrer_vqa/configs/aloe_pendulum_params_rollout.py"
cfg_path.write_text(f"""import os
from nerv.training import BaseParams

class SlotFormerParams(BaseParams):
    project = 'SlotFormer_Pendulum'
    gpus = 1
    max_epochs = 100
    eval_interval = 5
    save_epoch_end = True
    n_samples = 5
    lr = 1e-3
    warmup_steps_pct = 0.1

    dataset = 'clevrer_slots'
    data_root = '{aloe_data_root}'
    slots_root = '{home}/Downloads/pendulum_output/extraction/rollout_pendulum_videosaur_4slots_100k_obs128_lr0.0005_mask1.pkl'
    vocab_file = '{vocab_path}'
    n_sample_frames = 25
    slot_size = 128
    max_n_objects = 3  # MUST BE NUM_SLOTS - 1
    max_question_len = {q_pad}
    max_choice_len = {c_pad}
    shuffle_obj = False
    train_batch_size = 96
    val_batch_size = train_batch_size * 2
    num_workers = 4

    model = 'CLEVRERAloe'
    transformer_dict = dict(
        input_len=(max_n_objects + 1) * n_sample_frames + max_question_len + max_choice_len,
        input_dim=16,
        pos_enc='learnable',
        num_layers=12,
        num_heads=8,
        ffn_dim=512,
        norm_first=True,
        cls_mlp_size=128,
    )
    vision_dict = dict(vision_dim=slot_size)
    loss_dict = dict(use_mask_obj_loss=False)
    cls_answer_loss_w = 1.
    mc_answer_loss_w = 1.
    mask_obj_loss_w = 0.01
""")
PY
```

### 5.3 Train & Evaluate ALOE
```bash
mkdir -p "$HOME/Downloads/pendulum_output/aloe_runs" "$HOME/Downloads/pendulum_output/logs"

tmux new -s aloe-pendulum "
conda activate cjepa
cd \"$HOME/Downloads/cjepa\"
export LD_LIBRARY_PATH=\"\$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cudnn/lib:\$CONDA_PREFIX/lib:\$LD_LIBRARY_PATH\"
export WANDB_MODE=offline
export PYTHONPATH=\"\$(pwd):\$(pwd)/src/third_party/slotformer\"

CUDA_VISIBLE_DEVICES=0 python src/aloe_train.py \
  --task clevrer_vqa \
  --params src/third_party/slotformer/clevrer_vqa/configs/aloe_pendulum_params_rollout.py \
  --exp_name aloe_pendulum_cjepa100k \
  --out_dir \"\$HOME/Downloads/pendulum_output/aloe_runs\" \
  --fp16 --cudnn 2>&1 | tee \"\$HOME/Downloads/pendulum_output/logs/aloe_pendulum.log\"; exec bash"
```

---

## Step 6: Intervention Evaluation (`pendulum-shift-2`)

### 6.1 Download & Extract Slots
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
```

### 6.2 Slice (`160 -> 128`) & Rollout (`128 -> 160`)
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
```

### 6.3 Compute $L_{\text{future}}$ (Frames 128–159) vs. No-Intervention Baseline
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

**Reference Results ($L_{\text{future}}$ on frames 128–159):**
* `light_shift` ($n=120$): `0.005539 ± 0.002730` $\rightarrow$ `0.050850 ± 0.021201` ($\Delta = +0.045311$)
* `torque_push` ($n=120$): `0.005475 ± 0.002883` $\rightarrow$ `0.020160 ± 0.003348` ($\Delta = +0.014685$)

---

## Offline W&B Log Extraction & Plotting

```python
# extract_wandb.py
import json, struct
import pandas as pd
from wandb.proto import wandb_internal_pb2

path = "/home/jichen/Downloads/cjepa/wandb/offline-run-20261111_113727-w8a3kgko/run-w8a3kgko.wandb"
rows = []

with open(path, "rb") as f:
    f.seek(7)
    buf = b""
    block_idx = 0
    while True:
        block_size = 32761 if block_idx == 0 else 32768
        block = f.read(block_size)
        if not block:
            break
        block_idx += 1
        pos = 0
        while pos + 7 <= len(block):
            crc, length, rec_type = struct.unpack("<IHB", block[pos : pos + 7])
            pos += 7
            if rec_type == 0 or pos + length > len(block):
                break
            chunk = block[pos : pos + length]
            pos += length
            if rec_type == 1:
                data = chunk
            elif rec_type == 2:
                buf = chunk
                continue
            elif rec_type == 3:
                buf += chunk
                continue
            elif rec_type == 4:
                data = buf + chunk
                buf = b""
            else:
                continue

            pb = wandb_internal_pb2.Record()
            pb.ParseFromString(data)
            if pb.WhichOneof("record_type") == "history":
                row = {}
                for item in pb.history.item:
                    k = item.key if item.key else "/".join(item.nested_key)
                    row[k] = json.loads(item.value_json)
                rows.append(row)

pd.DataFrame(rows).to_csv("metrics.csv", index=False)
```

---

## Cautions & Known Issues

* **Always run training inside `tmux` or `nohup`** (`2>&1 | tee log.txt`) to avoid `KeyboardInterrupt` or SSH disconnects.
* **Quote `=` in Hydra CLI arguments** whenever paths contain `step=...` (e.g., `"embedding_dir='${SLOTPATH}'"`).
* **Use `--no-deps`** when installing editable local packages so `pip` does not overwrite CUDA-specific `torch`/`torchvision` wheels.
* **Slice `.pkl` slots to `[:128]`** before `rollout_only=true`; `rollout_video_slots` hardcodes `OBS_FRAMES = 128`.
* **Set `max_n_objects = NUM_SLOTS - 1`** in ALOE configs (`3` for 4 slots) to account for the CLS token in `TransformerEncoderWithPosEnc`.
* **Restore `CLEVRER_video_fn2video_path.json.bak`** before switching back to original CLEVRER experiments.
* **Keep `cache_dir` separate** (`~/.stable_worldmodel_shift`) for intervention datasets so you do not overwrite `~/.stable_worldmodel`.


Add the following section to `~/Downloads/cjepa/mystuff/README.md`:

```markdown
---

## Step 7: Sweeping `OBS_FRAMES` & Evaluating ALOE on `intervened/`

### 7.1 Make `OBS_FRAMES` Configurable
`rollout_video_slots` in `src/train/train_causalwm_from_clevrer_slot.py` hardcodes `OBS_FRAMES = 128`. Patch it to read from the environment:

```bash
python -c "
p = 'src/train/train_causalwm_from_clevrer_slot.py'
s = open(p).read().replace('OBS_FRAMES = 128', 'OBS_FRAMES = int(os.environ.get(\"OBS_FRAMES\", 128))')
open(p, 'w').write(s)
"
```

### 7.2 Extract `intervened/` Slots & Rollout for `OBS_FRAMES` in `{96, 100, 128}`
First check which C-JEPA checkpoint was actually saved (it may not be `epoch_30`):
```bash
ls -lt "$HOME/.stable_worldmodel/"*pendulum_cjepa_100k*.ckpt
```

Then extract slots for `intervened/` and run rollouts:
```bash
conda activate cjepa
cd "$HOME/Downloads/cjepa"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cudnn/lib:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export WANDB_MODE=offline
export PYTHONPATH="$(pwd)"

SHIFT_RAW="$HOME/Downloads/pendulum-output/intervened"
SHIFT_ROOT="$HOME/.stable_worldmodel_shift"
mkdir -p "$SHIFT_ROOT/pendulum_train"
ln -sfn "$SHIFT_RAW/videos/train" "$SHIFT_ROOT/pendulum_train/videos"

export WEIGHT="$HOME/Downloads/pendulum-output/model/pendulum-videosaur-20261022-194905/videosaur_pendulum/20261022-194905_pendulum_dinov2/checkpoints/step=100000.ckpt"
export SAVE_DIR="$HOME/Downloads/pendulum-output/extraction/pendulum_intervened_4slots.pkl"

PYTHONPATH=. python src/third_party/slotformer/base_slots/extract_videosaur.py \
  --weight "$WEIGHT" \
  --data_root "$SHIFT_ROOT" \
  --save_path "$SAVE_DIR" \
  --dataset pendulum \
  --videosaur_config src/third_party/videosaur/configs/videosaur/pendulum_dinov2_hf.yml

export CKPTPATH="$HOME/.stable_worldmodel/pendulum_cjepa_100k_epoch_7_predictor.ckpt"

for OBS in 96 100 128; do
  export OBS_FRAMES=$OBS
  export SLOTPATH="$HOME/Downloads/pendulum-output/extraction/pendulum_intervened_4slots_100k_obs${OBS}.pkl"

  python -c "
import os, pickle
obs = int(os.environ['OBS_FRAMES'])
src = '$HOME/Downloads/pendulum-output/extraction/pendulum_intervened_4slots_step=100000.pkl'
dst = os.environ['SLOTPATH']
with open(src, 'rb') as f:
    d = pickle.load(f)
d_obs = {split: {k: v[:obs] for k, v in vids.items()} for split, vids in d.items()}
with open(dst, 'wb') as f:
    pickle.dump(d_obs, f)
"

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
done
```

### 7.3 Convert `intervened/` Questions, Filter OOV, & Evaluate ALOE
Note: A parental-trained ALOE model has no `<UNK>` token, so OOV intervention-specific questions must be filtered out unless ALOE is retrained on the combined vocabulary.

```bash
python - <<'PY'
import json, os, pickle
from pathlib import Path

home = Path.home()
shift_dir = home / "Downloads/pendulum-output/intervened"
aloe_shift_root = home / "Downloads/pendulum-output/aloe_data_intervened"
(aloe_shift_root / "questions").mkdir(parents=True, exist_ok=True)

# Copy parental vocab
vocab_src = home / "Downloads/pendulum-output/aloe_data/pendulum_vocab.json"
vocab_dst = aloe_shift_root / "pendulum_vocab.json"
vocab_dst.write_text(vocab_src.read_text())
vocab = json.loads(vocab_dst.read_text())
q_vocab, a_vocab = vocab["q_vocab"], vocab["a_vocab"]

def tok(s):
    return [w for w in s.lower().replace('?', '').split(' ') if w]

raw = json.loads((shift_dir / "questions/questions_train.json").read_text())
scenes = raw["scene_annotation"] if isinstance(raw, dict) else raw

out_scenes = []
kept = dropped = 0
for i, scene in enumerate(scenes):
    vid_fn = os.path.basename(scene["video_filename"])
    out_qs = []
    for q in scene["questions"]:
        qtype, q_str = q["question_type"], q["question"]
        if not all(w in q_vocab for w in tok(q_str)):
            dropped += 1
            continue
        if qtype == "descriptive":
            ans = q["answer"]
            ans = str(q["choices"][ans]) if ("choices" in q and isinstance(ans, int)) else str(ans)
            if ans not in a_vocab:
                dropped += 1
                continue
            out_qs.append({"question_id": q["question_id"], "question_type": "descriptive", "question": q_str, "answer": ans})
        else:
            ans_idx = int(q["answer"])
            if not all(w in q_vocab for c in q["choices"] for w in tok(str(c))):
                dropped += 1
                continue
            choices_out = [{"choice_id": cid, "choice": str(c), "answer": "correct" if cid == ans_idx else "wrong"} for cid, c in enumerate(q["choices"])]
            out_qs.append({"question_id": q["question_id"], "question_type": qtype, "question": q_str, "choices": choices_out})
        kept += 1
    out_scenes.append({"scene_index": i, "video_filename": vid_fn, "questions": out_qs})

for name in ["train.json", "val.json", "test.json"]:
    (aloe_shift_root / "questions" / name).write_text(json.dumps(out_scenes))
print(f"Kept {kept} questions, dropped {dropped} OOV questions.")

# Ensure 'val' and 'test' keys exist in rollout .pkls
ext = home / "Downloads/pendulum-output/extraction"
for obs in [96, 100, 128]:
    p = ext / f"rollout_pendulum_intervened_4slots_100k_obs{obs}_lr0.0005_mask1.pkl"
    d = pickle.loads(p.read_bytes())
    d["val"] = d["train"]
    d["test"] = d["train"]
    p.write_bytes(pickle.dumps(d))
PY

for OBS in 96 100 128; do
  CFG="src/third_party/slotformer/clevrer_vqa/configs/aloe_pendulum_intervened_obs${OBS}.py"
  cp src/third_party/slotformer/clevrer_vqa/configs/aloe_pendulum_params_rollout.py "$CFG"
  sed -i "s|aloe_data|aloe_data_intervened|g" "$CFG"
  sed -i "s|rollout_pendulum_videosaur_4slots_100k_obs128_lr0.0005_mask1.pkl|rollout_pendulum_intervened_4slots_100k_obs${OBS}_lr0.0005_mask1.pkl|g" "$CFG"
done
```

Evaluate directly via `method.validation_epoch(model)` (avoids `test_clevrer_vqa.py`'s hardcoded CLEVRER `scene_index` offset):
```bash
CUDA_VISIBLE_DEVICES=0 python - <<'PY'
import os, sys, torch, wandb
from types import SimpleNamespace
wandb.init(mode="disabled")
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "src/third_party/slotformer"))

from importlib.machinery import SourceFileLoader
from clevrer_vqa.models import build_model
from clevrer_vqa.datasets import build_dataset
from clevrer_vqa.method import build_method
from torch.utils.data import DataLoader

ckpt_path = os.popen("ls -t $HOME/Downloads/pendulum-output/aloe_runs/*/*/epoch/model_*.pth | head -1").read().strip()

for obs in [96, 100, 128]:
    cfg_path = f"src/third_party/slotformer/clevrer_vqa/configs/aloe_pendulum_intervened_obs{obs}.py"
    mod = SourceFileLoader("cfg", cfg_path).load_module()
    params = mod.SlotFormerParams()

    model = build_model(params).cuda().eval()
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt.get("state_dict", ckpt))

    _, val_set, collate_fn = build_dataset(params)
    val_loader = DataLoader(val_set, params.val_batch_size, shuffle=False, num_workers=4, collate_fn=collate_fn)
    dm = SimpleNamespace(train_loader=val_loader, val_loader=val_loader)

    method = build_method(model=model, datamodule=dm, params=params, ckp_path="/tmp/aloe_eval")
    print(f"\n=== OBS_FRAMES={obs} ===")
    method.validation_epoch(model)
PY
```

### Additional Pitfalls Encountered
* **C-JEPA checkpoint epoch**: `train_causalwm_from_clevrer_slot.py` saves the best/latest checkpoint (e.g., `epoch_7_predictor.ckpt`), not necessarily `epoch_30_predictor.ckpt`. Always check `ls -lt ~/.stable_worldmodel/*pendulum_cjepa_100k*.ckpt`.
* **ALOE `test_clevrer_vqa.py` assumptions**: Requires `test.json`, `video_slots['test']`, `video_slots['val']`, and contiguous `scene_index` (`0..N-1`). Calling `method.validation_epoch(model)` with `wandb.init(mode="disabled")`, `CUDA_VISIBLE_DEVICES=0`, and `ckp_path="/tmp/aloe_eval"` bypasses these issues.
* **OOV questions in `intervened/`**: Parental `pendulum_vocab.json` has no `<UNK>` token; 1,543 intervention-specific questions are OOV unless ALOE is trained/fine-tuned on the combined vocabulary.
```
