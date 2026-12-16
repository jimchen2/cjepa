# Pendulum W&B Log Dump, ALOE VQA, & Detached-Shadow Notes

> **Snapshot:** Content last updated `2026-11-11` at commit `dba42e0` (`2026-11-11T19:36:35Z`; created `27e0b4b`..`386ef80` as `mystuff/README.md`, with the `pendulum_cjepa_6k` detached-shadow section appended in `dba42e0`; moved verbatim to `mystuff/dump/README.md` in `7c73a5f` on `2026-12-02`).
> - **Archive note:** Preserved verbatim from the original terminal/log dump; a couple of inline Python pastes were already truncated in the original copy-paste.
> - **Later changes that may affect this writeup:**
>   - The ALOE setup was superseded by the combined-vocab workflow in [`06_2026-12-02_94a3956_pendulum_pipeline.md`](06_2026-12-02_94a3956_pendulum_pipeline.md) (Step 5).
>   - PR #3 (`04e593d` / `b5c5ea3` / `87ec970`, `2026-12-16`) changed default C-JEPA masking, masked-history `t=0` loss inclusion, and the multi-frame rollout loop; pass `legacy_shared_mask=true`, `legacy_include_anchor_loss=true`, and `rollout.legacy_rollout_loop=true` to compare against these earlier runs.

wandb leet /home/jichen/Downloads/cjepa/wandb/offline-run-20261111_113727-w8a3kgko

(cjepa) jichen@uark.edu@eecs-s-sail2025:~$ python -c '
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
            crc, length, rec_type = struct.unpack("<IHB", block[pos:pos+7])
            pos += 7
            if rec_type == 0 or pos + length > len(block):
                break
            chunk = block[pos:pos+length]
            pos += length
            if rec_type == 1: data = chunk
            elif rec_type == 2: buf = chunk; continue
            elif rec_type == 3: buf += chunk; continue
            elif rec_type == 4: data = buf + chunk; buf = b""
'rint("Columns:", list(df.columns))en(df.columns)} columns to metrics.csv")
Saved 4419 rows and 15 columns to metrics.csv
Columns: ['_step', 'train/loss', 'train/loss_future', 'train/loss_masked_history', 'train/step', 'train/epoch', '_timestamp', '_runtime', 'val/loss', 'train/epoch_loss_future', 'train/epoch_loss_masked_history', 'epoch', 'val/loss_future', 'val/loss_masked_history', 'train/epoch_loss']
(cjepa) jichen@uark.edu@eecs-s-sail2025:~$ python -c '
import pandas as pd
df = pd.read_csv("metrics.csv")

for col in sorted(df.columns):
    if col.startswith("_"): continue
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(s) > 0:
        print(f"{col:30s} | count={len(s):4d} | start={s.iloc[0]:.6f} | end={s.iloc[-1]:.6f} | min={s.min():.6f}")
'
epoch                          | count=   4 | start=1.000000 | end=4.000000 | min=1.000000
train/epoch                    | count=4415 | start=0.000000 | end=4.000000 | min=0.000000
train/epoch_loss               | count=   4 | start=0.009843 | end=0.003866 | min=0.003866
train/epoch_loss_future        | count=   4 | start=0.006416 | end=0.003311 | min=0.003311
train/epoch_loss_masked_history | count=   4 | start=0.003427 | end=0.000555 | min=0.000555
train/loss                     | count=4415 | start=0.116233 | end=0.003571 | min=0.003036
train/loss_future              | count=4415 | start=0.058387 | end=0.003032 | min=0.002613
train/loss_masked_history      | count=4415 | start=0.057846 | end=0.000539 | min=0.000396
train/step                     | count=4415 | start=10.000000 | end=44150.000000 | min=10.000000
val/loss                       | count=   4 | start=0.009927 | end=0.009380 | min=0.009380
val/loss_future                | count=   4 | start=0.009927 | end=0.009380 | min=0.009380
val/loss_masked_history        | count=   4 | start=0.000000 | end=0.000000 | min=0.000000
(cjepa) jichen@uark.edu@eecs-s-sail2025:~$ python -c '
import pandas as pd
df = pd.read_csv("metrics.csv")
ep = df.dropna(subset=["epoch"])[
    ["epoch", "train/epoch_loss_future", "val/loss_future", "train/epoch_loss_masked_history", "train/epoch_loss"]
]
print(ep.to_string(index=False))
'
 epoch  train/epoch_loss_future  val/loss_future  train/epoch_loss_masked_history  train/epoch_loss
   1.0                 0.006416         0.009927                         0.003427          0.009843
   2.0                 0.003838         0.009620                         0.000823          0.004660
   3.0                 0.003492         0.009501                         0.000633          0.004125
   4.0                 0.003311         0.009380                         0.000555          0.003866
(cjepa) jichen@uark.edu@eecs-s-sail2025:~$ 


Step A succeeded—your C-JEPA rollout slots (160 frames for all 2400 train and 600 val videos) are now saved at:
/home/jichen/Downloads/pendulum_output/extraction/rollout_pendulum_videosaur_4slots_100k_obs128_lr0.0005_mask1.pkl

(cjepa) jichen@uark.edu@eecs-s-sail2025:~/Downloads/cjepa$ python - <<'PY'
import json, os, shutil
from pathlib import Path

home = Path.home()
raw_dir = home / "Downloads/pendulum_output/pendulum-cjepa-3k-new"
aloe_data_root = home / "Downloads/pendulum_output/aloe_data"
(aloe_data_root / "questions").mkdir(parents=True, exist_ok=True)

q_words = set()
a_answers = set()
max_q_len = 0
max_c_len = 0

def tok(s):
    return [w for w in s.lower().replace('?', '').split(' ') if w]

converted_splits = {}
video_fn2path = {"train": {}, "val": {}, "test": {}}

for split in ["train", "val"]:
    src_file = raw_dir / "questions" / f"questions_{split}.json"
    with open(src_file) as f:
        raw = json.load(f)
PYint(f"Wrote ALOE config to: {cfg_path}")se)ple_frames + max_question_len + max_choice_len,ots_100k
train: converted 2400 scenes
val: converted 600 scenes
Vocab saved: 402 question tokens, 23 descriptive answer classes
Max question len: 26, Max choice len: 17
Wrote ALOE config to: /home/jichen/Downloads/cjepa/src/third_party/slotformer/clevrer_vqa/configs/aloe_pendulum_params_rollout.py
(cjepa) jichen@uark.edu@eecs-s-sail2025:~/Downloads/cjepa$ 




conda activate cjepa
cd "$HOME/Downloads/cjepa"

cp src/custom_codes/misc.py src/third_party/nerv/nerv/utils/misc.py
mkdir -p "$HOME/Downloads/pendulum_output/aloe_runs" "$HOME/Downloads/pendulum_output/logs"

tmux new -s aloe-pendulum "
export LD_LIBRARY_PATH=\"$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cudnn/lib:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH\"
export WANDB_MODE=offline
export PYTHONPATH=\"$(pwd):$(pwd)/src/third_party/slotformer\"

CUDA_VISIBLE_DEVICES=0 python src/aloe_train.py \
  --task clevrer_vqa \
  --params src/third_party/slotformer/clevrer_vqa/configs/aloe_pendulum_params_rollout.py \
  --exp_name aloe_pendulum_cjepa100k_ep4 \
  --out_dir \"$HOME/Downloads/pendulum_output/aloe_runs\" \
  --fp16 --cudnn 2>&1 | tee \"$HOME/Downloads/pendulum_output/logs/aloe_pendulum.log\"; exec bash"



conda activate cjepa
cd "$HOME/Downloads/cjepa"

# Change max_n_objects = 4 -> max_n_objects = 3 (since 4 total slots = 3 + 1)
sed -i 's/max_n_objects = 4/max_n_objects = 3/' src/third_party/slotformer/clevrer_vqa/configs/aloe_pendulum_params_rollout.py

# Kill old tmux session if still lingering, then launch clean
tmux kill-session -t aloe-pendulum 2>/dev/null || true

tmux new -s aloe-pendulum "
export LD_LIBRARY_PATH=\"$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cudnn/lib:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH\"
export WANDB_MODE=offline
export PYTHONPATH=\"$(pwd):$(pwd)/src/third_party/slotformer\"

CUDA_VISIBLE_DEVICES=0 python src/aloe_train.py \
  --task clevrer_vqa \
  --params src/third_party/slotformer/clevrer_vqa/configs/aloe_pendulum_params_rollout.py \
  --exp_name aloe_pendulum_cjepa100k_ep4 \
  --out_dir \"$HOME/Downloads/pendulum_output/aloe_runs\" \
  --fp16 --cudnn 2>&1 | tee \"$HOME/Downloads/pendulum_output/logs/aloe_pendulum.log\"; exec bash"



Descriptive accuracy: 76.25%
Explanatory accuracy: 98.00%
Predictive accuracy (uses C-JEPA's rolled-out future frames 128–159): 82.50%
Counterfactual accuracy: 97.08%
Overall Multiple-Choice accuracy: 92.53%




---


New thing with shadows more detached

13:15:54.339 | INFO    (411166, __main__) | Train samples: 348000, Val samples: 87000
Epoch 1: 100%|██████████| 10875/10875 [06:28<00:00, 28.02it/s, loss=0.0038, future=0.0035]
13:22:23.078 | INFO    (411166, __main__) | Epoch 1: Train Loss: 0.0070, Future: 0.0053, Masked: 0.0018
13:22:31.261 | INFO    (411166, __main__) | Epoch 1: Val Loss: 0.0078
13:22:31.280 | INFO    (411166, __main__) | Saved checkpoint to /home/jichen/.stable_worldmodel/pendulum_cjepa_6k_epoch_1_predictor.ckpt
Epoch 2: 100%|██████████| 10875/10875 [06:32<00:00, 27.69it/s, loss=0.0036, future=0.0033]
13:29:04.082 | INFO    (411166, __main__) | Epoch 2: Train Loss: 0.0040, Future: 0.0036, Masked: 0.0003
13:29:12.218 | INFO    (411166, __main__) | Epoch 2: Val Loss: 0.0075
13:29:12.235 | INFO    (411166, __main__) | Saved checkpoint to /home/jichen/.stable_worldmodel/pendulum_cjepa_6k_epoch_2_predictor.ckpt
Epoch 3: 100%|██████████| 10875/10875 [06:28<00:00, 28.02it/s, loss=0.0034, future=0.0032]
13:35:40.392 | INFO    (411166, __main__) | Epoch 3: Train Loss: 0.0036, Future: 0.0034, Masked: 0.0003
13:35:48.720 | INFO    (411166, __main__) | Epoch 3: Val Loss: 0.0074
13:35:48.736 | INFO    (411166, __main__) | Saved checkpoint to /home/jichen/.stable_worldmodel/pendulum_cjepa_6k_epoch_3_predictor.ckpt
