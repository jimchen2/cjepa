# Bouncing Balls VideoSAUR — Summary (2026-12-18)

> **Snapshot:** Written `2026-12-18` on base commit `f02452d` (uncommitted changes in the working tree). Summary of the bouncing-balls VideoSAUR runs on the GPU server. Working folder: `~/bouncing_work/` on the server.

## Goal

Train VideoSAUR on the synthetic bouncing-balls dataset (`jimchen2/bouncing-balls`, 196×196, 24 frames at 12 fps, 3–5 balls per clip) and check whether the model separates balls into slots.

## Datasets built

| Name | Ball radius | Where | Status |
|---|---|---|---|
| 3× | 21–36 px | Deleted | Removed in 2026-12-18 cleanup |
| 2× | 14–24 px | `~/bouncing_work/large2x/` | Uploaded to HF `jimchen2/bouncing-balls` (old version kept as backup) |
| Shaded spheres | 14–24 px, shading and shadows | `~/bouncing_work/dummy3d/` | Local only, not on HF |

## Runs

Masks were measured on 3 clips per checkpoint. "Max mask" is confidence (uniform is 0.167). "Tagree" is how often a pixel keeps its slot across frames.

| Run | Steps | Max mask | Tagree | Verdict |
|---|---|---|---|---|
| CLEVRER weights (featrec 1.0, timesim 0.3), 2× | 10k | 0.81 | 0.78 | **Best so far** |
| CLEVRER weights, 2× (GPU 6, not ours) | 39k of 50k | 0.80 | 0.64 | Still running |
| base 2× (ours: featrec 0.1, timesim 1.0) | 9k | 0.70 | 0.75 | Learned |
| timesim ×5, 2× | 8k | 0.69 | 0.87 | Learned, most stable |
| Shaded spheres, CLEVRER weights | 10k | 0.60 | 0.83 | Learned, weaker |
| base 3× | 10k | 0.40 | 0.73 | Weak |
| timesim ×5, 3× | 10k | 0.64 | 0.76 | Learned |
| base 2× (ours), 5k | 5k | 0.17 | 0.28 | Uniform, failed |
| CLEVRER weights, 2×, 5k | 5k | 0.17 | 0.31 | Uniform, failed |
| Earlier small-ball runs (in trash) | 3k–10k | 0.17–0.82 | 0.24–0.78 | Mixed; several learned |

Remaining run paths: `~/bouncing_work/runs2x_clevrerw/` (best run), `~/bouncing_work/dummy3d/runs/` (shaded spheres), and `~/bouncing_work/runs2x_fs/` (not ours). Failed and superseded runs were deleted on 2026-12-18.

## Findings

- **Steps matter more than loss weights.** Every run at 5k or fewer produced uniform masks. Every run at 8k or more produced committed masks.
- **Loss weights.** Our config uses featrec 0.1 and timesim 1.0. The CLEVRER config uses featrec 1.0 and timesim 0.3. Within 10k steps, the CLEVRER weights gave the most confident masks. This is not a clean 10k-vs-10k comparison.
- **Flat timesim target.** The timesim target is nearly uniform (about 5.25 nats vs ln196 = 5.28). This does not explain the failure alone, since the CLEVRER checkpoint has an equally flat target.
- **Separation is not verified per ball.** Mask statistics show committed, stable groups. Only a few overlays have been checked by eye. The best run's masks spread over about 4 slots, close to the 3–5 balls per clip.
- **Cleanup.** On 2026-12-18 the failed and superseded runs were deleted, including `trash/`, the 5k runs, the killed 2× runs, and the 3× runs and dataset. The best run and the 2× dataset were kept.

## Open items

1. Decide whether runs past 5k steps are allowed. The current best run needs 10k.
2. The shaded-sphere run and `base2x-clevrerw-224136` both went past the 5k cap.
3. `clevrerw-50k-231752` on GPU 6 is not from this work and was not touched.

## Scripts (on server)

- `~/bouncing_work/viz/cmp5k.py`: per-checkpoint mask statistics.
- `~/bouncing_work/viz/viz3d.py`: overlay of slot masks on one clip.
- `~/bouncing_work/dummy3d/render.py`: shaded-sphere dataset generator.
