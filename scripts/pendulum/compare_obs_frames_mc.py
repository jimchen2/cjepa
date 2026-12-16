#!/usr/bin/env python3
"""
Deterministic OBS_FRAMES comparison for ALOE VQA (multiple-choice & descriptive).

Fixes ``start_idx`` instead of calling ``np.random.choice(valid_idx)`` at eval time,
avoids silently substituting random videos on missing slot keys, removes the need
for ``wandb`` or editing ``CLEVRER_video_fn2video_path.json``, and reports:
  - Per-subtype accuracy (descriptive, explanatory, predictive, counterfactual)
  - Multiple-choice exact-match AND per-choice accuracy (+ TP/TN/FP/FN in JSON/CSV)
  - Breakdown by intervention type (e.g., light_shift vs. torque_push)
  - Number of predicted (rolled-out) frames actually sampled per subtype
  - Pairwise deltas and McNemar flip counts (+ / - / net, exact p-value) vs. --ref_obs
  - Optional slot L_future MSE over [obs:160] when --gt_pkl is supplied

Example (Pendulum intervened sweep on eecs-s-sail2025):
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/pendulum/compare_obs_frames_mc.py \
    --obs_frames 96 100 128 \
    --index_csv "$HOME/Downloads/pendulum_output/intervened/index_intervention.csv" \
    --gt_pkl "$HOME/Downloads/pendulum_output/model/pendulum-videosaur-20261022-194905/extraction/pendulum_intervened_4slots_step=100000.pkl" \
    --output_json "$HOME/Downloads/pendulum_output/logs/obs_mc_compare.json" \
    --output_csv "$HOME/Downloads/pendulum_output/logs/obs_mc_compare.csv"
"""

from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Allow running directly without manually setting PYTHONPATH to slotformer.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SLOTFORMER_ROOT = _REPO_ROOT / "src" / "third_party" / "slotformer"
for _p in (str(_REPO_ROOT), str(_SLOTFORMER_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.custom_codes.obs_eval_utils import (  # noqa: E402
    SUBTYPE_ID_TO_NAME,
    SUBTYPE_NAME_TO_ID,
    compute_sample_indices,
    compute_valid_start_indices,
    flatten_summary_rows,
    format_comparison_report,
    load_intervention_types,
    lookup_intervention_type,
    summarize_predictions,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--obs_frames",
        type=int,
        nargs="+",
        default=[96, 100, 128],
        help="OBS_FRAMES values to compare (default: 96 100 128)",
    )
    p.add_argument(
        "--ref_obs",
        type=int,
        default=None,
        help="Reference OBS_FRAMES for deltas/McNemar flips (default: max of --obs_frames)",
    )
    p.add_argument(
        "--ckpt",
        default=None,
        help="ALOE checkpoint .pth path (default: newest under ~/Downloads/pendulum_output/aloe_runs)",
    )
    p.add_argument(
        "--config_template",
        default="src/third_party/slotformer/clevrer_vqa/configs/aloe_pendulum_intervened_obs{obs}.py",
        help="Per-OBS config template (used when --base_config is not provided)",
    )
    p.add_argument(
        "--base_config",
        default=None,
        help="Single ALOE config .py shared across all OBS_FRAMES (pair with --slots_template or --slots_paths)",
    )
    p.add_argument(
        "--slots_template",
        default=None,
        help="Rollout .pkl path template containing '{obs}'",
    )
    p.add_argument(
        "--slots_paths",
        nargs="*",
        default=None,
        help="Explicit OBS=PATH overrides, e.g. 96=/path/a.pkl 100=/path/b.pkl",
    )
    p.add_argument("--data_root", default=None, help="Override params.data_root")
    p.add_argument("--vocab_file", default=None, help="Override params.vocab_file")
    p.add_argument(
        "--split",
        default="val",
        help="Slot dict split key inside rollout .pkl (falls back to 'train' if absent)",
    )
    p.add_argument(
        "--questions_split",
        default=None,
        help="Question JSON split name under <data_root>/questions/<name>.json (default: --split)",
    )
    p.add_argument(
        "--index_csv",
        default=None,
        help="Path to index_intervention.csv (auto-detected next to data_root if omitted)",
    )
    p.add_argument("--video_col", default="video_id", help="CSV column containing video IDs")
    p.add_argument(
        "--type_col",
        default="intervention_type",
        help="CSV column containing intervention type",
    )
    p.add_argument(
        "--start_idx",
        type=int,
        default=0,
        help="Fixed deterministic start_idx for frame sampling (default: 0)",
    )
    p.add_argument(
        "--start_indices",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of fixed start_idx values to evaluate and pool deterministically",
    )
    p.add_argument(
        "--video_len",
        type=int,
        default=128,
        help="Logical window length matching CLEVRERSlotsVQADataset (default: 128)",
    )
    p.add_argument("--batch_size", type=int, default=None, help="Eval batch size override")
    p.add_argument(
        "--device",
        default="cuda",
        help="Torch device ('cuda' or 'cpu'; falls back to 'cpu' if CUDA unavailable)",
    )
    p.add_argument(
        "--gt_pkl",
        default=None,
        help="Optional extracted GT slots .pkl to also report slot L_future MSE over [obs:160]",
    )
    p.add_argument("--gt_split", default="train", help="Split key inside --gt_pkl (default: train)")
    p.add_argument(
        "--target_len",
        type=int,
        default=160,
        help="Rollout end frame (exclusive) for optional --gt_pkl MSE (default: 160)",
    )
    p.add_argument(
        "--strict_missing",
        action="store_true",
        help="Raise an error if any question's video is missing from rollout slots",
    )
    p.add_argument("--output_json", default=None, help="Optional path to save full summary & deltas JSON")
    p.add_argument("--output_csv", default=None, help="Optional path to save flattened summary CSV")
    p.add_argument(
        "--save_predictions",
        default=None,
        help="Optional JSONL path to save per-question predictions across all OBS_FRAMES",
    )
    return p.parse_args()


def _load_params(config_path: str | Path):
    cfg_path = Path(config_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"ALOE config not found: {cfg_path}")
    spec = importlib.util.spec_from_file_location(f"aloe_cfg_{cfg_path.stem}", str(cfg_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec from {cfg_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SlotFormerParams()


def _resolve_checkpoint(explicit_ckpt: str | None) -> str:
    if explicit_ckpt:
        if not Path(explicit_ckpt).exists():
            raise FileNotFoundError(f"Checkpoint not found: {explicit_ckpt}")
        return explicit_ckpt
    pattern = str(Path.home() / "Downloads/pendulum_output/aloe_runs/*/*/epoch/model_*.pth")
    matches = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    if not matches:
        raise FileNotFoundError(
            f"No --ckpt provided and no checkpoint found matching: {pattern}"
        )
    print(f"Auto-selected newest checkpoint: {matches[0]}")
    return matches[0]


def _parse_slots_overrides(items: list[str] | None) -> dict[int, str]:
    out: dict[int, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--slots_paths entries must be OBS=PATH, got: {item}")
        k, v = item.split("=", 1)
        out[int(k.strip())] = v.strip()
    return out


def _tokenize_text(text: str, q_vocab: dict[str, int], pad_num: int) -> tuple[np.ndarray, np.ndarray]:
    """Match CLEVRERVQADataset._tokenize_text() using NumPy-2-safe ``bool`` dtype."""
    words = [w for w in str(text).lower().replace("?", "").split(" ") if w]
    if len(words) > pad_num:
        raise ValueError(
            f"Text has {len(words)} tokens, exceeding pad length {pad_num}: {text!r}"
        )
    missing = [w for w in words if w not in q_vocab]
    if missing:
        raise KeyError(
            f"OOV question/choice token(s) {missing} in {text!r}. "
            "Rebuild vocab with all evaluated questions "
            "(see mystuff/debug/06_2026-12-02_94a3956_pendulum_pipeline.md Step 5.2)."
        )
    tokens = [q_vocab[w] for w in words]
    pad_mask = np.ones(pad_num, dtype=bool)
    pad_mask[: len(tokens)] = False
    tokens.extend([q_vocab["PAD"]] * (pad_num - len(tokens)))
    return np.asarray(tokens, dtype=np.int32), pad_mask


def _load_questions(
    data_root: str | Path,
    vocab_file: str | Path,
    questions_split: str,
    max_question_len: int,
    max_choice_len: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and tokenize descriptive (cls) and multiple-choice (mc) questions."""
    vocabs = json.loads(Path(vocab_file).read_text())
    q_vocab = vocabs["q_vocab"]
    a_vocab = vocabs["a_vocab"]

    q_path = Path(data_root) / "questions" / f"{questions_split}.json"
    if not q_path.exists():
        raise FileNotFoundError(f"Questions file not found: {q_path}")
    scenes = json.loads(q_path.read_text())

    cls_questions: list[dict[str, Any]] = []
    mc_questions: list[dict[str, Any]] = []
    for scene in scenes:
        vid_fn = scene["video_filename"]
        scene_idx = int(scene["scene_index"])
        for q in scene["questions"]:
            qtype = q["question_type"]
            if qtype not in SUBTYPE_NAME_TO_ID:
                raise ValueError(f"Unknown question_type '{qtype}' in {q_path}")
            base = {
                "scene_index": scene_idx,
                "video_filename": vid_fn,
                "question_id": int(q["question_id"]),
                "q_subtype": qtype,
                "q_subtype_id": SUBTYPE_NAME_TO_ID[qtype],
                "raw_question": q["question"],
            }
            if qtype == "descriptive":
                if "answer" not in q:
                    continue
                ans = str(q["answer"])
                if ans not in a_vocab:
                    raise KeyError(
                        f"OOV descriptive answer '{ans}' for question '{q['question']}'. "
                        "Rebuild vocab with all evaluated questions."
                    )
                toks, pmask = _tokenize_text(
                    q["question"], q_vocab, max_question_len + max_choice_len
                )
                base["q_tokens"] = toks
                base["q_pad_mask"] = pmask
                base["a_label"] = int(a_vocab[ans])
                cls_questions.append(base)
            else:
                q_toks, q_pmask = _tokenize_text(q["question"], q_vocab, max_question_len)
                c_toks_list, c_pmask_list, c_labels = [], [], []
                skip_missing_label = False
                for choice in q["choices"]:
                    if "answer" not in choice:
                        skip_missing_label = True
                        break
                    ct, cm = _tokenize_text(choice["choice"], q_vocab, max_choice_len)
                    c_toks_list.append(np.concatenate([q_toks, ct]))
                    c_pmask_list.append(np.concatenate([q_pmask, cm]))
                    c_labels.append(choice["answer"] == "correct")
                if skip_missing_label or not c_labels:
                    continue
                base["q_tokens"] = np.stack(c_toks_list, axis=0)
                base["q_pad_mask"] = np.stack(c_pmask_list, axis=0)
                base["choice_labels"] = c_labels
                mc_questions.append(base)

    return cls_questions, mc_questions


def _resolve_slot_key(video_filename: str, video_slots: dict[str, Any], slot_format: str) -> str | None:
    if slot_format == "pixel":
        try:
            vid_num = int(Path(video_filename).stem.split("_")[1])
            cand = f"{vid_num}_pixels.mp4"
            if cand in video_slots:
                return cand
        except (IndexError, ValueError):
            pass
    for cand in (video_filename, Path(video_filename).name, f"{Path(video_filename).stem}.mp4"):
        if cand in video_slots:
            return cand
    return None


def _compute_slot_mse_by_type(
    rollout_slots: dict[str, np.ndarray],
    gt_slots: dict[str, np.ndarray],
    type_map: dict[str, str] | None,
    obs_frames: int,
    target_len: int,
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[float]] = {}
    for vid_key, ro_arr in rollout_slots.items():
        if vid_key not in gt_slots:
            continue
        gt_arr = gt_slots[vid_key]
        if gt_arr.shape[0] < target_len or ro_arr.shape[0] < target_len:
            continue
        itype = lookup_intervention_type(type_map, vid_key)
        mse = float(np.mean((ro_arr[obs_frames:target_len] - gt_arr[obs_frames:target_len]) ** 2))
        buckets.setdefault(itype, []).append(mse)
    return {
        k: {"n": len(v), "mean": float(np.mean(v)), "std": float(np.std(v))}
        for k, v in sorted(buckets.items())
    }


def _evaluate_one_obs(
    model,
    video_slots: dict[str, np.ndarray],
    cls_questions: list[dict[str, Any]],
    mc_questions: list[dict[str, Any]],
    params,
    obs_frames: int,
    start_indices: list[int],
    video_len: int,
    batch_size: int,
    device,
    type_map: dict[str, str] | None,
    strict_missing: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    import torch

    first_key = next(iter(video_slots.keys()))
    slot_format = "video" if "video" in first_key else "pixel"
    n_sample_frames = int(params.n_sample_frames)
    records: list[dict[str, Any]] = []
    missing_videos: set[str] = set()

    def _get_item_emb(q: dict[str, Any], s_idx: int) -> tuple[np.ndarray, int] | None:
        key = _resolve_slot_key(q["video_filename"], video_slots, slot_format)
        if key is None:
            if strict_missing:
                raise KeyError(
                    f"Video '{q['video_filename']}' not found in rollout slots for obs={obs_frames}"
                )
            missing_videos.add(q["video_filename"])
            return None
        embs = np.asarray(video_slots[key])
        sample_idx = compute_sample_indices(
            start_idx=s_idx,
            n_sample_frames=n_sample_frames,
            video_len=video_len,
            embs_len=int(embs.shape[0]),
            q_subtype_id=q["q_subtype_id"],
        )
        n_pred = int(np.sum(sample_idx >= obs_frames))
        return embs[sample_idx], n_pred

    model.eval()
    with torch.no_grad():
        for s_idx in start_indices:
            # --- Descriptive (cls) batches ---
            cls_items: list[tuple[dict[str, Any], np.ndarray, int]] = []
            for q in cls_questions:
                res = _get_item_emb(q, s_idx)
                if res is not None:
                    cls_items.append((q, res[0], res[1]))

            for start in range(0, len(cls_items), batch_size):
                chunk = cls_items[start : start + batch_size]
                batch = {
                    "cls_video_emb": torch.from_numpy(np.stack([x[1] for x in chunk])).float().to(device),
                    "cls_q_tokens": torch.from_numpy(np.stack([x[0]["q_tokens"] for x in chunk])).long().to(device),
                    "cls_q_pad_mask": torch.from_numpy(np.stack([x[0]["q_pad_mask"] for x in chunk])).bool().to(device),
                    "mc_q_tokens": torch.empty((0, 0), dtype=torch.long, device=device),
                }
                logits = model(batch)["cls_answer_logits"]
                preds = logits.argmax(dim=-1).cpu().numpy()
                for (q, _, n_pred), pred_lbl in zip(chunk, preds):
                    records.append(
                        {
                            "obs_frames": int(obs_frames),
                            "start_idx": int(s_idx),
                            "scene_index": q["scene_index"],
                            "video_filename": q["video_filename"],
                            "question_id": q["question_id"],
                            "q_subtype": SUBTYPE_ID_TO_NAME[q["q_subtype_id"]],
                            "is_mc": False,
                            "intervention_type": lookup_intervention_type(type_map, q["video_filename"]),
                            "pred_label": int(pred_lbl),
                            "gt_label": int(q["a_label"]),
                            "correct": bool(int(pred_lbl) == int(q["a_label"])),
                            "n_pred_frames": int(n_pred),
                            "n_total_frames": n_sample_frames,
                        }
                    )

            # --- Multiple-choice (mc) batches ---
            mc_items: list[tuple[dict[str, Any], np.ndarray, int]] = []
            for q in mc_questions:
                res = _get_item_emb(q, s_idx)
                if res is not None:
                    mc_items.append((q, res[0], res[1]))

            for start in range(0, len(mc_items), batch_size):
                chunk = mc_items[start : start + batch_size]
                mc_flags = np.concatenate(
                    [np.full(len(x[0]["choice_labels"]), i, dtype=np.int64) for i, x in enumerate(chunk)]
                )
                batch = {
                    "cls_q_tokens": torch.empty((0, 0), dtype=torch.long, device=device),
                    "mc_video_emb": torch.from_numpy(np.stack([x[1] for x in chunk])).float().to(device),
                    "mc_q_tokens": torch.from_numpy(np.concatenate([x[0]["q_tokens"] for x in chunk], axis=0)).long().to(device),
                    "mc_q_pad_mask": torch.from_numpy(np.concatenate([x[0]["q_pad_mask"] for x in chunk], axis=0)).bool().to(device),
                    "mc_flag": torch.from_numpy(mc_flags).long().to(device),
                }
                logits = model(batch)["mc_answer_logits"].cpu().numpy()
                cursor = 0
                for q, _, n_pred in chunk:
                    k = len(q["choice_labels"])
                    c_logits = logits[cursor : cursor + k]
                    cursor += k
                    c_preds = [bool(v > 0.0) for v in c_logits]
                    c_labels = [bool(v) for v in q["choice_labels"]]
                    records.append(
                        {
                            "obs_frames": int(obs_frames),
                            "start_idx": int(s_idx),
                            "scene_index": q["scene_index"],
                            "video_filename": q["video_filename"],
                            "question_id": q["question_id"],
                            "q_subtype": SUBTYPE_ID_TO_NAME[q["q_subtype_id"]],
                            "is_mc": True,
                            "intervention_type": lookup_intervention_type(type_map, q["video_filename"]),
                            "choice_preds": c_preds,
                            "choice_labels": c_labels,
                            "choice_logits": [float(v) for v in c_logits],
                            "correct": all(p == y for p, y in zip(c_preds, c_labels)),
                            "n_pred_frames": int(n_pred),
                            "n_total_frames": n_sample_frames,
                        }
                    )

    return records, sorted(missing_videos)


def main() -> None:
    import torch
    from clevrer_vqa.models import build_model
    from src.custom_codes.obs_eval_utils import compute_pairwise_deltas

    args = parse_args()
    obs_list = sorted(set(int(o) for o in args.obs_frames))
    ref_obs = int(args.ref_obs) if args.ref_obs is not None else max(obs_list)
    if ref_obs not in obs_list:
        raise ValueError(f"--ref_obs {ref_obs} must be one of --obs_frames {obs_list}")

    start_indices = (
        [int(x) for x in args.start_indices]
        if args.start_indices is not None
        else [int(args.start_idx)]
    )
    ckpt_path = _resolve_checkpoint(args.ckpt)
    slots_overrides = _parse_slots_overrides(args.slots_paths)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"Device: {device} | Checkpoint: {ckpt_path} | start_indices: {start_indices} | ref_obs: {ref_obs}")

    ckpt_raw = torch.load(ckpt_path, map_location="cpu")
    ckpt_state = ckpt_raw.get("state_dict", ckpt_raw)

    gt_slots = None
    if args.gt_pkl:
        with open(args.gt_pkl, "rb") as f:
            gt_all = pickle.load(f)
        if args.gt_split in gt_all:
            gt_slots = gt_all[args.gt_split]
        else:
            fallback = next(iter(gt_all.keys()))
            print(f"Warning: --gt_split '{args.gt_split}' not found in {args.gt_pkl}; using '{fallback}'")
            gt_slots = gt_all[fallback]

    cached_model = None
    cached_cfg_key = None
    cached_questions: dict[tuple[str, str, str, int, int], tuple[list, list]] = {}
    type_map: dict[str, str] | None = None
    loaded_csv_path: str | None = None

    records_by_obs: dict[int, list[dict[str, Any]]] = {}
    summaries_by_obs: dict[int, dict[str, Any]] = {}

    for obs in obs_list:
        cfg_path = args.base_config if args.base_config else args.config_template.format(obs=obs)
        params = _load_params(cfg_path)
        if args.data_root:
            params.data_root = args.data_root
        if args.vocab_file:
            params.vocab_file = args.vocab_file

        if obs in slots_overrides:
            slots_path = slots_overrides[obs]
        elif args.slots_template:
            slots_path = args.slots_template.format(obs=obs)
        else:
            slots_path = params.slots_root

        if not Path(slots_path).exists():
            raise FileNotFoundError(f"Rollout slots .pkl not found for obs={obs}: {slots_path}")

        valid_starts = compute_valid_start_indices(args.video_len, int(params.n_sample_frames))
        bad_starts = [s for s in start_indices if s not in valid_starts]
        if bad_starts:
            raise ValueError(
                f"start_idx value(s) {bad_starts} outside valid range {valid_starts} "
                f"for video_len={args.video_len}, n_sample_frames={params.n_sample_frames}"
            )

        if type_map is None:
            csv_cand = args.index_csv
            if csv_cand is None:
                auto_csv = Path(params.data_root).parent / "intervened" / "index_intervention.csv"
                if auto_csv.exists():
                    csv_cand = str(auto_csv)
            if csv_cand:
                type_map = load_intervention_types(
                    csv_cand, video_col=args.video_col, type_col=args.type_col
                )
                loaded_csv_path = csv_cand
                print(f"Loaded intervention metadata from: {csv_cand}")

        q_split = args.questions_split or args.split
        q_cache_key = (
            str(params.data_root),
            str(params.vocab_file),
            q_split,
            int(params.max_question_len),
            int(params.max_choice_len),
        )
        if q_cache_key not in cached_questions:
            cached_questions[q_cache_key] = _load_questions(
                data_root=params.data_root,
                vocab_file=params.vocab_file,
                questions_split=q_split,
                max_question_len=int(params.max_question_len),
                max_choice_len=int(params.max_choice_len),
            )
        cls_qs, mc_qs = cached_questions[q_cache_key]

        # Reuse model across OBS values when config architecture matches.
        cfg_key = (
            str(params.vocab_file),
            int(params.max_question_len),
            int(params.max_choice_len),
            int(params.n_sample_frames),
            int(params.max_n_objects),
            int(params.slot_size),
        )
        if cached_model is None or cfg_key != cached_cfg_key:
            cached_model = build_model(params).to(device).eval()
            cached_model.load_state_dict(ckpt_state)
            cached_cfg_key = cfg_key

        with open(slots_path, "rb") as f:
            slots_all = pickle.load(f)
        if args.split in slots_all:
            video_slots = slots_all[args.split]
        elif "train" in slots_all:
            print(
                f"Note: split '{args.split}' not found in {slots_path}; using 'train' split."
            )
            video_slots = slots_all["train"]
        else:
            raise KeyError(
                f"Neither '{args.split}' nor 'train' found in {slots_path}: {list(slots_all.keys())}"
            )

        bs = int(args.batch_size) if args.batch_size is not None else int(params.val_batch_size)
        print(
            f"\nEvaluating OBS_FRAMES={obs} | slots={slots_path} | "
            f"cls_q={len(cls_qs)}, mc_q={len(mc_qs)}, videos={len(video_slots)}"
        )
        recs, missing = _evaluate_one_obs(
            model=cached_model,
            video_slots=video_slots,
            cls_questions=cls_qs,
            mc_questions=mc_qs,
            params=params,
            obs_frames=obs,
            start_indices=start_indices,
            video_len=args.video_len,
            batch_size=bs,
            device=device,
            type_map=type_map,
            strict_missing=args.strict_missing,
        )
        if missing:
            print(f"Warning: {len(missing)} question video(s) missing from rollout slots (skipped).")

        slot_mse = None
        if gt_slots is not None:
            slot_mse = _compute_slot_mse_by_type(
                rollout_slots=video_slots,
                gt_slots=gt_slots,
                type_map=type_map,
                obs_frames=obs,
                target_len=args.target_len,
            )

        records_by_obs[obs] = recs
        summaries_by_obs[obs] = summarize_predictions(
            records=recs,
            obs_frames=obs,
            missing_videos=missing,
            slot_mse_by_type=slot_mse,
        )

    deltas_by_obs: dict[int, dict[str, Any]] = {}
    for obs in obs_list:
        if obs == ref_obs:
            continue
        deltas_by_obs[obs] = compute_pairwise_deltas(
            obs_records=records_by_obs[obs],
            ref_records=records_by_obs[ref_obs],
            obs_frames=obs,
            ref_obs_frames=ref_obs,
        )

    report = format_comparison_report(summaries_by_obs, deltas_by_obs, ref_obs=ref_obs)
    print(report)

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": {
                "ckpt": ckpt_path,
                "obs_frames": obs_list,
                "ref_obs": ref_obs,
                "start_indices": start_indices,
                "video_len": args.video_len,
                "split": args.split,
                "questions_split": args.questions_split or args.split,
                "index_csv": loaded_csv_path,
                "gt_pkl": args.gt_pkl,
            },
            "summaries": {str(k): v for k, v in summaries_by_obs.items()},
            "deltas_vs_ref": {str(k): v for k, v in deltas_by_obs.items()},
        }
        out_json.write_text(json.dumps(payload, indent=2))
        print(f"\nSaved JSON summary -> {out_json}")

    if args.output_csv:
        out_csv = Path(args.output_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        rows = flatten_summary_rows(summaries_by_obs, deltas_by_obs, ref_obs=ref_obs)
        if rows:
            with open(out_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"Saved CSV summary -> {out_csv}")

    if args.save_predictions:
        out_pred = Path(args.save_predictions)
        out_pred.parent.mkdir(parents=True, exist_ok=True)
        with open(out_pred, "w") as f:
            for obs in obs_list:
                for rec in records_by_obs[obs]:
                    f.write(json.dumps(rec) + "\n")
        print(f"Saved per-question predictions -> {out_pred}")


if __name__ == "__main__":
    main()
