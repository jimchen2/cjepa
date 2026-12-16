#!/usr/bin/env python3
"""
Infer per-video parent/child slot roles from paired original & intervened VideoSAUR slots.

Because VideoSAUR slots are permutation-equivariant across videos, slot 0 is not
guaranteed to represent the same physical object or light source in every video.
This script compares extracted original slots against intervened slots (e.g.,
``light_shift`` / ``torque_push`` in Pendulum) and writes a JSON file consumable
by ``train_causalwm_from_clevrer_slot.py`` via ``causal.causal_roles_path=...``.

Example:
  PYTHONPATH=. python scripts/pendulum/infer_causal_slots.py \
    --orig_pkl "$EXT/pendulum_videosaur_4slots_step=100000.pkl" \
    --intervened_pkl "$EXT/pendulum_intervened_4slots_step=100000.pkl" \
    --index_csv "$HOME/Downloads/pendulum_output/intervened/index_intervention.csv" \
    --output "$EXT/causal_roles_pendulum.json" \
    --strategy onset_order \
    --t_start 96 --t_end 160
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

from src.custom_codes.causal_graph_utils import (
    VALID_MATCH_MODES,
    VALID_ROLE_STRATEGIES,
    infer_roles_from_slot_diffs,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--orig_pkl", required=True, help="Original extracted VideoSAUR slots .pkl")
    p.add_argument("--intervened_pkl", required=True, help="Intervened extracted slots .pkl")
    p.add_argument("--index_csv", default=None, help="Optional index_intervention.csv metadata")
    p.add_argument("--split", default="train", help="Split key inside the .pkl dicts (default: train)")
    p.add_argument("--video_col", default="video_id", help="CSV column containing video IDs")
    p.add_argument(
        "--type_col",
        default="intervention_type",
        help="CSV column containing intervention type (e.g., light_shift, torque_push)",
    )
    p.add_argument(
        "--intervention_types",
        nargs="*",
        default=None,
        help="Optional subset of intervention types to include (e.g., light_shift torque_push)",
    )
    p.add_argument("--output", required=True, help="Output JSON path")
    p.add_argument(
        "--strategy",
        default="topk_shift",
        choices=VALID_ROLE_STRATEGIES,
        help="How to assign parent vs. child slots from shift scores",
    )
    p.add_argument(
        "--match_slots",
        default="none",
        choices=VALID_MATCH_MODES,
        help="Whether to align intervened slots to original slots at t=0 before diffing",
    )
    p.add_argument("--t_start", type=int, default=0, help="Start frame for diff window")
    p.add_argument("--t_end", type=int, default=None, help="End frame (exclusive) for diff window")
    p.add_argument("--top_k_parents", type=int, default=1, help="Number of parent slots per video")
    p.add_argument(
        "--child_min_ratio",
        type=float,
        default=0.05,
        help="Min shift ratio relative to max slot MSE to classify a slot as affected child",
    )
    p.add_argument(
        "--onset_frac",
        type=float,
        default=0.25,
        help="Fraction of a slot's max MSE used to define its shift onset frame",
    )
    p.add_argument(
        "--swap_roles",
        action="store_true",
        help="Swap inferred parent_slots and child_slots (for causal direction ablations)",
    )
    return p.parse_args()


def _resolve_video_key(vid_id: str, slot_dict: dict) -> str | None:
    vid_id = str(vid_id).strip()
    for cand in (vid_id, f"{vid_id}.mp4", Path(vid_id).name, f"{Path(vid_id).stem}.mp4"):
        if cand in slot_dict:
            return cand
    return None


def main() -> None:
    args = parse_args()

    with open(args.orig_pkl, "rb") as f:
        orig_all = pickle.load(f)
    with open(args.intervened_pkl, "rb") as f:
        shift_all = pickle.load(f)

    if args.split not in orig_all:
        raise KeyError(f"Split '{args.split}' not found in {args.orig_pkl}: {list(orig_all.keys())}")
    if args.split not in shift_all:
        raise KeyError(
            f"Split '{args.split}' not found in {args.intervened_pkl}: {list(shift_all.keys())}"
        )

    orig_split = orig_all[args.split]
    shift_split = shift_all[args.split]

    type_map: dict[str, str] = {}
    pairs: list[tuple[str, str | None]] = []
    allowed_types = set(args.intervention_types) if args.intervention_types else None

    if args.index_csv is not None:
        with open(args.index_csv, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                vid_id = row[args.video_col]
                itype = row.get(args.type_col)
                if allowed_types is not None and itype not in allowed_types:
                    continue
                k_orig = _resolve_video_key(vid_id, orig_split)
                k_shift = _resolve_video_key(vid_id, shift_split)
                if k_orig is not None and k_shift is not None:
                    pairs.append((k_orig, itype))
                    type_map[k_orig] = str(itype)
    else:
        for k in sorted(set(orig_split.keys()) & set(shift_split.keys())):
            pairs.append((k, None))

    if not pairs:
        raise RuntimeError("No overlapping original/intervened videos found.")

    videos_out: dict[str, dict] = {}
    parent_counter: Counter[int] = Counter()
    child_counter: Counter[int] = Counter()
    num_slots = None

    for vid_key, itype in pairs:
        shift_key = _resolve_video_key(vid_key, shift_split)
        if shift_key is None:
            continue
        orig_arr = orig_split[vid_key]
        shift_arr = shift_split[shift_key]
        if num_slots is None:
            num_slots = int(np.asarray(orig_arr).shape[1])

        role_info = infer_roles_from_slot_diffs(
            orig_arr,
            shift_arr,
            strategy=args.strategy,
            t_start=args.t_start,
            t_end=args.t_end,
            top_k_parents=args.top_k_parents,
            child_min_ratio=args.child_min_ratio,
            onset_frac=args.onset_frac,
            match_slots=args.match_slots,
            swap_roles=args.swap_roles,
        )
        if itype is not None:
            role_info["intervention_type"] = itype
        videos_out[vid_key] = role_info
        parent_counter.update(role_info["parent_slots"])
        child_counter.update(role_info["child_slots"])

    payload = {
        "meta": {
            "orig_pkl": str(args.orig_pkl),
            "intervened_pkl": str(args.intervened_pkl),
            "index_csv": str(args.index_csv) if args.index_csv else None,
            "split": args.split,
            "num_slots": num_slots,
            "num_videos": len(videos_out),
            "strategy": args.strategy,
            "match_slots": args.match_slots,
            "t_start": args.t_start,
            "t_end": args.t_end,
            "top_k_parents": args.top_k_parents,
            "child_min_ratio": args.child_min_ratio,
            "onset_frac": args.onset_frac,
            "swap_roles": args.swap_roles,
            "parent_slot_counts": dict(sorted(parent_counter.items())),
            "child_slot_counts": dict(sorted(child_counter.items())),
        },
        "videos": videos_out,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))

    print(f"Wrote causal roles for {len(videos_out)} videos -> {out_path}")
    print(f"  parent_slot_counts: {dict(sorted(parent_counter.items()))}")
    print(f"  child_slot_counts : {dict(sorted(child_counter.items()))}")


if __name__ == "__main__":
    main()
