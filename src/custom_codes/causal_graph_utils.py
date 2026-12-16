"""Utilities for inferring, storing, and loading per-video causal slot graphs."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np


VALID_ROLE_STRATEGIES = ("topk_shift", "onset_order", "intervened_to_all")
VALID_MATCH_MODES = ("none", "hungarian_t0")


def parse_int_list(value: Any) -> list[int] | None:
    """Parse None, int, comma-separated string, or sequence into list[int]."""
    if value is None:
        return None
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        return [int(tok.strip()) for tok in s.split(",") if tok.strip()]
    return [int(x) for x in value]


def build_bipartite_adj(
    num_slots: int,
    parent_slots: list[int],
    child_slots: list[int],
) -> np.ndarray:
    """Build bool adjacency (S, S) where adj[parent, child] = True."""
    adj = np.zeros((num_slots, num_slots), dtype=bool)
    for p in parent_slots:
        if not (0 <= int(p) < num_slots):
            raise ValueError(f"parent slot {p} out of range [0, {num_slots})")
    for c in child_slots:
        if not (0 <= int(c) < num_slots):
            raise ValueError(f"child slot {c} out of range [0, {num_slots})")
    for p in parent_slots:
        for c in child_slots:
            if int(p) != int(c):
                adj[int(p), int(c)] = True
    return adj


def _min_cost_assignment(cost: np.ndarray) -> np.ndarray:
    """Return column index permutation assigning row i -> col perm[i] with min sum cost."""
    n = cost.shape[0]
    try:
        from scipy.optimize import linear_sum_assignment

        _, col_ind = linear_sum_assignment(cost)
        return col_ind
    except ImportError:
        if n <= 8:
            best_perm = None
            best_cost = float("inf")
            for perm in itertools.permutations(range(n)):
                total = sum(float(cost[i, perm[i]]) for i in range(n))
                if total < best_cost:
                    best_cost = total
                    best_perm = perm
            return np.asarray(best_perm, dtype=np.int64)
        # Greedy fallback for large slot counts without scipy
        used = set()
        perm = np.zeros(n, dtype=np.int64)
        for i in range(n):
            candidates = [(float(cost[i, j]), j) for j in range(n) if j not in used]
            _, best_j = min(candidates)
            perm[i] = best_j
            used.add(best_j)
        return perm


def align_slots_to_reference(
    ref_frame: np.ndarray,
    target_slots: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reorder ``target_slots`` ([T, S, D]) so slot indices match ``ref_frame`` ([S, D]) at t=0.

    Returns:
        aligned_slots: [T, S, D]
        perm: [S] permutation applied to slot axis (aligned[:, i] = target[:, perm[i]])
    """
    ref = np.asarray(ref_frame, dtype=np.float32)
    tgt0 = np.asarray(target_slots[0], dtype=np.float32)
    diff = ref[:, None, :] - tgt0[None, :, :]  # (S, S, D)
    cost = np.mean(diff * diff, axis=-1)  # (S, S)
    perm = _min_cost_assignment(cost)
    return np.asarray(target_slots)[:, perm, :], perm


def compute_slot_intervention_scores(
    orig_slots: np.ndarray,
    shift_slots: np.ndarray,
    t_start: int = 0,
    t_end: int | None = None,
    onset_frac: float = 0.25,
    match_slots: str = "none",
) -> dict[str, Any]:
    """
    Compare paired original vs. intervened slot trajectories ``[T, S, D]``.

    Returns per-slot mean MSE shift, max MSE shift, onset frame (relative to t_start),
    and optional t=0 slot alignment permutation.
    """
    if match_slots not in VALID_MATCH_MODES:
        raise ValueError(f"match_slots '{match_slots}' not in {VALID_MATCH_MODES}")

    orig = np.asarray(orig_slots, dtype=np.float32)
    shift = np.asarray(shift_slots, dtype=np.float32)
    if orig.ndim != 3 or shift.ndim != 3 or orig.shape[1:] != shift.shape[1:]:
        raise ValueError(
            f"Expected matching [T, S, D] slot arrays, got {orig.shape} and {shift.shape}"
        )

    t_len = min(orig.shape[0], shift.shape[0])
    if t_end is None:
        t_end = t_len
    t_start = max(0, min(int(t_start), t_len))
    t_end = max(t_start, min(int(t_end), t_len))
    if t_end == t_start:
        raise ValueError(f"Empty frame window [{t_start}, {t_end}) for length {t_len}")

    perm = np.arange(orig.shape[1], dtype=np.int64)
    if match_slots == "hungarian_t0":
        shift, perm = align_slots_to_reference(orig[0], shift)

    orig_w = orig[t_start:t_end]
    shift_w = shift[t_start:t_end]
    per_frame_mse = np.mean((shift_w - orig_w) ** 2, axis=-1)  # (W, S)

    mean_scores = np.mean(per_frame_mse, axis=0)
    max_scores = np.max(per_frame_mse, axis=0)

    win_len, num_slots = per_frame_mse.shape
    onset_frames = np.full(num_slots, win_len, dtype=np.int64)
    for s in range(num_slots):
        if max_scores[s] > 1e-12:
            hits = np.where(per_frame_mse[:, s] >= onset_frac * max_scores[s])[0]
            if hits.size > 0:
                onset_frames[s] = int(hits[0])

    return {
        "mean_scores": mean_scores,
        "max_scores": max_scores,
        "onset_frames": onset_frames,
        "t_start": t_start,
        "t_end": t_end,
        "perm": perm,
    }


def infer_roles_from_slot_diffs(
    orig_slots: np.ndarray,
    shift_slots: np.ndarray,
    strategy: str = "topk_shift",
    t_start: int = 0,
    t_end: int | None = None,
    top_k_parents: int = 1,
    child_min_ratio: float = 0.05,
    onset_frac: float = 0.25,
    match_slots: str = "none",
    swap_roles: bool = False,
) -> dict[str, Any]:
    """
    Infer parent/child slot roles and a directed adjacency matrix from an intervention pair.

    Strategies:
      - ``topk_shift``: top ``top_k_parents`` slots by mean MSE shift are parents; remaining
        slots with score >= ``child_min_ratio * max_score`` are children (or all remaining
        slots if none exceed the threshold).
      - ``onset_order``: among slots with score >= ``child_min_ratio * max_score``, the
        earliest-shifting ``top_k_parents`` slots are parents and later-shifting slots are
        children.
      - ``intervened_to_all``: highest-shifting slot is parent; all other slots are children.
    """
    if strategy not in VALID_ROLE_STRATEGIES:
        raise ValueError(f"strategy '{strategy}' not in {VALID_ROLE_STRATEGIES}")

    stats = compute_slot_intervention_scores(
        orig_slots,
        shift_slots,
        t_start=t_start,
        t_end=t_end,
        onset_frac=onset_frac,
        match_slots=match_slots,
    )
    mean_scores = stats["mean_scores"]
    onset_frames = stats["onset_frames"]
    num_slots = int(mean_scores.shape[0])
    max_score = float(np.max(mean_scores))
    k = max(1, min(int(top_k_parents), max(1, num_slots - 1)))

    if strategy == "intervened_to_all":
        order = sorted(range(num_slots), key=lambda s: float(mean_scores[s]), reverse=True)
        parents = order[:k]
        children = order[k:]
    elif strategy == "onset_order":
        active = [
            s for s in range(num_slots) if float(mean_scores[s]) >= child_min_ratio * max_score
        ]
        if len(active) < 2:
            active = sorted(range(num_slots), key=lambda s: float(mean_scores[s]), reverse=True)
        active_sorted = sorted(
            active, key=lambda s: (int(onset_frames[s]), -float(mean_scores[s]))
        )
        parents = active_sorted[:k]
        children = active_sorted[k:]
    else:  # topk_shift
        order = sorted(range(num_slots), key=lambda s: float(mean_scores[s]), reverse=True)
        parents = order[:k]
        children = [
            s for s in order[k:] if float(mean_scores[s]) >= child_min_ratio * max_score
        ]
        if not children:
            children = order[k:]

    if swap_roles:
        parents, children = children, parents

    adj = build_bipartite_adj(num_slots, parents, children)
    return {
        "parent_slots": [int(i) for i in parents],
        "child_slots": [int(i) for i in children],
        "causal_adj": adj.astype(int).tolist(),
        "slot_mean_mse": [float(x) for x in mean_scores],
        "slot_max_mse": [float(x) for x in stats["max_scores"]],
        "slot_onset_rel_frame": [int(x) for x in onset_frames],
        "alignment_perm": [int(x) for x in stats["perm"]],
        "t_start": int(stats["t_start"]),
        "t_end": int(stats["t_end"]),
    }


def load_causal_roles(path: str | Path, num_slots: int) -> dict[str, np.ndarray]:
    """
    Load per-video causal adjacency matrices from a JSON file created by ``infer_causal_slots.py``.

    Accepts either:
      - ``{"videos": {video_key: {"causal_adj": [[...]] | "parent_slots"/"child_slots"}}}``
      - flat ``{video_key: {"causal_adj": [[...]] | "parent_slots"/"child_slots"}}``
    """
    payload = json.loads(Path(path).read_text())
    entries = payload["videos"] if isinstance(payload, dict) and "videos" in payload else payload
    if not isinstance(entries, dict):
        raise ValueError(f"Expected dict in causal roles JSON at {path}")

    out: dict[str, np.ndarray] = {}
    for vid_key, spec in entries.items():
        if isinstance(spec, dict) and "causal_adj" in spec:
            adj = np.asarray(spec["causal_adj"], dtype=bool)
            if adj.shape != (num_slots, num_slots):
                raise ValueError(
                    f"Video '{vid_key}' causal_adj shape {adj.shape} != ({num_slots}, {num_slots})"
                )
            adj = adj.copy()
            np.fill_diagonal(adj, False)
        elif isinstance(spec, dict) and "parent_slots" in spec and "child_slots" in spec:
            adj = build_bipartite_adj(num_slots, spec["parent_slots"], spec["child_slots"])
        else:
            raise ValueError(
                f"Video '{vid_key}' entry must contain 'causal_adj' or 'parent_slots'+'child_slots'"
            )
        out[str(vid_key)] = adj
    return out


def lookup_causal_adj(
    causal_roles: dict[str, np.ndarray],
    video_key: str,
) -> np.ndarray | None:
    """Look up a video's adjacency matrix trying exact key, basename, stem, and stem.mp4."""
    p = Path(video_key)
    candidates = (video_key, p.name, p.stem, f"{p.stem}.mp4")
    for cand in candidates:
        if cand in causal_roles:
            return causal_roles[cand]
    return None
