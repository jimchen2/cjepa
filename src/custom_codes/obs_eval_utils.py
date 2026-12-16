"""Utilities for deterministic OBS_FRAMES multiple-choice VQA comparison."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np


SUBTYPE_ID_TO_NAME: dict[int, str] = {
    0: "descriptive",
    1: "explanatory",
    2: "predictive",
    3: "counterfactual",
}
SUBTYPE_NAME_TO_ID: dict[str, int] = {v: k for k, v in SUBTYPE_ID_TO_NAME.items()}
MC_SUBTYPES: tuple[str, ...] = ("explanatory", "predictive", "counterfactual")
ALL_SUBTYPES: tuple[str, ...] = ("descriptive", *MC_SUBTYPES)


def compute_valid_start_indices(video_len: int, n_sample_frames: int) -> list[int]:
    """Return valid start_idx values matching CLEVRERVQADataset.get_sample_idx()."""
    frame_offset = video_len // n_sample_frames
    max_start_idx = video_len - (n_sample_frames - 1) * frame_offset
    return list(range(max(1, max_start_idx)))


def compute_sample_indices(
    start_idx: int,
    n_sample_frames: int,
    video_len: int,
    embs_len: int,
    q_subtype_id: int,
) -> np.ndarray:
    """
    Compute exact sampled frame indices matching CLEVRERSlotsVQADataset._get_slots().

    Predictive questions (``q_subtype_id == 2``) shift forward by ``embs_len - video_len``
    when the loaded rollout has ``embs_len > 150`` (e.g., 160 -> frames 32..159).
    All other subtypes sample from the first ``video_len`` frames (0..127).
    """
    frame_offset = video_len // n_sample_frames
    eff_start = int(start_idx)
    if q_subtype_id == 2 and embs_len > 150:
        eff_start += embs_len - video_len
    return np.array(
        [eff_start + n * frame_offset for n in range(n_sample_frames)],
        dtype=np.int64,
    )


def _normalize_video_stem(name: str) -> str:
    return Path(str(name).strip()).stem


def load_intervention_types(
    csv_path: str | Path,
    video_col: str = "video_id",
    type_col: str = "intervention_type",
) -> dict[str, str]:
    """Load mapping from video filename / stem -> intervention_type from CSV."""
    mapping: dict[str, str] = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {csv_path}")
        if video_col not in reader.fieldnames:
            raise KeyError(
                f"Column '{video_col}' not found in {csv_path}; available: {reader.fieldnames}"
            )
        if type_col not in reader.fieldnames:
            raise KeyError(
                f"Column '{type_col}' not found in {csv_path}; available: {reader.fieldnames}"
            )
        for row in reader:
            vid = str(row[video_col]).strip()
            itype = str(row[type_col]).strip()
            if not vid:
                continue
            stem = _normalize_video_stem(vid)
            mapping[vid] = itype
            mapping[stem] = itype
            mapping[f"{stem}.mp4"] = itype
    return mapping


def lookup_intervention_type(
    type_map: dict[str, str] | None,
    video_filename: str,
    default: str = "unknown",
) -> str:
    """Look up intervention type for a video filename, trying exact, basename, and stem."""
    if not type_map:
        return default
    p = Path(video_filename)
    for cand in (video_filename, p.name, p.stem, f"{p.stem}.mp4"):
        if cand in type_map:
            return type_map[cand]
    return default


def mcnemar_p_value(gained: int, lost: int) -> float | None:
    """
    Two-sided McNemar p-value comparing discordant counts ``gained`` vs ``lost``.

    Uses exact binomial test for ``n = gained + lost <= 100`` and continuity-corrected
    normal approximation for larger ``n``. Returns None if ``n == 0``.
    """
    n = int(gained) + int(lost)
    if n <= 0:
        return None
    k = min(int(gained), int(lost))
    if n <= 100:
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
        return float(min(1.0, 2.0 * tail))
    z = max(0.0, abs(int(gained) - int(lost)) - 1.0) / math.sqrt(n)
    return float(math.erfc(z / math.sqrt(2.0)))


def _summarize_bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate descriptive, MC exact-match, MC per-choice, and per-subtype metrics."""
    desc_recs = [r for r in records if not r["is_mc"]]
    mc_recs = [r for r in records if r["is_mc"]]

    def _agg_cls(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0, "acc": None, "avg_pred_frames": None, "n_total_frames": None}
        n = len(sub)
        return {
            "n": n,
            "acc": sum(1 for r in sub if r["correct"]) / n,
            "avg_pred_frames": sum(r["n_pred_frames"] for r in sub) / n,
            "n_total_frames": sub[0]["n_total_frames"],
        }

    def _agg_mc(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {
                "n_q": 0,
                "exact_acc": None,
                "n_choices": 0,
                "choice_acc": None,
                "choice_tp": 0,
                "choice_tn": 0,
                "choice_fp": 0,
                "choice_fn": 0,
                "avg_pred_frames": None,
                "n_total_frames": None,
            }
        n_q = len(sub)
        exact_corr = sum(1 for r in sub if r["correct"])
        n_choices = 0
        c_corr = tp = tn = fp = fn = 0
        for r in sub:
            preds = r["choice_preds"]
            labels = r["choice_labels"]
            for p, y in zip(preds, labels):
                n_choices += 1
                if p == y:
                    c_corr += 1
                if p and y:
                    tp += 1
                elif not p and not y:
                    tn += 1
                elif p and not y:
                    fp += 1
                else:
                    fn += 1
        return {
            "n_q": n_q,
            "exact_acc": exact_corr / n_q,
            "n_choices": n_choices,
            "choice_acc": (c_corr / n_choices) if n_choices > 0 else None,
            "choice_tp": tp,
            "choice_tn": tn,
            "choice_fp": fp,
            "choice_fn": fn,
            "avg_pred_frames": sum(r["n_pred_frames"] for r in sub) / n_q,
            "n_total_frames": sub[0]["n_total_frames"],
        }

    out: dict[str, Any] = {
        "n_total_questions": len(records),
        "descriptive": _agg_cls(desc_recs),
        "multiple-choice": _agg_mc(mc_recs),
    }
    for subtype in MC_SUBTYPES:
        out[subtype] = _agg_mc([r for r in mc_recs if r["q_subtype"] == subtype])
    return out


def summarize_predictions(
    records: list[dict[str, Any]],
    obs_frames: int,
    missing_videos: list[str] | None = None,
    slot_mse_by_type: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute overall and per-intervention-type summary metrics for one OBS_FRAMES setting."""
    itypes = sorted({r.get("intervention_type", "unknown") for r in records})
    by_itype: dict[str, dict[str, Any]] = {}
    for itype in itypes:
        by_itype[itype] = _summarize_bucket(
            [r for r in records if r.get("intervention_type", "unknown") == itype]
        )

    return {
        "obs_frames": int(obs_frames),
        "overall": _summarize_bucket(records),
        "by_intervention_type": by_itype,
        "missing_videos": sorted(set(missing_videos or [])),
        "slot_mse_by_type": slot_mse_by_type or {},
    }


def _record_key(rec: dict[str, Any]) -> tuple[str, int, int]:
    return (str(rec["video_filename"]), int(rec["question_id"]), int(rec["start_idx"]))


def _delta_bucket(
    obs_recs: list[dict[str, Any]],
    ref_map: dict[tuple[str, int, int], dict[str, Any]],
) -> dict[str, Any]:
    """Compute aligned exact-match & per-choice deltas and McNemar flip counts."""
    paired: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for r_obs in obs_recs:
        k = _record_key(r_obs)
        if k in ref_map:
            paired.append((r_obs, ref_map[k]))

    def _pair_cls(sub: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        if not sub:
            return {
                "n": 0,
                "delta_acc": None,
                "gained": 0,
                "lost": 0,
                "net": 0,
                "mcnemar_p": None,
            }
        n = len(sub)
        obs_c = sum(1 for o, _ in sub if o["correct"])
        ref_c = sum(1 for _, rf in sub if rf["correct"])
        gained = sum(1 for o, rf in sub if o["correct"] and not rf["correct"])
        lost = sum(1 for o, rf in sub if not o["correct"] and rf["correct"])
        return {
            "n": n,
            "delta_acc": (obs_c - ref_c) / n,
            "gained": gained,
            "lost": lost,
            "net": gained - lost,
            "mcnemar_p": mcnemar_p_value(gained, lost),
        }

    def _pair_mc(sub: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        if not sub:
            return {
                "n_q": 0,
                "delta_exact_acc": None,
                "gained": 0,
                "lost": 0,
                "net": 0,
                "mcnemar_p": None,
                "n_choices": 0,
                "delta_choice_acc": None,
                "choice_gained": 0,
                "choice_lost": 0,
                "choice_net": 0,
                "choice_mcnemar_p": None,
            }
        n_q = len(sub)
        obs_q = sum(1 for o, _ in sub if o["correct"])
        ref_q = sum(1 for _, rf in sub if rf["correct"])
        gained = sum(1 for o, rf in sub if o["correct"] and not rf["correct"])
        lost = sum(1 for o, rf in sub if not o["correct"] and rf["correct"])

        n_choices = obs_c = ref_c = c_gain = c_lost = 0
        for o, rf in sub:
            for po, pr, y in zip(o["choice_preds"], rf["choice_preds"], o["choice_labels"]):
                n_choices += 1
                oc = (po == y)
                rc = (pr == y)
                obs_c += int(oc)
                ref_c += int(rc)
                if oc and not rc:
                    c_gain += 1
                elif rc and not oc:
                    c_lost += 1

        return {
            "n_q": n_q,
            "delta_exact_acc": (obs_q - ref_q) / n_q,
            "gained": gained,
            "lost": lost,
            "net": gained - lost,
            "mcnemar_p": mcnemar_p_value(gained, lost),
            "n_choices": n_choices,
            "delta_choice_acc": ((obs_c - ref_c) / n_choices) if n_choices > 0 else None,
            "choice_gained": c_gain,
            "choice_lost": c_lost,
            "choice_net": c_gain - c_lost,
            "choice_mcnemar_p": mcnemar_p_value(c_gain, c_lost),
        }

    desc_pairs = [(o, rf) for o, rf in paired if not o["is_mc"]]
    mc_pairs = [(o, rf) for o, rf in paired if o["is_mc"]]
    out: dict[str, Any] = {
        "n_paired": len(paired),
        "descriptive": _pair_cls(desc_pairs),
        "multiple-choice": _pair_mc(mc_pairs),
    }
    for subtype in MC_SUBTYPES:
        out[subtype] = _pair_mc([(o, rf) for o, rf in mc_pairs if o["q_subtype"] == subtype])
    return out


def compute_pairwise_deltas(
    obs_records: list[dict[str, Any]],
    ref_records: list[dict[str, Any]],
    obs_frames: int,
    ref_obs_frames: int,
) -> dict[str, Any]:
    """Compare one OBS_FRAMES evaluation against a reference OBS_FRAMES baseline."""
    ref_map = {_record_key(r): r for r in ref_records}
    itypes = sorted({r.get("intervention_type", "unknown") for r in obs_records})
    by_itype: dict[str, dict[str, Any]] = {}
    for itype in itypes:
        by_itype[itype] = _delta_bucket(
            [r for r in obs_records if r.get("intervention_type", "unknown") == itype],
            ref_map,
        )
    return {
        "obs_frames": int(obs_frames),
        "ref_obs_frames": int(ref_obs_frames),
        "overall": _delta_bucket(obs_records, ref_map),
        "by_intervention_type": by_itype,
    }


def _fmt_pct(val: float | None) -> str:
    return "   -   " if val is None else f"{val * 100:6.2f}%"


def _fmt_delta_pct(val: float | None) -> str:
    return "    -   " if val is None else f"{val * 100:+6.2f}pp"


def _fmt_p(val: float | None) -> str:
    if val is None:
        return "-"
    if val < 1e-4:
        return f"{val:.1e}"
    return f"{val:.4f}"


def _format_slice_table(
    title: str,
    obs_list: list[int],
    summaries_by_obs: dict[int, dict[str, Any]],
    deltas_by_obs: dict[int, dict[str, Any]],
    ref_obs: int,
    itype: str | None,
) -> list[str]:
    lines = [f"\n=== {title} ==="]
    header = (
        f"{'OBS':>5}  {'Subtype':<16}  {'N_q':>5}  {'Acc/Exact':>9}  "
        f"{'ChoiceAcc':>9}  {'PredF':>7}  {'vs ' + str(ref_obs):>9}  "
        f"{'ChDelta':>9}  {'+ / - (net)':>13}  {'p':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for obs in obs_list:
        s_root = (
            summaries_by_obs[obs]["overall"]
            if itype is None
            else summaries_by_obs[obs]["by_intervention_type"].get(itype)
        )
        if not s_root:
            continue
        d_root = None
        if obs != ref_obs and obs in deltas_by_obs:
            d_root = (
                deltas_by_obs[obs]["overall"]
                if itype is None
                else deltas_by_obs[obs]["by_intervention_type"].get(itype)
            )

        for st in ("descriptive", "multiple-choice", *MC_SUBTYPES):
            sb = s_root[st]
            if st == "descriptive":
                n_q = sb["n"]
                if n_q == 0:
                    continue
                acc_s = _fmt_pct(sb["acc"])
                ch_s = "   -   "
                pf = sb["avg_pred_frames"]
                tot_f = sb["n_total_frames"]
                delta_s = _fmt_delta_pct(d_root[st]["delta_acc"]) if d_root else "    -   "
                ch_d_s = "    -   "
                flips = (
                    f"+{d_root[st]['gained']}/-{d_root[st]['lost']} ({d_root[st]['net']:+d})"
                    if d_root
                    else "-"
                )
                pval = _fmt_p(d_root[st]["mcnemar_p"]) if d_root else "-"
            else:
                n_q = sb["n_q"]
                if n_q == 0:
                    continue
                acc_s = _fmt_pct(sb["exact_acc"])
                ch_s = _fmt_pct(sb["choice_acc"])
                pf = sb["avg_pred_frames"]
                tot_f = sb["n_total_frames"]
                delta_s = _fmt_delta_pct(d_root[st]["delta_exact_acc"]) if d_root else "    -   "
                ch_d_s = _fmt_delta_pct(d_root[st]["delta_choice_acc"]) if d_root else "    -   "
                flips = (
                    f"+{d_root[st]['gained']}/-{d_root[st]['lost']} ({d_root[st]['net']:+d})"
                    if d_root
                    else "-"
                )
                pval = _fmt_p(d_root[st]["mcnemar_p"]) if d_root else "-"

            pf_s = "-" if pf is None else f"{pf:4.1f}/{tot_f}"
            lines.append(
                f"{obs:>5}  {st:<16}  {n_q:>5}  {acc_s:>9}  {ch_s:>9}  "
                f"{pf_s:>7}  {delta_s:>9}  {ch_d_s:>9}  {flips:>13}  {pval:>7}"
            )
        if any(summaries_by_obs[obs]["slot_mse_by_type"]):
            mse_map = summaries_by_obs[obs]["slot_mse_by_type"]
            keys = sorted(mse_map.keys()) if itype is None else ([itype] if itype in mse_map else [])
            for k in keys:
                m = mse_map[k]
                lines.append(
                    f"       [slot L_future {k}] n={m['n']}  "
                    f"frames [{obs}:160] MSE = {m['mean']:.6f} ± {m['std']:.6f}"
                )
    return lines


def format_comparison_report(
    summaries_by_obs: dict[int, dict[str, Any]],
    deltas_by_obs: dict[int, dict[str, Any]],
    ref_obs: int,
) -> str:
    """Format human-readable comparison tables across OBS_FRAMES and intervention types."""
    obs_list = sorted(summaries_by_obs.keys())
    all_itypes = sorted(
        {k for s in summaries_by_obs.values() for k in s["by_intervention_type"].keys()}
    )
    lines: list[str] = []
    lines.extend(
        _format_slice_table("OVERALL", obs_list, summaries_by_obs, deltas_by_obs, ref_obs, None)
    )
    if all_itypes != ["unknown"]:
        for itype in all_itypes:
            lines.extend(
                _format_slice_table(
                    f"INTERVENTION: {itype}",
                    obs_list,
                    summaries_by_obs,
                    deltas_by_obs,
                    ref_obs,
                    itype,
                )
            )
    return "\n".join(lines)


def flatten_summary_rows(
    summaries_by_obs: dict[int, dict[str, Any]],
    deltas_by_obs: dict[int, dict[str, Any]],
    ref_obs: int,
) -> list[dict[str, Any]]:
    """Flatten nested summary and delta dicts into CSV-friendly rows."""
    rows: list[dict[str, Any]] = []
    for obs in sorted(summaries_by_obs.keys()):
        summary = summaries_by_obs[obs]
        slices = [("overall", summary["overall"])]
        for itype, data in sorted(summary["by_intervention_type"].items()):
            slices.append((itype, data))

        for slice_name, s_root in slices:
            d_root = None
            if obs != ref_obs and obs in deltas_by_obs:
                d_root = (
                    deltas_by_obs[obs]["overall"]
                    if slice_name == "overall"
                    else deltas_by_obs[obs]["by_intervention_type"].get(slice_name)
                )

            for st in ("descriptive", "multiple-choice", *MC_SUBTYPES):
                sb = s_root[st]
                if st == "descriptive":
                    if sb["n"] == 0:
                        continue
                    row = {
                        "obs_frames": obs,
                        "ref_obs_frames": ref_obs,
                        "intervention_type": slice_name,
                        "subtype": st,
                        "n_questions": sb["n"],
                        "acc_or_exact": sb["acc"],
                        "n_choices": "",
                        "choice_acc": "",
                        "choice_tp": "",
                        "choice_tn": "",
                        "choice_fp": "",
                        "choice_fn": "",
                        "avg_pred_frames": sb["avg_pred_frames"],
                        "n_total_frames": sb["n_total_frames"],
                        "delta_acc_or_exact": d_root[st]["delta_acc"] if d_root else "",
                        "delta_choice_acc": "",
                        "gained": d_root[st]["gained"] if d_root else "",
                        "lost": d_root[st]["lost"] if d_root else "",
                        "net": d_root[st]["net"] if d_root else "",
                        "mcnemar_p": d_root[st]["mcnemar_p"] if d_root else "",
                        "choice_gained": "",
                        "choice_lost": "",
                        "choice_net": "",
                        "choice_mcnemar_p": "",
                    }
                else:
                    if sb["n_q"] == 0:
                        continue
                    row = {
                        "obs_frames": obs,
                        "ref_obs_frames": ref_obs,
                        "intervention_type": slice_name,
                        "subtype": st,
                        "n_questions": sb["n_q"],
                        "acc_or_exact": sb["exact_acc"],
                        "n_choices": sb["n_choices"],
                        "choice_acc": sb["choice_acc"],
                        "choice_tp": sb["choice_tp"],
                        "choice_tn": sb["choice_tn"],
                        "choice_fp": sb["choice_fp"],
                        "choice_fn": sb["choice_fn"],
                        "avg_pred_frames": sb["avg_pred_frames"],
                        "n_total_frames": sb["n_total_frames"],
                        "delta_acc_or_exact": d_root[st]["delta_exact_acc"] if d_root else "",
                        "delta_choice_acc": d_root[st]["delta_choice_acc"] if d_root else "",
                        "gained": d_root[st]["gained"] if d_root else "",
                        "lost": d_root[st]["lost"] if d_root else "",
                        "net": d_root[st]["net"] if d_root else "",
                        "mcnemar_p": d_root[st]["mcnemar_p"] if d_root else "",
                        "choice_gained": d_root[st]["choice_gained"] if d_root else "",
                        "choice_lost": d_root[st]["choice_lost"] if d_root else "",
                        "choice_net": d_root[st]["choice_net"] if d_root else "",
                        "choice_mcnemar_p": d_root[st]["choice_mcnemar_p"] if d_root else "",
                    }
                rows.append(row)
    return rows
