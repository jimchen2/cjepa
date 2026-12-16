"""Unit tests for deterministic OBS_FRAMES multiple-choice comparison helpers."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.custom_codes.obs_eval_utils import (
    compute_pairwise_deltas,
    compute_sample_indices,
    compute_valid_start_indices,
    flatten_summary_rows,
    format_comparison_report,
    load_intervention_types,
    lookup_intervention_type,
    mcnemar_p_value,
    summarize_predictions,
)


class TestObsEvalUtils(unittest.TestCase):
    def test_sample_indices_and_predicted_frame_counts(self):
        valid = compute_valid_start_indices(video_len=128, n_sample_frames=25)
        self.assertEqual(valid, list(range(8)))

        # Non-predictive questions sample 0..120 at start_idx=0.
        idx_exp = compute_sample_indices(
            start_idx=0, n_sample_frames=25, video_len=128, embs_len=160, q_subtype_id=1
        )
        self.assertEqual(int(idx_exp[0]), 0)
        self.assertEqual(int(idx_exp[-1]), 120)
        self.assertEqual(int(np.sum(idx_exp >= 128)), 0)
        self.assertEqual(int(np.sum(idx_exp >= 100)), 5)
        self.assertEqual(int(np.sum(idx_exp >= 96)), 5)

        # At start_idx=1, obs=96 captures frame 96 (6 predicted) while obs=100 gets 5.
        idx_exp_s1 = compute_sample_indices(
            start_idx=1, n_sample_frames=25, video_len=128, embs_len=160, q_subtype_id=1
        )
        self.assertEqual(int(np.sum(idx_exp_s1 >= 96)), 6)
        self.assertEqual(int(np.sum(idx_exp_s1 >= 100)), 5)

        # Predictive questions shift forward by 32 frames when embs_len == 160 > 150.
        idx_pred = compute_sample_indices(
            start_idx=0, n_sample_frames=25, video_len=128, embs_len=160, q_subtype_id=2
        )
        self.assertEqual(int(idx_pred[0]), 32)
        self.assertEqual(int(idx_pred[-1]), 152)
        self.assertEqual(int(np.sum(idx_pred >= 128)), 5)
        self.assertEqual(int(np.sum(idx_pred >= 100)), 11)
        self.assertEqual(int(np.sum(idx_pred >= 96)), 12)

    def test_intervention_csv_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "index_intervention.csv"
            with open(csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["video_id", "intervention_type"])
                w.writerow(["video_00001", "light_shift"])
                w.writerow(["video_00002.mp4", "torque_push"])
            tmap = load_intervention_types(csv_path)
            self.assertEqual(lookup_intervention_type(tmap, "video_00001.mp4"), "light_shift")
            self.assertEqual(lookup_intervention_type(tmap, "video_00002"), "torque_push")
            self.assertEqual(lookup_intervention_type(tmap, "video_99999.mp4"), "unknown")

    def test_mcnemar_exact_and_large_n(self):
        self.assertIsNone(mcnemar_p_value(0, 0))
        self.assertAlmostEqual(mcnemar_p_value(5, 5), 1.0, places=6)
        # Exact binomial two-sided test for 10 vs 0: 2 * 0.5^10 = 2/1024
        self.assertAlmostEqual(mcnemar_p_value(10, 0), 2.0 / 1024.0, places=8)
        # Large-n continuity-corrected normal branch
        p_large = mcnemar_p_value(80, 40)
        self.assertIsNotNone(p_large)
        self.assertLess(p_large, 0.001)

    def test_summarize_deltas_report_and_csv(self):
        def _rec(vid, qid, st, itype, correct, c_preds=None, c_labels=None, n_pred=0):
            is_mc = st != "descriptive"
            r = {
                "start_idx": 0,
                "video_filename": vid,
                "question_id": qid,
                "q_subtype": st,
                "is_mc": is_mc,
                "intervention_type": itype,
                "correct": correct,
                "n_pred_frames": n_pred,
                "n_total_frames": 25,
            }
            if is_mc:
                r["choice_preds"] = c_preds
                r["choice_labels"] = c_labels
            return r

        ref_recs = [
            _rec("video_00001.mp4", 0, "descriptive", "light_shift", True, n_pred=0),
            _rec("video_00001.mp4", 1, "predictive", "light_shift", True, [True, False], [True, False], n_pred=5),
            _rec("video_00001.mp4", 2, "counterfactual", "light_shift", False, [True, True], [True, False], n_pred=0),
            _rec("video_00002.mp4", 0, "explanatory", "torque_push", True, [False, True], [False, True], n_pred=0),
        ]
        obs96_recs = [
            _rec("video_00001.mp4", 0, "descriptive", "light_shift", True, n_pred=5),
            _rec("video_00001.mp4", 1, "predictive", "light_shift", False, [False, False], [True, False], n_pred=12),
            _rec("video_00001.mp4", 2, "counterfactual", "light_shift", True, [True, False], [True, False], n_pred=5),
            _rec("video_00002.mp4", 0, "explanatory", "torque_push", False, [True, False], [False, True], n_pred=5),
        ]

        s_ref = summarize_predictions(
            ref_recs,
            obs_frames=128,
            slot_mse_by_type={"light_shift": {"n": 1, "mean": 0.05, "std": 0.01}},
        )
        s_96 = summarize_predictions(
            obs96_recs,
            obs_frames=96,
            slot_mse_by_type={"light_shift": {"n": 1, "mean": 0.06, "std": 0.02}},
        )
        self.assertAlmostEqual(s_ref["overall"]["multiple-choice"]["exact_acc"], 2 / 3)
        self.assertAlmostEqual(s_ref["overall"]["multiple-choice"]["choice_acc"], 5 / 6)
        self.assertEqual(s_ref["overall"]["counterfactual"]["choice_fp"], 1)
        self.assertAlmostEqual(s_96["by_intervention_type"]["torque_push"]["explanatory"]["choice_acc"], 0.0)

        d_96 = compute_pairwise_deltas(obs96_recs, ref_recs, obs_frames=96, ref_obs_frames=128)
        mc_d = d_96["overall"]["multiple-choice"]
        self.assertEqual(mc_d["gained"], 1)
        self.assertEqual(mc_d["lost"], 2)
        self.assertEqual(mc_d["net"], -1)
        self.assertAlmostEqual(mc_d["delta_exact_acc"], -1 / 3)
        self.assertEqual(mc_d["choice_gained"], 1)
        self.assertEqual(mc_d["choice_lost"], 3)
        self.assertAlmostEqual(mc_d["delta_choice_acc"], -2 / 6)

        summaries = {96: s_96, 128: s_ref}
        deltas = {96: d_96}
        report = format_comparison_report(summaries, deltas, ref_obs=128)
        self.assertIn("OVERALL", report)
        self.assertIn("INTERVENTION: light_shift", report)
        self.assertIn("INTERVENTION: torque_push", report)
        self.assertIn("slot L_future light_shift", report)
        self.assertIn("+1/-2 (-1)", report)

        rows = flatten_summary_rows(summaries, deltas, ref_obs=128)
        self.assertGreater(len(rows), 0)
        # Ensure JSON serializable
        json.dumps({"summaries": {str(k): v for k, v in summaries.items()}, "deltas": {str(k): v for k, v in deltas.items()}})


if __name__ == "__main__":
    unittest.main()
