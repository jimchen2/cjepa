"""Unit tests for causal/parent-child masking, attention masks, and role inference."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.cjepa_predictor import (
    MaskedSlotPredictor,
    MaskedSlot_AP_Predictor,
    _build_bipartite_adj,
    _transitive_closure,
)
from src.custom_codes.causal_graph_utils import (
    compute_slot_intervention_scores,
    infer_roles_from_slot_diffs,
    load_causal_roles,
    lookup_causal_adj,
)


class TestCausalMasking(unittest.TestCase):
    def _make_predictor(self, **kwargs):
        defaults = dict(
            num_slots=4,
            slot_dim=16,
            history_frames=6,
            pred_frames=4,
            num_masked_slots=1,
            seed=42,
            depth=2,
            heads=4,
            dim_head=4,
            mlp_dim=32,
            dropout=0.0,
        )
        defaults.update(kwargs)
        return MaskedSlotPredictor(**defaults)

    def test_legacy_fixed_state_dict_and_behavior(self):
        p1 = self._make_predictor(mask_mode="fixed")
        p2 = self._make_predictor(
            mask_mode="causal_child",
            parent_slots=[0],
            child_slots=[1, 2],
            attn_mask_mode="temporal_block_reverse",
            child_reveal_frames=1,
        )
        # New causal attributes must not add parameters or buffers to state_dict.
        p2.load_state_dict(p1.state_dict(), strict=True)

        x = torch.randn(3, 6, 4, 16)
        _, idx1 = p1(x)
        _, idx2 = p1(x)
        self.assertEqual(idx1.ndim, 1)
        self.assertTrue(torch.equal(idx1, idx2))

        _, grid = p1.prepare_input(x, return_mask_grid=True)
        self.assertEqual(tuple(grid.shape), (3, 6, 4))
        self.assertFalse(grid[:, 0, :].any().item())
        self.assertTrue(grid[:, 1:, idx1].all().item())

    def test_random_and_ratio_modes(self):
        torch.manual_seed(0)
        x = torch.randn(16, 6, 4, 16)

        p_rand = self._make_predictor(mask_mode="random", num_masked_slots=1)
        _, g1 = p_rand.prepare_input(x, return_mask_grid=True)
        _, g2 = p_rand.prepare_input(x, return_mask_grid=True)
        self.assertFalse(g1[:, 0, :].any().item())
        self.assertTrue(torch.equal(g1[:, 1, :].sum(dim=1), torch.ones(16, dtype=torch.long)))
        self.assertFalse(torch.equal(g1, g2))

        p_ratio = self._make_predictor(
            mask_mode="ratio", num_masked_slots=None, mask_ratio=0.5, min_visible_slots=1
        )
        _, gr = p_ratio.prepare_input(x, return_mask_grid=True)
        self.assertFalse(gr[:, 0, :].any().item())
        # Every sample must keep at least 1 context slot visible.
        visible_counts = (~gr[:, 1, :]).sum(dim=1)
        self.assertTrue((visible_counts >= 1).all().item())

    def test_parent_child_and_swap_modes(self):
        x = torch.randn(8, 6, 4, 16)

        p_child = self._make_predictor(
            mask_mode="causal_child",
            num_masked_slots=None,
            parent_slots=[0],
            child_slots=[1, 2],
        )
        _, gc = p_child.prepare_input(x, return_mask_grid=True)
        # Parent 0 must stay visible; children 1 and 2 must be masked for t >= 1.
        self.assertFalse(gc[:, :, 0].any().item())
        self.assertTrue(gc[:, 1:, 1].all().item())
        self.assertTrue(gc[:, 1:, 2].all().item())
        self.assertFalse(gc[:, :, 3].any().item())

        p_parent = self._make_predictor(
            mask_mode="causal_parent",
            num_masked_slots=None,
            parent_slots=[0],
            child_slots=[1, 2],
        )
        _, gp = p_parent.prepare_input(x, return_mask_grid=True)
        # Parent 0 masked; children 1 and 2 stay visible.
        self.assertTrue(gp[:, 1:, 0].all().item())
        self.assertFalse(gp[:, :, 1].any().item())
        self.assertFalse(gp[:, :, 2].any().item())

        p_pair = self._make_predictor(
            mask_mode="causal_pair",
            parent_slots=[0],
            child_slots=[1, 2],
        )
        _, gpair = p_pair.prepare_input(x, return_mask_grid=True)
        self.assertFalse(gpair[:, :, 0].any().item())
        self.assertTrue(torch.equal(gpair[:, 1, :].sum(dim=1), torch.ones(8, dtype=torch.long)))

    def test_partial_child_reveal_modes(self):
        x = torch.randn(10, 6, 4, 16)

        p_early = self._make_predictor(
            mask_mode="partial_child",
            num_masked_slots=None,
            parent_slots=[0],
            child_slots=[1],
            child_reveal_frames=2,
            child_reveal_mode="early",
            partial_child_fraction=1.0,
        )
        _, ge = p_early.prepare_input(x, return_mask_grid=True)
        # t=0 visible (anchor), t=1,2 revealed, t=3,4,5 masked.
        self.assertFalse(ge[:, :3, 1].any().item())
        self.assertTrue(ge[:, 3:, 1].all().item())

        p_late = self._make_predictor(
            mask_mode="causal_child",
            num_masked_slots=None,
            parent_slots=[0],
            child_slots=[1],
            child_reveal_frames=2,
            child_reveal_mode="late",
            partial_child_fraction=1.0,
        )
        _, gl = p_late.prepare_input(x, return_mask_grid=True)
        # t=0 visible, t=1,2,3 masked, t=4,5 revealed.
        self.assertFalse(gl[:, 0, 1].any().item())
        self.assertTrue(gl[:, 1:4, 1].all().item())
        self.assertFalse(gl[:, 4:, 1].any().item())

        p_rand = self._make_predictor(
            mask_mode="partial_child",
            num_masked_slots=None,
            parent_slots=[0],
            child_slots=[1, 2],
            child_reveal_frames=1,
            child_reveal_mode="random",
            partial_child_fraction=1.0,
        )
        _, gr = p_rand.prepare_input(x, return_mask_grid=True)
        # Out of 5 non-anchor history frames, exactly 1 revealed => 4 masked.
        self.assertTrue((gr[:, 1:, 1].sum(dim=1) == 4).all().item())
        self.assertTrue((gr[:, 1:, 2].sum(dim=1) == 4).all().item())

    def test_post_intervention_mode(self):
        x = torch.randn(4, 6, 4, 16)
        p = self._make_predictor(
            mask_mode="post_intervention",
            num_masked_slots=None,
            parent_slots=[0],
            child_slots=[2],
            intervention_frame=3,
        )
        _, g = p.prepare_input(x, return_mask_grid=True)
        self.assertFalse(g[:, :3, :].any().item())
        self.assertTrue(g[:, 3:, 2].all().item())
        self.assertFalse(g[:, 3:, 0].any().item())

    def test_attention_masks_and_gradients(self):
        x = torch.randn(3, 6, 4, 16)
        # Per-sample heterogeneous causal graphs: sample 0 has 0->1, sample 1 has 2->3, sample 2 empty.
        adj = torch.zeros(3, 4, 4, dtype=torch.bool)
        adj[0, 0, 1] = True
        adj[1, 2, 3] = True

        for mode in (
            "temporal",
            "dag",
            "block_reverse",
            "temporal_dag",
            "temporal_block_reverse",
        ):
            p = self._make_predictor(mask_mode="causal_child", num_masked_slots=None, attn_mask_mode=mode)
            out, mask_grid = p(x, causal_adj=adj, return_mask_grid=True)
            self.assertEqual(tuple(out.shape), (3, 10, 4, 16))
            self.assertFalse(torch.isnan(out).any().item())
            self.assertEqual(tuple(mask_grid.shape), (3, 6, 4))

            loss = out.pow(2).mean()
            loss.backward()

            pred_inf = p.inference(x, causal_adj=adj)
            self.assertEqual(tuple(pred_inf.shape), (3, 4, 4, 16))
            self.assertFalse(torch.isnan(pred_inf).any().item())

            # Verify probing respects the attention mask (zero weight on blocked edges).
            _, _, attn_dict = p.attention_probing(x, causal_adj=adj, return_mask_grid=True)
            if mode in ("dag", "temporal_dag"):
                # For sample 0, query future t=6 slot 0 (parent) cannot attend to child slot 1.
                w = attn_dict["future_t6_slot_0"][0]  # (T_total, S)
                self.assertAlmostEqual(float(w[:, 1].sum().item()), 0.0, places=6)
                # Query future t=6 slot 1 (child) CAN attend to parent slot 0.
                w_child = attn_dict["future_t6_slot_1"][0]
                self.assertGreater(float(w_child[:, 0].sum().item()), 0.0)
            if mode in ("temporal", "temporal_dag", "temporal_block_reverse"):
                w = attn_dict["future_t6_slot_0"][0]
                self.assertAlmostEqual(float(w[7:, :].sum().item()), 0.0, places=6)

        # Transitive closure test for chain 0 -> 1 -> 2.
        chain = _build_bipartite_adj(4, [0], [1]) | _build_bipartite_adj(4, [1], [2])
        tc = _transitive_closure(chain)
        self.assertTrue(tc[0, 2].item())
        self.assertFalse(tc[2, 0].item())

    def test_ap_predictor_protects_tail_slots(self):
        p = MaskedSlot_AP_Predictor(
            num_slots=6,
            slot_dim=16,
            history_frames=4,
            pred_frames=2,
            num_masked_slots=2,
            depth=1,
            heads=4,
            dim_head=4,
            mlp_dim=32,
            mask_mode="random",
        )
        x = torch.randn(8, 4, 6, 16)
        _, g = p.prepare_input(x, return_mask_grid=True)
        # Last 2 slots (proprio & action) must never be masked.
        self.assertFalse(g[:, :, -2:].any().item())
        self.assertTrue(torch.equal(g[:, 1, :4].sum(dim=1), torch.full((8,), 2, dtype=torch.long)))

    def test_single_batch_attention_mask(self):
        p = self._make_predictor(
            mask_mode="causal_child",
            num_masked_slots=None,
            parent_slots=[0],
            child_slots=[1],
            attn_mask_mode="temporal_dag",
        )
        x = torch.randn(1, 6, 4, 16)
        out, _ = p(x, return_mask_grid=True)
        self.assertFalse(torch.isnan(out).any().item())
        pred = p.inference(x)
        self.assertEqual(tuple(pred.shape), (1, 4, 4, 16))
        self.assertFalse(torch.isnan(pred).any().item())

    def test_causal_graph_utils_and_io(self):
        T, S, D = 20, 4, 8
        orig = np.zeros((T, S, D), dtype=np.float32)
        shift = orig.copy()
        # Slot 2 shifts first (frame 5) and strongly -> parent.
        shift[5:, 2, :] += 2.0
        # Slot 1 shifts later (frame 10) -> child.
        shift[10:, 1, :] += 1.0

        stats = compute_slot_intervention_scores(orig, shift, t_start=0, t_end=20, onset_frac=0.25)
        self.assertLess(stats["onset_frames"][2], stats["onset_frames"][1])

        roles = infer_roles_from_slot_diffs(orig, shift, strategy="onset_order", top_k_parents=1)
        self.assertEqual(roles["parent_slots"], [2])
        self.assertEqual(roles["child_slots"], [1])
        self.assertEqual(roles["causal_adj"][2][1], 1)
        self.assertEqual(roles["causal_adj"][1][2], 0)

        swapped = infer_roles_from_slot_diffs(
            orig, shift, strategy="onset_order", top_k_parents=1, swap_roles=True
        )
        self.assertEqual(swapped["parent_slots"], [1])
        self.assertEqual(swapped["child_slots"], [2])

        # Slot alignment recovery under permutation.
        rng = np.random.RandomState(7)
        base = rng.randn(T, S, D).astype(np.float32)
        perm = [2, 0, 3, 1]
        permuted = base[:, perm, :].copy()
        permuted[12:, 0, :] += 3.0  # original slot 2 shifted after permutation
        roles_aligned = infer_roles_from_slot_diffs(
            base, permuted, strategy="topk_shift", match_slots="hungarian_t0"
        )
        self.assertEqual(roles_aligned["parent_slots"], [2])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "roles.json"
            p.write_text(json.dumps({"videos": {"video_00046.mp4": roles}}))
            loaded = load_causal_roles(p, num_slots=4)
            adj = lookup_causal_adj(loaded, "video_00046")
            self.assertIsNotNone(adj)
            self.assertTrue(adj[2, 1])
            self.assertFalse(adj[1, 2])


if __name__ == "__main__":
    unittest.main()
