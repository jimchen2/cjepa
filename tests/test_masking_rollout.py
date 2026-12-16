import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.cjepa_predictor import MaskedSlotPredictor, MaskedSlot_AP_Predictor
from src.masking import masked_history_loss


class MaskingTests(unittest.TestCase):
    def model(self, cls=MaskedSlotPredictor, **kwargs):
        return cls(num_slots=8, slot_dim=4, history_frames=3, pred_frames=1,
                   heads=1, depth=1, mlp_dim=8, dropout=0, **kwargs)

    def test_random_per_sample_and_seed(self):
        a, b = self.model(seed=10), self.model(seed=10)
        mask, indices = a.get_mask_indices(16, 'cpu')
        _, indices_b = b.get_mask_indices(16, 'cpu')
        self.assertTrue(torch.equal(indices, indices_b))
        self.assertEqual(mask.sum().item(), 32)
        self.assertGreater(torch.unique(indices.sort(dim=1).values, dim=0).shape[0], 1)
        self.assertFalse(torch.equal(indices, a.get_mask_indices(16, 'cpu')[1]))

    def test_legacy_mask_and_input(self):
        model = self.model(legacy_shared_mask=True)
        x = torch.randn(4, 3, 8, 4)
        inp, indices = model.prepare_input(x)
        self.assertTrue(torch.equal(indices[0], indices[1]))
        self.assertTrue(torch.equal(indices, model.prepare_input(x)[1]))
        self.assertTrue(torch.allclose(inp[:, 0], x[:, 0] + model.time_pos_embed[:, 0]))
        mask = torch.zeros(4, 8, dtype=torch.bool).scatter_(1, indices, True)
        visible = (x[:, 1:] + model.time_pos_embed[:, 1:3])[~mask[:, None, :, None].expand(-1, 2, -1, 4)]
        self.assertTrue(torch.allclose(inp[:, 1:3][~mask[:, None, :, None].expand(-1, 2, -1, 4)], visible))

    def test_ratios_and_action_slots(self):
        for ratio in (.5, 50, '50%'):
            model = self.model(MaskedSlot_AP_Predictor, mask_ratio=ratio)
            self.assertEqual(model.num_masked_slots, 3)
            self.assertTrue((model.get_mask_indices(10, 'cpu')[1] < 6).all())
        self.assertEqual(self.model(mask_ratio=0).num_masked_slots, 0)
        self.assertEqual(self.model(mask_ratio=1).num_masked_slots, 8)
        with self.assertRaises(ValueError): self.model(mask_ratio=101)
        with self.assertRaises(ValueError): self.model(num_masked_slots=9)

    def test_history_loss(self):
        pred = torch.zeros(2, 2, 3, 1, requires_grad=True)
        target = torch.zeros_like(pred)
        target[:, 0] = 100
        target[0, 1, 0] = 2
        target[1, 1, 1] = 4
        indices = torch.tensor([[0], [1]])
        loss = masked_history_loss(pred, target, indices)
        self.assertEqual(loss.item(), 10)
        self.assertGreater(masked_history_loss(pred, target, indices, True).item(), 10)
        loss.backward()
        self.assertEqual(pred.grad[:, 0].abs().sum().item(), 0)
        self.assertEqual(masked_history_loss(pred[:, :1], target[:, :1], indices).item(), 0)
        self.assertEqual(masked_history_loss(pred, target, indices[:, :0]).item(), 0)
        grid = torch.tensor([[[False, False, False], [True, False, False]],
                             [[False, False, False], [False, True, False]]])
        self.assertEqual(masked_history_loss(pred, target, grid).item(), 10)
        self.assertEqual(masked_history_loss(pred, target, torch.zeros_like(grid)).item(), 0)


class RolloutTests(unittest.TestCase):
    def test_rollout_chunk_count_and_interleaving(self):
        # Load only the rollout function to avoid optional dataset/training dependencies.
        for name in ('clevrer', 'phyre'):
            path = Path(f'src/train/train_causalwm_from_{name}_slot.py')
            tree = ast.parse(path.read_text())
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'rollout_video_slots')
            module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
            env = dict(torch=torch, np=np, tqdm=lambda x, **kw: x, OBS_FRAMES=6, TARGET_LEN=11)
            exec(compile(module, str(path), 'exec'), env)
            class Predictor:
                def __init__(self): self.calls = 0
                def eval(self): pass
                def inference(self, history, **kwargs):
                    self.calls += 1
                    return torch.stack([history[:, -1] + 1, history[:, -1] + 2], dim=1)
            for legacy, calls in ((False, 3), (True, 6)):
                cfg = SimpleNamespace(dinowm=SimpleNamespace(history_size=2, num_preds=2),
                                      frameskip=2, rollout={'legacy_rollout_loop': legacy})
                model = Predictor()
                initial = np.arange(6, dtype=np.float32).reshape(6, 1, 1)
                output = env['rollout_video_slots'](model, {'video': initial}, cfg, 'cpu', 1)['video']
                self.assertEqual(model.calls, calls)
                np.testing.assert_array_equal(output[:6], initial)
                np.testing.assert_array_equal(output[6:, 0, 0], [5, 6, 6, 7, 7])


if __name__ == '__main__':
    unittest.main()
