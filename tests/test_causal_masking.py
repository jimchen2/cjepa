"""Sanity checks for C-JEPA masking / causal attention.

Run from the repo root:
    PYTHONPATH=. python tests/test_causal_masking.py
"""
import torch

from src.cjepa_predictor import (
    MaskedSlotPredictor,
    MaskedSlot_AP_Predictor,
    masked_slot_mse,
)


def make_predictor(**overrides):
    kwargs = dict(
        num_slots=5,
        slot_dim=8,
        history_frames=3,
        pred_frames=2,
        num_masked_slots=2,
        seed=7,
        depth=2,
        heads=2,
        dim_head=4,
        mlp_dim=16,
        dropout=0.0,
    )
    kwargs.update(overrides)
    return MaskedSlotPredictor(**kwargs)


def test_fixed_mask_is_legacy_shared():
    p = make_predictor(mask_mode="fixed")
    x = torch.randn(4, 3, 5, 8)
    _, idx1 = p.prepare_input(x)
    _, idx2 = p.prepare_input(x)
    assert idx1.shape == (2,)
    assert torch.equal(idx1, idx2)


def test_random_mask_changes_every_step():
    p = make_predictor(mask_mode="random")
    x = torch.randn(4, 3, 5, 8)
    seen = set()
    for _ in range(10):
        _, idx = p.prepare_input(x)
        seen.add(tuple(idx.tolist()))
    assert len(seen) > 1


def test_per_sample_mask_and_visibility():
    p = make_predictor(mask_mode="per_sample")
    x = torch.randn(4, 3, 5, 8)
    inp, idx = p.prepare_input(x)
    assert idx.shape == (4, 2)
    assert len({tuple(sorted(r)) for r in idx.tolist()}) > 1

    for b in range(4):
        masked = set(idx[b].tolist())
        for s in range(5):
            anchor = x[b, 0, s] + p.time_pos_embed[0, 0, 0]
            assert torch.allclose(inp[b, 0, s], anchor)
            if s in masked:
                # Masked child: t>=1 is a query token, not its observation.
                assert not torch.allclose(inp[b, 1, s], x[b, 1, s] + p.time_pos_embed[0, 1, 0])
            else:
                assert torch.allclose(inp[b, 1, s], x[b, 1, s] + p.time_pos_embed[0, 1, 0])


def test_causal_attention_blocks_future_to_past():
    p = make_predictor(causal_attention=True)
    p.eval()
    T, S = p.total_frames, p.num_slots
    seq = torch.randn(2, T * S, 8)
    with torch.no_grad():
        mask = p.build_attention_mask(T, S, seq.device)
        out1 = p.transformer(seq, attn_mask=mask)
        seq2 = seq.clone()
        seq2[:, (T - 1) * S:] += 100.0
        out2 = p.transformer(seq2, attn_mask=mask)
        _, attns = p.transformer(seq, return_attention=True, attn_mask=mask)

    assert torch.allclose(out1[:, :(T - 1) * S], out2[:, :(T - 1) * S], atol=1e-6)
    token_time = torch.arange(T).repeat_interleave(S)
    blocked = token_time.unsqueeze(0) > token_time.unsqueeze(1)
    assert torch.all(attns[-1][:, blocked] == 0)


def test_masked_slot_mse_per_sample_matches_loop():
    pred = torch.randn(4, 3, 5, 8)
    target = torch.randn(4, 3, 5, 8)
    idx = torch.tensor([[0, 2], [1, 3], [4, 0], [2, 2]])
    loss = masked_slot_mse(pred, target, idx)

    manual = sum(
        torch.nn.functional.mse_loss(pred[b, 1:, idx[b]], target[b, 1:, idx[b]])
        for b in range(4)
    ) / 4
    assert torch.allclose(loss, manual)


def test_ap_predictor_never_masks_aux_nodes():
    p = MaskedSlot_AP_Predictor(
        num_slots=6, slot_dim=8, history_frames=3, pred_frames=1,
        num_masked_slots=2, seed=0, depth=1, heads=2, dim_head=4,
        mlp_dim=16, mask_mode="per_sample",
    )
    _, idx = p.prepare_input(torch.randn(8, 3, 6, 8))
    assert idx.max() < 4  # last two slots are proprio/action


def test_mask_slot_weights_bias_the_child():
    # Slot 3 is "the child": give it all the weight, so it is masked every time.
    p = make_predictor(
        mask_mode="per_sample",
        num_masked_slots=1,
        mask_slot_weights=[0.0, 0.0, 0.0, 1.0, 0.0],
    )
    x = torch.randn(16, 3, 5, 8)
    _, idx = p.prepare_input(x)
    assert torch.all(idx == 3), idx

    # Uniform weights keep the old distribution (the child is not always chosen).
    q = make_predictor(mask_mode="per_sample", num_masked_slots=1)
    _, idx2 = q.prepare_input(x)
    assert len(set(idx2.flatten().tolist())) > 1


if __name__ == "__main__":
    test_fixed_mask_is_legacy_shared()
    test_random_mask_changes_every_step()
    test_per_sample_mask_and_visibility()
    test_causal_attention_blocks_future_to_past()
    test_masked_slot_mse_per_sample_matches_loop()
    test_ap_predictor_never_masks_aux_nodes()
    test_mask_slot_weights_bias_the_child()
    print("all masking tests passed")
