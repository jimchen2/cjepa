"""Utilities for supervising masked slot histories."""
import torch
import torch.nn.functional as F


def masked_history_loss(pred, target, indices, include_anchor=False):
    """MSE over each sample's masked slots; the visible anchor is excluded by default.

    Accepts both batch-specific (B, M) and legacy shared (M,) indices.
    """
    start = 0 if include_anchor else 1
    if indices.dtype == torch.bool and indices.ndim == 3:
        mask = indices.clone()
        if include_anchor and mask.shape[1] > 1:
            mask[:, 0] = mask.any(dim=1)
        mask = mask[:, start:]
        if not mask.any():
            return pred.sum() * 0.0
        return ((pred[:, start:] - target[:, start:].detach()).square() * mask.unsqueeze(-1)).sum() / (mask.sum() * pred.shape[-1])
    if indices.numel() == 0 or pred.shape[1] <= start:
        return pred.sum() * 0.0
    if indices.ndim == 1:
        indices = indices.unsqueeze(0).expand(pred.shape[0], -1)
    index = indices[:, None, :, None].expand(-1, pred.shape[1] - start, -1, pred.shape[-1])
    return F.mse_loss(pred[:, start:].gather(2, index),
                      target[:, start:].detach().gather(2, index))
