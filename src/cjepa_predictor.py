import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numpy as np


VALID_MASK_MODES = (
    "fixed",
    "per_sample",
    "random",
    "ratio",
    "causal_child",
    "causal_parent",
    "causal_pair",
    "partial_child",
    "post_intervention",
)

VALID_ATTN_MASK_MODES = (
    "none",
    "temporal",
    "dag",
    "block_reverse",
    "temporal_dag",
    "temporal_block_reverse",
)

VALID_REVEAL_MODES = ("random", "early", "late")


def _build_bipartite_adj(num_slots, parent_slots, child_slots, device=None):
    """Build boolean adjacency matrix (S, S) with adj[parent, child] = True."""
    adj = torch.zeros(num_slots, num_slots, dtype=torch.bool, device=device)
    parents = [int(p) for p in (parent_slots or [])]
    children = [int(c) for c in (child_slots or [])]
    for p in parents:
        if not (0 <= p < num_slots):
            raise ValueError(f"parent slot index {p} out of range [0, {num_slots})")
    for c in children:
        if not (0 <= c < num_slots):
            raise ValueError(f"child slot index {c} out of range [0, {num_slots})")
    for p in parents:
        for c in children:
            if p != c:
                adj[p, c] = True
    return adj


def _normalize_causal_adj(causal_adj, num_slots, device=None):
    """Convert adjacency input into a boolean tensor of shape (S, S) or (B, S, S)."""
    if causal_adj is None:
        return None
    if isinstance(causal_adj, torch.Tensor):
        adj = causal_adj.to(device=device) if device is not None else causal_adj
        adj = adj.bool() if adj.dtype == torch.bool else (adj != 0)
    else:
        adj = torch.as_tensor(np.asarray(causal_adj) != 0, dtype=torch.bool, device=device)
    if adj.ndim not in (2, 3) or adj.shape[-2:] != (num_slots, num_slots):
        raise ValueError(
            f"causal_adj must have shape ({num_slots}, {num_slots}) or "
            f"(B, {num_slots}, {num_slots}), got {tuple(adj.shape)}"
        )
    adj = adj.clone()
    diag = torch.eye(num_slots, dtype=torch.bool, device=adj.device)
    adj.masked_fill_(diag, False)
    return adj


def _transitive_closure(adj):
    """Compute transitive closure (excluding self-loops) of (S, S) or (B, S, S) bool adj."""
    num_slots = adj.shape[-1]
    reach = adj.clone()
    adj_f = adj.float()
    for _ in range(max(0, num_slots - 1)):
        nxt = (reach.float() @ adj_f) > 0
        updated = reach | nxt
        if torch.equal(updated, reach):
            break
        reach = updated
    diag = torch.eye(num_slots, dtype=torch.bool, device=adj.device)
    reach.masked_fill_(diag, False)
    return reach


class NonCausalTransformer(nn.Module):
    """
    Standard Transformer Encoder with Full (or optionally masked) Attention.

    When ``attn_mask`` is provided, it follows ``nn.MultiheadAttention`` boolean
    semantics: ``True`` blocks attention from query row to key column, ``False``
    allows attention. Accepted shapes are ``(SeqLen, SeqLen)`` (shared across
    the batch) or ``(B, SeqLen, SeqLen)`` (per-sample masks, expanded across
    attention heads automatically).
    """
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                # Batch_first=True for (B, Seq, D)
                nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True),
                # FeedForward Network
                nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, mlp_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(mlp_dim, dim),
                    nn.Dropout(dropout)
                )
            ]))

    def forward(self, x, attn_mask=None, return_attention=False):
        # x: (B, SeqLen, D)
        mha_mask = None
        if attn_mask is not None:
            mha_mask = attn_mask.bool() if attn_mask.dtype != torch.bool else attn_mask
            if mha_mask.ndim == 3:
                # (B, L, L) -> (B * heads, L, L) as required by nn.MultiheadAttention
                mha_mask = mha_mask.repeat_interleave(self.heads, dim=0)
            elif mha_mask.ndim != 2:
                raise ValueError(
                    f"attn_mask must be 2D (L, L) or 3D (B, L, L), got {tuple(mha_mask.shape)}"
                )

        attn_weights_list = [] if return_attention else None
        for attn, ff in self.layers:
            if return_attention:
                attn_out, attn_weights = attn(
                    x, x, x,
                    attn_mask=mha_mask,
                    need_weights=True,
                    average_attn_weights=True,
                )
                attn_weights_list.append(attn_weights)  # (B, SeqLen, SeqLen)
            else:
                attn_out, _ = attn(x, x, x, attn_mask=mha_mask)
            x = x + attn_out
            x = x + ff(x)
        if return_attention:
            return self.norm(x), attn_weights_list
        return self.norm(x)

class MaskedSlotPredictor(nn.Module):
    def __init__(
        self,
        num_slots: int,             # Total number of slots per frame
        slot_dim: int = 64,
        history_frames: int = 3,    # Number of input frames
        pred_frames: int = 1,       # Number of future frames to predict
        num_masked_slots: int = 2,  # N slots to mask (context masking); may be None when using mask_ratio
        seed: int = 42,             # Random seed for legacy fixed masking
        depth: int = 6,
        heads: int = 8,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        # --- Causal / parent-child masking extensions (all default to legacy behavior) ---
        mask_mode: str = "per_sample",
        mask_ratio: float = None,
        legacy_shared_mask: bool = False,
        min_visible_slots: int = 1,
        parent_slots=None,
        child_slots=None,
        causal_adj=None,
        child_reveal_frames: int = 0,
        child_reveal_prob: float = 0.0,
        child_reveal_mode: str = "random",
        partial_child_fraction: float = 1.0,
        intervention_frame: int = None,
        attn_mask_mode: str = "none",
        dag_use_ancestors: bool = False,
        num_protected_tail_slots: int = 0,
    ):
        super().__init__()
        if mask_mode not in VALID_MASK_MODES:
            raise ValueError(f"mask_mode '{mask_mode}' not in {VALID_MASK_MODES}")
        if attn_mask_mode not in VALID_ATTN_MASK_MODES:
            raise ValueError(f"attn_mask_mode '{attn_mask_mode}' not in {VALID_ATTN_MASK_MODES}")
        if child_reveal_mode not in VALID_REVEAL_MODES:
            raise ValueError(f"child_reveal_mode '{child_reveal_mode}' not in {VALID_REVEAL_MODES}")
        if mask_ratio is not None:
            if isinstance(mask_ratio, str) and mask_ratio.endswith("%"):
                mask_ratio = float(mask_ratio[:-1]) / 100
            else:
                mask_ratio = float(mask_ratio)
                if mask_ratio > 1:
                    mask_ratio /= 100
            if not 0 <= mask_ratio <= 1:
                raise ValueError("mask_ratio must be a fraction in [0, 1] or percentage in [0, 100]")
        if not (0.0 <= float(child_reveal_prob) <= 1.0):
            raise ValueError(f"child_reveal_prob must be in [0.0, 1.0], got {child_reveal_prob}")
        if not (0.0 <= float(partial_child_fraction) <= 1.0):
            raise ValueError(
                f"partial_child_fraction must be in [0.0, 1.0], got {partial_child_fraction}"
            )
        if child_reveal_frames < 0:
            raise ValueError(f"child_reveal_frames must be >= 0, got {child_reveal_frames}")
        if num_protected_tail_slots < 0 or num_protected_tail_slots >= num_slots:
            raise ValueError(
                f"num_protected_tail_slots must be in [0, {num_slots - 1}], got {num_protected_tail_slots}"
            )

        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.history_frames = history_frames
        self.pred_frames = pred_frames
        self.total_frames = history_frames + pred_frames
        if mask_mode == "per_sample":
            avail = num_slots - num_protected_tail_slots
            if mask_ratio is not None:
                num_masked_slots = int(avail * mask_ratio + 0.5)
            if not isinstance(num_masked_slots, int) or not 0 <= num_masked_slots <= avail:
                raise ValueError(f"num_masked_slots must be between 0 and {avail}")
        self.num_masked_slots = num_masked_slots
        self.legacy_shared_mask = legacy_shared_mask
        self.mask_rng = np.random.RandomState(seed)
        self.seed = seed

        # Causal / masking configuration (stored as plain attrs so legacy state_dicts load with strict=True)
        self.mask_mode = mask_mode
        self.mask_ratio = float(mask_ratio) if mask_ratio is not None else None
        self.min_visible_slots = int(min_visible_slots)
        self.child_reveal_frames = int(child_reveal_frames)
        self.child_reveal_prob = float(child_reveal_prob)
        self.child_reveal_mode = child_reveal_mode
        self.partial_child_fraction = float(partial_child_fraction)
        self.intervention_frame = intervention_frame
        self.attn_mask_mode = attn_mask_mode
        self.dag_use_ancestors = bool(dag_use_ancestors)
        self.num_protected_tail_slots = int(num_protected_tail_slots)

        self.parent_slots = [int(i) for i in parent_slots] if parent_slots is not None else None
        self.child_slots = [int(i) for i in child_slots] if child_slots is not None else None
        if causal_adj is not None:
            self._causal_adj = _normalize_causal_adj(causal_adj, num_slots)
        elif self.parent_slots is not None and self.child_slots is not None:
            self._causal_adj = _build_bipartite_adj(num_slots, self.parent_slots, self.child_slots)
        else:
            self._causal_adj = None

        # 1. Learnable Mask Token (Query Base)
        # Represents the center of the manifold for any missing data
        self.mask_token = nn.Parameter(torch.zeros(1, 1, slot_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        
        # 2. Time Positional Embedding
        # Shared across all slots, distinct for each timestep (0 to T_total)
        self.time_pos_embed = nn.Parameter(torch.randn(1, self.total_frames, 1, slot_dim))
        
        # 3. ID Projector (The "Anchor" mechanism)
        # Projects the t=0 latent (feature) into a Query (instruction)
        # "Here is what this object looked like at start, predict its future/history."
        self.id_projector = nn.Linear(slot_dim, slot_dim)

        # 4. Backbone (Transformer with optional causal/DAG attention mask)
        self.transformer = NonCausalTransformer(
            dim=slot_dim, depth=depth, heads=heads, 
            dim_head=dim_head, mlp_dim=mlp_dim, dropout=dropout
        )
        
        # 5. Output Head
        self.to_out = nn.Linear(slot_dim, slot_dim)

    def _resolve_graph(self, batch_size, device, causal_adj=None, parent_slots=None, child_slots=None):
        """Return bool adjacency tensor (B, S, S) on ``device``, or None if no graph is specified."""
        adj = None
        if causal_adj is not None:
            adj = _normalize_causal_adj(causal_adj, self.num_slots, device=device)
        elif parent_slots is not None and child_slots is not None:
            adj = _build_bipartite_adj(self.num_slots, parent_slots, child_slots, device=device)
        elif self._causal_adj is not None:
            adj = self._causal_adj.to(device=device)

        if adj is None:
            return None
        if adj.ndim == 2:
            adj = adj.unsqueeze(0).expand(batch_size, -1, -1)
        elif adj.shape[0] == 1 and batch_size > 1:
            adj = adj.expand(batch_size, -1, -1)
        elif adj.shape[0] != batch_size:
            raise ValueError(
                f"Per-sample causal_adj batch dim {adj.shape[0]} does not match input batch {batch_size}"
            )
        return adj

    def _effective_k(self, num_candidates, allow_all=False):
        """Resolve integer count of slots to mask from num_masked_slots or mask_ratio."""
        if num_candidates <= 0:
            return 0
        if self.num_masked_slots is not None:
            k = int(self.num_masked_slots)
        elif self.mask_ratio is not None:
            k = int(round(self.mask_ratio * num_candidates))
        else:
            return num_candidates if allow_all else 0

        if self.mask_mode != "fixed":
            max_k = num_candidates if allow_all else max(0, num_candidates - min(self.min_visible_slots, num_candidates))
            k = min(k, max_k)
        return max(0, min(k, num_candidates))

    def _random_mask_for_row(self, candidate_mask, device, allow_all=False):
        """Sample masked slots from a 1D boolean candidate mask on ``device``."""
        cand_idx = torch.where(candidate_mask)[0]
        n_cand = cand_idx.numel()
        out = torch.zeros(self.num_slots, dtype=torch.bool, device=device)
        if n_cand == 0:
            return out

        if self.mask_mode in ("causal_child", "partial_child", "causal_parent"):
            if self.num_masked_slots is None and self.mask_ratio is not None:
                selected = torch.rand(n_cand, device=device) < self.mask_ratio
                if self.mask_ratio > 0.0 and not selected.any():
                    selected[torch.randint(0, n_cand, (1,), device=device)] = True
                out[cand_idx[selected]] = True
                return out
            if self.num_masked_slots is None:
                # Default for role-based causal modes: mask all slots of the target role.
                out[cand_idx] = True
                return out

        k = self._effective_k(n_cand, allow_all=allow_all)
        if k == 0:
            return out
        if k >= n_cand:
            out[cand_idx] = True
        else:
            perm = torch.randperm(n_cand, device=device)[:k]
            out[cand_idx[perm]] = True
        return out

    def _sample_random_fallback(self, batch_size, avail, device):
        """Vectorized random fallback over the first ``avail`` slots."""
        out = torch.zeros(batch_size, self.num_slots, dtype=torch.bool, device=device)
        if avail <= 0:
            return out
        if self.mask_ratio is not None and self.num_masked_slots is None:
            sampled = torch.rand(batch_size, avail, device=device) < self.mask_ratio
            if self.min_visible_slots > 0 and self.mask_ratio < 1.0:
                min_vis = min(self.min_visible_slots, avail)
                for b in range(batch_size):
                    n_vis = int((~sampled[b]).sum().item())
                    if n_vis < min_vis:
                        masked_pos = torch.where(sampled[b])[0]
                        unmask = masked_pos[torch.randperm(masked_pos.numel(), device=device)[: min_vis - n_vis]]
                        sampled[b, unmask] = False
            out[:, :avail] = sampled
            return out

        k = self._effective_k(avail, allow_all=(self.min_visible_slots == 0))
        if k > 0:
            scores = torch.rand(batch_size, avail, device=device)
            idx = scores.topk(k, dim=1).indices
            out.scatter_(1, idx, True)
        return out

    def get_mask_indices(self, batch_size, device):
        """
        Legacy 1D mask selector (kept for backward compatibility).

        In ``mask_mode="fixed"``, reproduces the original behavior: selects the
        same ``num_masked_slots`` indices using ``np.random.RandomState(self.seed)``.
        In ``"random"`` / ``"ratio"``, samples freshly on each call.
        """
        avail = self.num_slots - self.num_protected_tail_slots
        if self.mask_mode == "per_sample":
            k = self.num_masked_slots
            if getattr(self, "legacy_shared_mask", False):
                rng = np.random.RandomState(self.seed)
                indices = np.broadcast_to(rng.choice(avail, k, replace=False), (batch_size, k)).copy()
            else:
                if not hasattr(self, "mask_rng"):
                    self.mask_rng = np.random.RandomState(self.seed)
                indices = np.stack([self.mask_rng.choice(avail, k, replace=False) for _ in range(batch_size)])
            indices = torch.as_tensor(indices, dtype=torch.long, device=device)
            mask = torch.zeros((batch_size, self.num_slots), dtype=torch.bool, device=device)
            mask.scatter_(1, indices, True)
            return mask, indices
        if self.mask_mode == "fixed":
            k = self._effective_k(avail, allow_all=True)
            rng = np.random.RandomState(self.seed)
            masked_indices = rng.choice(avail, k, replace=False) if k > 0 else np.array([], dtype=np.int64)
            is_slot_masked = torch.zeros(self.num_slots, dtype=torch.bool, device=device)
            if len(masked_indices) > 0:
                is_slot_masked[masked_indices] = True
            return is_slot_masked, torch.from_numpy(masked_indices).long().to(device)

        batch_mask = self._sample_random_fallback(batch_size, avail, device)
        row_mask = batch_mask[0]
        return row_mask, torch.where(row_mask)[0]

    def _sample_slot_mask(self, batch_size, device, causal_adj=None, parent_slots=None, child_slots=None):
        """
        Sample per-sample masked slots of shape ``(B, S)``.

        Returns:
            is_slot_masked: (B, S) bool (True = slot masked in history)
            legacy_indices: 1D LongTensor if shared across batch (fixed mode), else None
            resolved_adj: (B, S, S) bool or None
        """
        avail = self.num_slots - self.num_protected_tail_slots
        resolved_adj = self._resolve_graph(batch_size, device, causal_adj, parent_slots, child_slots)

        if self.mask_mode == "per_sample":
            mask, indices = self.get_mask_indices(batch_size, device)
            # Reveals or post-intervention masking require the full time-dependent grid.
            needs_grid = self.child_reveal_frames > 0 or self.child_reveal_prob > 0
            return mask, None if needs_grid else indices, resolved_adj

        if self.mask_mode == "fixed":
            row_mask, masked_idx = self.get_mask_indices(batch_size, device)
            return row_mask.unsqueeze(0).expand(batch_size, -1).clone(), masked_idx, resolved_adj

        if self.mask_mode == "random":
            return self._sample_random_fallback(batch_size, avail, device), None, resolved_adj

        if self.mask_mode == "ratio":
            if self.mask_ratio is None:
                raise ValueError("mask_mode='ratio' requires mask_ratio in [0.0, 1.0]")
            p = self.mask_ratio
            out = torch.zeros(batch_size, self.num_slots, dtype=torch.bool, device=device)
            sampled = torch.rand(batch_size, avail, device=device) < p
            if self.min_visible_slots > 0 and avail > 0 and p < 1.0:
                min_vis = min(self.min_visible_slots, avail)
                for b in range(batch_size):
                    n_vis = int((~sampled[b]).sum().item())
                    if n_vis < min_vis:
                        masked_pos = torch.where(sampled[b])[0]
                        unmask = masked_pos[torch.randperm(masked_pos.numel(), device=device)[: min_vis - n_vis]]
                        sampled[b, unmask] = False
            out[:, :avail] = sampled
            return out, None, resolved_adj

        # Graph-aware modes
        if self.mask_mode in ("causal_child", "partial_child", "causal_parent", "causal_pair"):
            if resolved_adj is None:
                raise ValueError(
                    f"mask_mode='{self.mask_mode}' requires parent_slots+child_slots "
                    "or causal_adj (either in __init__ or passed to forward)."
                )
            out = torch.zeros(batch_size, self.num_slots, dtype=torch.bool, device=device)
            allowed = torch.zeros(self.num_slots, dtype=torch.bool, device=device)
            allowed[:avail] = True

            for b in range(batch_size):
                adj_b = resolved_adj[b]  # (S, S), adj_b[p, c] = True means p -> c
                is_parent = adj_b.any(dim=1)
                is_child = adj_b.any(dim=0)

                if self.mask_mode in ("causal_child", "partial_child"):
                    # Keep root parents (parent and not child) unmasked; mask child slots.
                    cand = is_child & allowed
                    if cand.any():
                        row_mask = self._random_mask_for_row(cand, device, allow_all=True)
                        parent_only = is_parent & ~is_child
                        row_mask[parent_only] = False
                        out[b] = row_mask
                    else:
                        out[b] = self._sample_random_fallback(1, avail, device)[0]
                elif self.mask_mode == "causal_parent":
                    # Mirror ablation: mask parent slots while keeping child-only slots visible.
                    cand = is_parent & allowed
                    if cand.any():
                        row_mask = self._random_mask_for_row(cand, device, allow_all=True)
                        child_only = is_child & ~is_parent
                        row_mask[child_only] = False
                        out[b] = row_mask
                    else:
                        out[b] = self._sample_random_fallback(1, avail, device)[0]
                else:  # causal_pair
                    edges = torch.nonzero(adj_b & allowed.unsqueeze(0), as_tuple=False)
                    if edges.numel() > 0:
                        choice = edges[torch.randint(0, edges.shape[0], (1,), device=device).item()]
                        parent_idx, child_idx = int(choice[0].item()), int(choice[1].item())
                        out[b, child_idx] = True
                        out[b, parent_idx] = False
                    else:
                        out[b] = self._sample_random_fallback(1, avail, device)[0]

            return out, None, resolved_adj

        # post_intervention: if a graph is provided, mask child slots; else random slots
        if self.mask_mode == "post_intervention":
            out = torch.zeros(batch_size, self.num_slots, dtype=torch.bool, device=device)
            allowed = torch.zeros(self.num_slots, dtype=torch.bool, device=device)
            allowed[:avail] = True
            for b in range(batch_size):
                if resolved_adj is not None and resolved_adj[b].any():
                    is_parent = resolved_adj[b].any(dim=1)
                    is_child = resolved_adj[b].any(dim=0)
                    cand = is_child & allowed
                    if cand.any():
                        row_mask = self._random_mask_for_row(cand, device, allow_all=True)
                        row_mask[is_parent & ~is_child] = False
                        out[b] = row_mask
                        continue
                out[b] = self._sample_random_fallback(1, avail, device)[0]
            return out, None, resolved_adj

        raise ValueError(f"Unhandled mask_mode: {self.mask_mode}")

    def _build_history_mask(self, is_slot_masked, T_hist):
        """
        Build boolean history mask ``(B, T_hist, S)`` where ``True`` = masked/query.

        ``t=0`` is always ``False`` (visible identity anchor). Optionally reveals
        a few sparse history frames for (a subset of) masked child/target slots.
        """
        B, S = is_slot_masked.shape
        device = is_slot_masked.device
        history_mask = torch.zeros(B, T_hist, S, dtype=torch.bool, device=device)
        if T_hist <= 1:
            return history_mask

        if self.mask_mode == "post_intervention":
            t_start = (
                int(self.intervention_frame)
                if self.intervention_frame is not None
                else max(1, T_hist // 2)
            )
            t_start = max(1, min(t_start, T_hist - 1))
        else:
            t_start = 1

        span = T_hist - t_start
        history_mask[:, t_start:, :] = is_slot_masked.unsqueeze(1).expand(B, span, S)

        # Sparse causal hint ("add a little causal knowledge for some child")
        reveal_frames = self.child_reveal_frames
        reveal_prob = self.child_reveal_prob
        if self.mask_mode == "partial_child" and reveal_frames == 0 and reveal_prob == 0.0:
            reveal_prob = 0.25

        if span > 1 and (reveal_frames > 0 or reveal_prob > 0.0):
            if self.partial_child_fraction >= 1.0:
                eligible = is_slot_masked
            elif self.partial_child_fraction <= 0.0:
                eligible = torch.zeros_like(is_slot_masked)
            else:
                eligible = is_slot_masked & (
                    torch.rand(B, S, device=device) < self.partial_child_fraction
                )

            if eligible.any():
                if reveal_frames > 0:
                    r = min(reveal_frames, span - 1)  # keep >= 1 masked frame per eligible slot
                    if self.child_reveal_mode == "early":
                        reveal_slice = torch.zeros(B, span, S, dtype=torch.bool, device=device)
                        reveal_slice[:, :r, :] = eligible.unsqueeze(1).expand(B, r, S)
                        history_mask[:, t_start:, :] &= ~reveal_slice
                    elif self.child_reveal_mode == "late":
                        reveal_slice = torch.zeros(B, span, S, dtype=torch.bool, device=device)
                        reveal_slice[:, -r:, :] = eligible.unsqueeze(1).expand(B, r, S)
                        history_mask[:, t_start:, :] &= ~reveal_slice
                    else:  # random
                        b_idx, s_idx = torch.nonzero(eligible, as_tuple=True)
                        scores = torch.rand(b_idx.numel(), span, device=device)
                        t_rel = scores.topk(r, dim=1).indices
                        for j in range(r):
                            history_mask[b_idx, t_start + t_rel[:, j], s_idx] = False
                else:
                    b_idx, s_idx = torch.nonzero(eligible, as_tuple=True)
                    keep_visible = torch.rand(b_idx.numel(), span, device=device) < reveal_prob
                    # Ensure at least 1 timestep remains masked for each eligible slot
                    all_visible = keep_visible.all(dim=1)
                    if all_visible.any():
                        fix_rows = torch.where(all_visible)[0]
                        keep_masked_t = torch.randint(0, span, (fix_rows.numel(),), device=device)
                        keep_visible[fix_rows, keep_masked_t] = False
                    for t_rel in range(span):
                        unmask_rows = keep_visible[:, t_rel]
                        if unmask_rows.any():
                            history_mask[b_idx[unmask_rows], t_start + t_rel, s_idx[unmask_rows]] = False

        # Anchor frame t=0 is always visible
        history_mask[:, 0, :] = False
        return history_mask

    def _build_attention_mask(self, T_total, resolved_adj, device):
        """
        Build transformer attention mask (``True`` = blocked) for sequence length ``T_total * S``.

        Returns:
            None, 2D bool ``(L, L)``, or 3D bool ``(B, L, L)``.
        """
        mode = self.attn_mask_mode
        if mode == "none":
            return None

        S = self.num_slots
        L = T_total * S
        use_temporal = mode in ("temporal", "temporal_dag", "temporal_block_reverse")
        graph_mode = None
        if mode in ("dag", "temporal_dag"):
            graph_mode = "dag"
        elif mode in ("block_reverse", "temporal_block_reverse"):
            graph_mode = "block_reverse"

        temporal_blocked = None
        if use_temporal:
            t_idx = torch.arange(T_total, device=device).repeat_interleave(S)
            temporal_blocked = t_idx.unsqueeze(0) > t_idx.unsqueeze(1)  # block t_k > t_q

        if graph_mode is None:
            return temporal_blocked

        if resolved_adj is None:
            if use_temporal:
                return temporal_blocked
            return None

        # resolved_adj: (B, S, S), adj[b, p, c] = True means parent p -> child c
        rel = _transitive_closure(resolved_adj) if self.dag_use_ancestors else resolved_adj
        B = rel.shape[0]
        eye_s = torch.eye(S, dtype=torch.bool, device=device).unsqueeze(0)

        if graph_mode == "block_reverse":
            # Query s_q cannot attend to key s_k if s_q -> s_k and NOT (s_k -> s_q).
            blocked_slot = rel & ~rel.transpose(-1, -2)
        else:  # strict dag
            # Query s_q can attend only to itself or its parent/ancestor s_k (rel[s_k, s_q]).
            allowed_slot = rel.transpose(-1, -2) | eye_s
            blocked_slot = ~allowed_slot
            # If a sample has an empty graph (no edges at all), avoid isolating every slot.
            empty_graph = ~rel.any(dim=(-1, -2))
            if empty_graph.any():
                blocked_slot[empty_graph] = False

        blocked_slot = blocked_slot & ~eye_s  # self-attention is always permitted

        # Expand (B, S, S) -> (B, T_total, S, T_total, S) -> (B, L, L)
        blocked_full = (
            blocked_slot[:, None, :, None, :]
            .expand(B, T_total, S, T_total, S)
            .reshape(B, L, L)
        )
        if temporal_blocked is not None:
            blocked_full = blocked_full | temporal_blocked.unsqueeze(0)

        # Guarantee no all-blocked query row (prevents softmax NaNs)
        eye_l = torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0)
        blocked_full = blocked_full & ~eye_l

        # Compress to 2D if every sample in the batch shares the exact same mask
        if B == 1:
            return blocked_full[0]
        if torch.equal(blocked_full, blocked_full[0:1].expand_as(blocked_full)):
            return blocked_full[0]
        return blocked_full

    def _prepare_input_and_graph(
        self,
        x,
        causal_adj=None,
        parent_slots=None,
        child_slots=None,
    ):
        """Internal helper constructing inputs, history mask grid, legacy indices, and graph."""
        B, T_hist, S, D = x.shape
        T_total = self.total_frames
        device = x.device

        # 1. Sample slot mask + resolve causal graph
        is_slot_masked, legacy_indices, resolved_adj = self._sample_slot_mask(
            B, device, causal_adj=causal_adj, parent_slots=parent_slots, child_slots=child_slots
        )
        history_mask = self._build_history_mask(is_slot_masked, T_hist)  # (B, T_hist, S)

        # 2. Prepare Base Components
        anchors = x[:, 0, :, :]  # (B, S, D)
        anchor_queries = self.id_projector(anchors)  # (B, S, D)

        # 3. Construct the "Query Grid" (B, T_total, S, D)
        tokens_grid = self.mask_token.expand(B, T_total, S, D)
        pos_grid = self.time_pos_embed.expand(B, T_total, S, D)
        anchor_grid = anchor_queries.unsqueeze(1).expand(B, T_total, S, D)
        query_input = tokens_grid + pos_grid + anchor_grid

        # 4. Overwrite visible history entries (t=0 is always visible; revealed child frames too)
        final_input = query_input.clone()
        real_history = x + self.time_pos_embed[:, :T_hist, :, :]
        visible_mask = ~history_mask  # (B, T_hist, S), True = real data visible
        final_input[:, :T_hist, :, :] = torch.where(
            visible_mask.unsqueeze(-1),
            real_history,
            query_input[:, :T_hist, :, :],
        )

        return final_input, history_mask, legacy_indices, resolved_adj

    def prepare_input(
        self,
        x,
        causal_adj=None,
        parent_slots=None,
        child_slots=None,
        return_mask_grid=False,
    ):
        """
        Constructs the input sequence for the Transformer.

        Legacy behavior (``mask_mode="fixed"``, no sparse child reveal):
        - t=0: ALWAYS Visible (Identity Anchor).
        - Masked Slots (Target): Visible at t=0, Masked at t=1 ~ T_total.
        - Unmasked Slots (Context): Visible at t=0 ~ T_hist-1, Masked at Future.

        Args:
            x: (B, T_hist, S, D) - Ground Truth History
            causal_adj: optional (S, S) or (B, S, S) adjacency matrix (adj[p, c] = 1)
            parent_slots: optional sequence of parent slot indices
            child_slots: optional sequence of child slot indices
            return_mask_grid: if True, return bool mask (B, T_hist, S) instead of legacy indices
        Returns:
            full_input: (B, T_total, S, D)
            mask_info: (B, T_hist, S) bool grid if requested or time-dependent,
                       otherwise shared (M,) or per-sample (B, M) slot indices
        """
        final_input, history_mask, legacy_indices, _ = self._prepare_input_and_graph(
            x, causal_adj=causal_adj, parent_slots=parent_slots, child_slots=child_slots
        )
        if return_mask_grid or legacy_indices is None:
            return final_input, history_mask
        return final_input, legacy_indices

    @torch.no_grad()
    def inference(self, x, causal_adj=None, parent_slots=None, child_slots=None):
        """
        Inference function.
        Args:
            x: (B, T_hist, S, D) - Fully visible history
            causal_adj: optional (S, S) or (B, S, S) graph for DAG / reverse-blocking attn_mask
        Returns:
            future_prediction: (B, T_pred, S, D)
        """
        B, T_hist, S, D = x.shape
        T_pred = self.pred_frames
        T_total = T_hist + T_pred
        inf_time_pos_embed = self.time_pos_embed[:, -T_total:, :, :]
        
        # 1. Anchor Query (t=0)
        anchors = x[:, 0, :, :]
        anchor_queries = self.id_projector(anchors) # (B, S, D)
        
        # 2. History Part (NO MASK)
        input_history = x + inf_time_pos_embed[:, :T_hist, :, :]
        
        tokens_grid = self.mask_token.expand(B, T_pred, S, D)
        pos_grid = inf_time_pos_embed[:, T_hist:T_total, :, :].expand(B, T_pred, S, D)
        anchor_grid = anchor_queries.unsqueeze(1).expand(B, T_pred, S, D)
        input_future = tokens_grid + pos_grid + anchor_grid
        full_input = torch.cat([input_history, input_future], dim=1)

        resolved_adj = self._resolve_graph(B, x.device, causal_adj, parent_slots, child_slots)
        attn_mask = self._build_attention_mask(T_total, resolved_adj, x.device)
        
        # Flatten
        x_flat = rearrange(full_input, 'b t s d -> b (t s) d')
        out_flat = self.transformer(x_flat, attn_mask=attn_mask)
        
        # Unflatten
        out = rearrange(out_flat, 'b (t s) d -> b t s d', t=T_total, s=S)
        out = self.to_out(out)
        return out[:, T_hist:, :, :]
    
    @torch.no_grad()
    def attention_probing(
        self,
        x,
        layer_idx=-1,
        causal_adj=None,
        parent_slots=None,
        child_slots=None,
        return_mask_grid=False,
    ):
        """
        Forward pass with attention extraction for probing.
        
        Args:
            x: (B, T_hist, S, D)
            layer_idx: Which transformer layer's attention to return. 
                       -1 means the last layer. Default: -1.
            causal_adj: optional (S, S) or (B, S, S) adjacency matrix (adj[p, c] = 1)
            return_mask_grid: if True, return bool history_mask (B, T_hist, S)
        
        Returns:
            out: (B, T_total, S, D) - Predicted slots
            mask_info: Indices of masked slots (legacy fixed mode) or (B, T_hist, S) bool grid
            attention_dict: Dictionary with attention scores.
                Keys: 
                    - 'masked_slot_{i}_t{t}' for masked slots at history timesteps (t=1 to T_hist-1)
                    - 'future_t{T_hist}_slot_{s}' for all slots at the first future timestep
                Values: (B, T_total, S) normalized attention scores (what that token attends to)
        """
        B, T_hist, S, D = x.shape
        T_total = self.total_frames
        
        # 1. Prepare Input (Mix of Real Data and Queries)
        x_input, history_mask, legacy_indices, resolved_adj = self._prepare_input_and_graph(
            x, causal_adj=causal_adj, parent_slots=parent_slots, child_slots=child_slots
        )
        attn_mask = self._build_attention_mask(T_total, resolved_adj, x.device)
        
        # 2. Flatten for Transformer: (B, T*S, D)
        x_flat = rearrange(x_input, 'b t s d -> b (t s) d')
        
        # 3. Attention forward with attention weights
        out_flat, attn_weights_list = self.transformer(
            x_flat, attn_mask=attn_mask, return_attention=True
        )
        
        # Select attention from specified layer (default: last layer)
        attn_weights = attn_weights_list[layer_idx]
        
        # 4. Unflatten output
        out = rearrange(out_flat, 'b (t s) d -> b t s d', t=T_total, s=S)
        
        # 5. Output Projection
        out = self.to_out(out)
        
        # 6. Extract attention scores for specific tokens
        attn_reshaped = rearrange(
            attn_weights, 'b (tq sq) (tk sk) -> b tq sq tk sk',
            tq=T_total, sq=S, tk=T_total, sk=S
        )
        
        attention_dict = {}
        
        # (A) Attention for masked slots at history timesteps (t=1 to T_hist-1)
        any_masked_ts = history_mask.any(dim=0)  # (T_hist, S)
        for t in range(1, T_hist):
            for slot_idx in torch.where(any_masked_ts[t])[0].tolist():
                key = f'masked_slot_{slot_idx}_t{t}'
                attention_dict[key] = attn_reshaped[:, t, slot_idx, :, :]
        
        # (B) Attention for all slots at the first future timestep (t=T_hist)
        first_future_t = T_hist
        for slot_idx in range(S):
            key = f'future_t{first_future_t}_slot_{slot_idx}'
            attention_dict[key] = attn_reshaped[:, first_future_t, slot_idx, :, :]
        
        mask_info = history_mask if (return_mask_grid or legacy_indices is None) else legacy_indices
        return out, mask_info, attention_dict

    def forward(
        self,
        x,
        causal_adj=None,
        parent_slots=None,
        child_slots=None,
        return_mask_grid=False,
    ):
        """
        Args:
            x: (B, T_hist, S, D)
            causal_adj: optional (S, S) or (B, S, S) adjacency matrix (adj[p, c] = 1)
            parent_slots: optional sequence of parent slot indices
            child_slots: optional sequence of child slot indices
            return_mask_grid: if True, returns bool mask (B, T_hist, S) (True = masked)
        """
        B, T_hist, S, D = x.shape
        
        # 1. Prepare Input (Mix of Real Data and Queries)
        x_input, history_mask, legacy_indices, resolved_adj = self._prepare_input_and_graph(
            x, causal_adj=causal_adj, parent_slots=parent_slots, child_slots=child_slots
        )
        attn_mask = self._build_attention_mask(self.total_frames, resolved_adj, x.device)
        
        # 2. Flatten for Transformer: (B, T*S, D)
        x_flat = rearrange(x_input, 'b t s d -> b (t s) d')
        
        # 3. Transformer forward (full attention by default, or causal/DAG mask)
        out_flat = self.transformer(x_flat, attn_mask=attn_mask)
        
        # 4. Unflatten
        out = rearrange(out_flat, 'b (t s) d -> b t s d', t=self.total_frames, s=S)
        
        # 5. Output Projection
        out = self.to_out(out)

        mask_info = history_mask if (return_mask_grid or legacy_indices is None) else legacy_indices
        return out, mask_info



class MaskedSlot_AP_Predictor(MaskedSlotPredictor):
    def __init__(
        self,
        num_slots: int,             # Total number of slots per frame
        slot_dim: int = 64,
        history_frames: int = 3,    # Number of input frames
        pred_frames: int = 1,       # Number of future frames to predict
        num_masked_slots: int = 2,  # N slots to mask (context masking)
        seed: int = 42,             # Random seed for masking
        depth: int = 6,
        heads: int = 8,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        future_action_conditioning: bool = False,  # If True, includes action conditioning in future frames
        **kwargs,
    ):
        # Always protect the last 2 slots (proprio and action) unless caller overrides.
        kwargs.setdefault("num_protected_tail_slots", 2)
        super().__init__(
            num_slots=num_slots,
            slot_dim=slot_dim,
            history_frames=history_frames,
            pred_frames=pred_frames,
            num_masked_slots=num_masked_slots,
            seed=seed,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
            **kwargs,
        )

        self.future_action_conditioning = future_action_conditioning
