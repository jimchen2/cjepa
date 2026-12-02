import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numpy as np

class NonCausalTransformer(nn.Module):
    """
    Transformer encoder over the flattened (time, slot) token grid.

    By default attention is bidirectional (full).  Passing ``attn_mask``
    allows causal variants, e.g. block-causal attention over time.
    """
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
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

    def forward(self, x, return_attention=False, attn_mask=None):
        # x: (B, SeqLen, D)
        # attn_mask: (SeqLen, SeqLen) bool, True = query i may NOT read key j
        attn_weights_list = [] if return_attention else None
        for attn, ff in self.layers:
            if return_attention:
                attn_out, attn_weights = attn(
                    x, x, x,
                    attn_mask=attn_mask,
                    need_weights=True,
                    average_attn_weights=True,
                )
                attn_weights_list.append(attn_weights)  # (B, SeqLen, SeqLen)
            else:
                attn_out, _ = attn(x, x, x, attn_mask=attn_mask, need_weights=False)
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
        num_masked_slots: int = 2,  # N slots to mask (context masking)
        seed: int = 42,             # Random seed for masking
        depth: int = 6,
        heads: int = 8,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        mask_mode: str = "fixed",
        causal_attention: bool = False,
        mask_slot_weights=None,
    ):
        """
        Args:
            mask_mode:
                - "fixed": legacy behaviour. The same slots are masked for
                  every sample and every training step.
                - "random": a new shared slot set is sampled every step.
                - "per_sample": independent latent intervention per sample.
            causal_attention:
                If True, use block-causal attention over time: a token at time
                t can only read tokens from times <= t. This prevents a masked
                child from peeking at the future of its context objects.
            mask_slot_weights:
                Optional per-slot sampling weights (length <= number of
                maskable slots). This is how "a little causal knowledge" is
                injected: raise the weight of the slots that are usually the
                *effect* (e.g. the child / the object being pushed) so they
                are masked more often, and lower the weight of the slots that
                are usually the *cause* (the parent), which stay visible.
        """
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.history_frames = history_frames
        self.pred_frames = pred_frames
        self.total_frames = history_frames + pred_frames
        self.num_masked_slots = num_masked_slots
        self.seed = seed
        if mask_mode not in {"fixed", "random", "per_sample"}:
            raise ValueError(f"Unknown mask_mode: {mask_mode}")
        self.mask_mode = mask_mode
        self.causal_attention = causal_attention
        if mask_slot_weights is not None:
            mask_slot_weights = torch.as_tensor(mask_slot_weights, dtype=torch.float)
            if mask_slot_weights.numel() > num_slots:
                raise ValueError("mask_slot_weights longer than num_slots")
            if (mask_slot_weights < 0).any():
                raise ValueError("mask_slot_weights must be non-negative")
        self.register_buffer(
            "mask_slot_weights",
            None if mask_slot_weights is None else mask_slot_weights,
            persistent=False,
        )

        # RNG for stochastic masking.  Kept on CPU so sampling is independent
        # of the device the model lives on.
        self._mask_generator = torch.Generator()
        self._mask_generator.manual_seed(seed)
        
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

        # 4. Backbone (Non-Causal Transformer)
        self.transformer = NonCausalTransformer(
            dim=slot_dim, depth=depth, heads=heads, 
            dim_head=dim_head, mlp_dim=mlp_dim, dropout=dropout
        )
        
        # 5. Output Head
        self.to_out = nn.Linear(slot_dim, slot_dim)

    def maskable_slot_count(self):
        """Number of slots that may be masked (subclasses can exclude aux nodes)."""
        return self.num_slots

    def _slot_sampling_weights(self, n_maskable):
        """Sampling distribution over maskable slots (uniform by default)."""
        weights = None
        if self.mask_slot_weights is not None:
            weights = self.mask_slot_weights[:n_maskable].clone()
            if float(weights.sum()) <= 0:
                weights = None
        return weights

    def _sample_slots(self, batch_size, n_maskable, n_masked):
        """
        Draw ``n_masked`` slots without replacement for each of ``batch_size``
        rows, vectorised and reproducible from the model's own generator.
        With weights this is Efraimidis-Spirakis weighted sampling without
        replacement.

        Returns: (batch_size, n_masked) long, on CPU.
        """
        weights = self._slot_sampling_weights(n_maskable)
        scores = torch.rand(batch_size, n_maskable, generator=self._mask_generator)
        if weights is not None:
            # Efraimidis-Spirakis weighted sampling without replacement:
            # key = log(u) / w, take the top-k keys.
            scores = torch.log(scores.clamp_min(1e-12)) / weights.clamp_min(1e-12)
        return scores.argsort(dim=1, descending=weights is not None)[:, :n_masked]

    def get_mask_indices(self, batch_size, device):
        """
        Select slots to mask.

        Returns:
            is_slot_masked: (S,) bool for shared modes, (B, S) bool for per_sample.
            masked_indices: (M,) long for shared modes, (B, M) long for per_sample.

        The legacy "fixed" mode re-seeds a local RNG on every call, which means
        the same slot subset is used for the entire training run.  "random"
        and "per_sample" instead draw from a persistent generator, turning
        masking into a stream of latent interventions.
        """
        n_maskable = self.maskable_slot_count()
        n_masked = min(self.num_masked_slots, n_maskable)

        if n_masked <= 0:
            if self.mask_mode == "per_sample":
                return (
                    torch.zeros(batch_size, self.num_slots, dtype=torch.bool, device=device),
                    torch.empty(0, dtype=torch.long, device=device),
                )
            return (
                torch.zeros(self.num_slots, dtype=torch.bool, device=device),
                torch.empty(0, dtype=torch.long, device=device),
            )

        if self.mask_mode == "fixed":
            # Legacy: same subset every call (mask_slot_weights is ignored here).
            rng = np.random.RandomState(self.seed)
            masked_indices = rng.choice(n_maskable, n_masked, replace=False)
            masked_indices = torch.from_numpy(masked_indices).to(device)
            is_slot_masked = torch.zeros(self.num_slots, dtype=torch.bool, device=device)
            is_slot_masked[masked_indices] = True
            return is_slot_masked, masked_indices

        if self.mask_mode == "random":
            # One new shared subset per forward pass.
            masked_indices = (
                self._sample_slots(1, n_maskable, n_masked)[0].to(device)
            )
            is_slot_masked = torch.zeros(self.num_slots, dtype=torch.bool, device=device)
            is_slot_masked[masked_indices] = True
            return is_slot_masked, masked_indices

        # per_sample: an independent intervention for every video in the batch.
        masked_indices = self._sample_slots(batch_size, n_maskable, n_masked).to(device)
        is_slot_masked = torch.zeros(batch_size, self.num_slots, dtype=torch.bool, device=device)
        is_slot_masked.scatter_(1, masked_indices, True)
        return is_slot_masked, masked_indices

    def prepare_input(self, x):
        """
        Constructs the input sequence for the Transformer.
        
        Logic:
        - t=0: ALWAYS Visible (Identity Anchor).
        - Masked Slots (Target): Visible at t=0, Masked at t=1 ~ T_total.
        - Unmasked Slots (Context): Visible at t=0 ~ T_hist, Masked at Future.
        
        Args:
            x: (B, T_hist, S, D) - Ground Truth History
        Returns:
            full_input: (B, T_total, S, D)
            mask_indices: indices of slots that were masked
        """
        B, T_hist, S, D = x.shape
        T_total = self.total_frames
        device = x.device

        # 1. Get mask indices (shared or per-sample)
        is_slot_masked, masked_indices = self.get_mask_indices(B, device)
        if is_slot_masked.dim() == 1:
            is_slot_masked = is_slot_masked.unsqueeze(0).expand(B, S)

        # 2. Prepare base components
        # Anchors: first frame of all slots (B, S, D)
        anchors = x[:, 0, :, :]
        anchor_queries = self.id_projector(anchors)

        # 3. Query grid: "predict the state of [anchor] at [time]"
        tokens_grid = self.mask_token.expand(B, T_total, S, D)
        pos_grid = self.time_pos_embed.expand(B, T_total, S, D)
        anchor_grid = anchor_queries.unsqueeze(1).expand(B, T_total, S, D)
        query_input = tokens_grid + pos_grid + anchor_grid

        # 4. Real-data grid (only history positions contain observations)
        real_grid = query_input.clone()
        real_grid[:, :T_hist] = x + self.time_pos_embed[:, :T_hist]

        # 5. Visibility mask
        #   - t=0: every slot is visible (identity anchor)
        #   - t=1..T_hist-1: only unmasked context slots are visible
        #   - future: always query tokens
        visible = torch.zeros(B, T_total, S, dtype=torch.bool, device=device)
        visible[:, 0, :] = True
        if T_hist > 1:
            visible[:, 1:T_hist, :] = ~is_slot_masked[:, None, :]

        final_input = torch.where(visible.unsqueeze(-1), real_grid, query_input)
        return final_input, masked_indices

    def build_attention_mask(self, num_frames, num_slots, device):
        """
        Block-causal mask over time.

        Tokens are laid out as (t, s) with s fastest.  A query at time t may
        attend to every slot at times <= t, but to nothing from the future.
        This keeps same-time object-to-object (parent/child) reasoning while
        enforcing the arrow of time.
        """
        if not self.causal_attention:
            return None
        token_time = torch.arange(num_frames, device=device).repeat_interleave(num_slots)
        # (query, key): True means "not allowed to attend"
        return token_time.unsqueeze(0) > token_time.unsqueeze(1)

    @torch.no_grad()
    def inference(self, x):
        """
        Inference function.
        Args:
            x: (B, T_hist, S, D) - Fully visible history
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
        
        # 2. History Part  (NO MASK)
        input_history = x + inf_time_pos_embed[:, :T_hist, :, :]
        
        tokens_grid = self.mask_token.expand(B, T_pred, S, D)
        pos_grid = inf_time_pos_embed[:, T_hist:T_total, :, :].expand(B, T_pred, S, D)
        anchor_grid = anchor_queries.unsqueeze(1).expand(B, T_pred, S, D)
        input_future = tokens_grid + pos_grid + anchor_grid
        full_input = torch.cat([input_history, input_future], dim=1)
        
        # Flatten
        x_flat = rearrange(full_input, 'b t s d -> b (t s) d')
        attn_mask = self.build_attention_mask(T_total, S, x.device)
        out_flat = self.transformer(x_flat, attn_mask=attn_mask)
        
        # Unflatten
        out = rearrange(out_flat, 'b (t s) d -> b t s d', t=T_total, s=S)
        out = self.to_out(out)
        return out[:, T_hist:, :, :]
    
    @torch.no_grad()
    def attention_probing(self, x, layer_idx=-1):
        """
        Forward pass with attention extraction for probing.
        
        Args:
            x: (B, T_hist, S, D)
            layer_idx: Which transformer layer's attention to return. 
                       -1 means the last layer. Default: -1.
        
        Returns:
            out: (B, T_total, S, D) - Predicted slots
            masked_indices: Indices of masked slots
            attention_dict: Dictionary with attention scores.
                Keys: 
                    - 'masked_slot_{i}_t{t}' for masked slots at history timesteps (t=1 to T_hist-1)
                    - 'future_t{T_hist}_slot_{s}' for all slots at the first future timestep
                Values: (B, T_total, S) normalized attention scores (what that token attends to)
        """
        B, T_hist, S, D = x.shape
        T_total = self.total_frames
        
        # 1. Prepare Input (Mix of Real Data and Queries)
        x_input, masked_indices = self.prepare_input(x)  # (B, T_total, S, D)
        
        # 2. Flatten for Transformer: (B, T*S, D)
        x_flat = rearrange(x_input, 'b t s d -> b (t s) d')
        
        # 3. Attention with optional temporal causality
        attn_mask = self.build_attention_mask(T_total, S, x.device)
        out_flat, attn_weights_list = self.transformer(
            x_flat, return_attention=True, attn_mask=attn_mask
        )
        
        # Select attention from specified layer (default: last layer)
        # attn_weights shape: (B, T*S, T*S)
        attn_weights = attn_weights_list[layer_idx]
        
        # 4. Unflatten output
        out = rearrange(out_flat, 'b (t s) d -> b t s d', t=T_total, s=S)
        
        # 5. Output Projection
        out = self.to_out(out)
        
        # 6. Extract attention scores for specific tokens
        # Reshape attention to (B, T_total, S, T_total, S) for easier indexing
        # attn[b, t_q, s_q, t_k, s_k] = attention from query (t_q, s_q) to key (t_k, s_k)
        attn_reshaped = rearrange(attn_weights, 'b (tq sq) (tk sk) -> b tq sq tk sk', 
                                   tq=T_total, sq=S, tk=T_total, sk=S)
        
        attention_dict = {}
        
        # (A) Attention for masked slots at history timesteps (t=1 to T_hist-1)
        # These are positions where masked slots have query tokens instead of real data.
        # In per_sample mode the masked set can differ across the batch, so probe
        # the union of all slots that were intervened on.
        if masked_indices.dim() > 1:
            probe_slots = torch.unique(masked_indices).tolist()
        else:
            probe_slots = masked_indices.tolist()
        for slot_idx in probe_slots:
            for t in range(1, T_hist):  # t=1 to T_hist-1
                key = f'masked_slot_{slot_idx}_t{t}'
                # Get attention: (B, T_total, S) - what this token attends to
                attn_slice = attn_reshaped[:, t, slot_idx, :, :]  # (B, T_total, S)
                attention_dict[key] = attn_slice
        
        # (B) Attention for all slots at the first future timestep (t=T_hist)
        first_future_t = T_hist
        for slot_idx in range(S):
            key = f'future_t{first_future_t}_slot_{slot_idx}'
            # Get attention: (B, T_total, S) - what this token attends to
            attn_slice = attn_reshaped[:, first_future_t, slot_idx, :, :]  # (B, T_total, S)
            attention_dict[key] = attn_slice
        
        return out, masked_indices, attention_dict

    def forward(self, x):
        """
        Args:
            x: (B, T_hist, S, D)
            return_indices: If True, returns the indices of masked slots.
        """
        B, T_hist, S, D = x.shape
        
        # 1. Prepare Input (Mix of Real Data and Queries)
        x_input, masked_indices = self.prepare_input(x) # (B, T_total, S, D)
        
        # 2. Flatten for Transformer: (B, T*S, D)
        x_flat = rearrange(x_input, 'b t s d -> b (t s) d')
        
        # 3. Full or block-causal attention over (time, slot) tokens
        attn_mask = self.build_attention_mask(self.total_frames, S, x.device)
        out_flat = self.transformer(x_flat, attn_mask=attn_mask)
        
        # 4. Unflatten
        out = rearrange(out_flat, 'b (t s) d -> b t s d', t=self.total_frames, s=S)
        
        # 5. Output Projection
        out = self.to_out(out)

        return out, masked_indices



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
        mask_mode: str = "fixed",
        causal_attention: bool = False,
    ):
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
            mask_mode=mask_mode,
            causal_attention=causal_attention,
        )

        self.future_action_conditioning = future_action_conditioning

    def maskable_slot_count(self):
        # The last two slots are proprioception and action, never mask them.
        return self.num_slots - 2


def masked_slot_mse(pred, target, mask_indices, include_anchor=False):
    """
    MSE on masked slots only.

    Args:
        pred, target: (B, T, S, D)
        mask_indices: (M,) shared indices or (B, M) per-sample indices.
        include_anchor: if False (default), drop t=0.  The t=0 state is a
            visible identity anchor, so including it only measures copying.

    Returns:
        Scalar MSE.  Returns a differentiable zero when nothing is masked.
    """
    if mask_indices is None or mask_indices.numel() == 0:
        return pred.sum() * 0.0

    if not include_anchor:
        pred = pred[:, 1:]
        target = target[:, 1:]

    if pred.shape[1] == 0:
        return pred.sum() * 0.0

    if mask_indices.dim() == 1:
        return F.mse_loss(pred[:, :, mask_indices], target[:, :, mask_indices])

    # Per-sample masking: gather the selected slots for each batch element.
    B, T, S, D = pred.shape
    M = mask_indices.shape[1]
    gather_idx = mask_indices[:, None, :, None].expand(B, T, M, D)
    return F.mse_loss(pred.gather(2, gather_idx), target.gather(2, gather_idx))
