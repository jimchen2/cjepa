# How C-JEPA masks, and how to make that mask more causal

This note explains three things in order:

1. what a "slot" is and where the mask acts,
2. how the mask can be changed (and what has been added in this repo),
3. how masking can be made more *causal*, including the "add a little causal
   knowledge for one child" idea.

Everything below refers to real code: `MaskedSlotPredictor` in
`src/cjepa_predictor.py`.

---

## 1. Slots: the unit of masking

The world model never sees pixels. A slot encoder (SAVi / StoSAVi) turns each
video frame into `S` object-centric vectors:

```
x: (B, T_hist, S, D)      B videos, T_hist history frames, S slots, D dims
```

So a slot is "one object, at one time". The predictor flattens the grid into
`T_hist + T_pred` frames of `S` tokens each:

```
token (t, s)   t = 0 .. T-1   (time)      s = 0 .. S-1   (object)
```

Two axes, one mask. The mask is over the **slot axis** (which object is hidden),
and the visibility rule is applied per `(t, s)`. Time is never shuffled or
dropped; only the object's own observations are removed.

Why objects and not patches? Because a patch mask teaches "fill in texture",
while a slot mask teaches "infer what this object must have done, given what the
other objects did". That is the level at which causal questions are asked.

## 2. What "masking" concretely does to a token

Each position in the grid is built from two candidate tokens:

```
query token (t,s) = mask_token + time_embed(t) + id_projector(x[b, 0, s])
real  token (t,s) = x[b, t, s] + time_embed(t)
```

The mask decides which one is used:

| position | masked slot | unmasked slot |
|---|---|---|
| `t = 0` | **real** (identity anchor) | **real** |
| `1 ≤ t < T_hist` | **query** | **real** |
| `t ≥ T_hist` (future) | **query** | **query** |

Three consequences worth noticing:

* Masking is an **intervention in latent space**, not noise. Nothing is set to
  zero and no random patch is drawn; the object is replaced by a fixed learned
  placeholder plus "this is what the object looked like at t=0".
* The `t=0` anchor stays visible. It tells the model *which object* is missing
  (its appearance/identity) but not *what it does next*.
* Future slots are query tokens for everyone, masked or not. That is where the
  prediction loss comes from.

The whole visible/query decision collapses to one boolean tensor in
`prepare_input`:

```python
visible = torch.zeros(B, T_total, S, dtype=torch.bool)
visible[:, 0, :] = True                      # anchor
visible[:, 1:T_hist, :] = ~is_slot_masked    # context objects
final_input = torch.where(visible.unsqueeze(-1), real_grid, query_input)
```

## 3. What is supervised

The transformer outputs a prediction for **every** `(t, s)`, but the loss is
selective:

* `masked_slot_mse(...)`: MSE only on the masked slots, `t ≥ 1` by default
  (`include_anchor=False`). Predicting `t=0` would be copying a token the model
  can already see, so it is dropped.
* the ordinary future loss: predict `t ≥ T_hist` for all slots from the
  detached target embeddings.

Masking therefore creates a *self-supervised intervention*: hide object `c`,
keep the others, and require the model to reconstruct `c`'s trajectory. If the
model can only do this by using the other objects' states, it has learned
something about how they interact.

## 4. How the mask can be changed

All sampling lives in `get_mask_indices`. Three modes:

| `mask_mode` | what is sampled | effect |
|---|---|---|
| `fixed` | once, from `seed`; identical every call | the original paper setting: one permanent task, e.g. slots `[0, 1]` of 7 |
| `random` | one shared subset per forward pass | the task changes every step, all videos get the same mask |
| `per_sample` | one subset per video | every example in the batch is a different intervention (default) |

Why this matters: with `fixed`, the model can learn "slot 0 and 1 are the ones I
must reconstruct" and specialise its attention. With `per_sample`, every slot
must be reconstructable from every other subset, which is a much stronger and
less shortcut-prone objective. The cost is higher gradient variance.

Other knobs that change the mask without touching the architecture:

* `num_masked_slots` — the mask ratio. `1` is easy, `S-1` is nearly
  "predict everything from one object" and is a good stress test.
* `mask_slot_weights` — a per-slot sampling distribution (see §6). Uniform by
  default.
* `maskable_slot_count()` — subclasses can exclude nodes. `MaskedSlot_AP_Predictor`
  returns `num_slots - 2` so proprioception and action are never masked.
* `masked_loss_include_anchor` — whether `t=0` counts in the masked loss.
* the visibility table in §2 — if you want a *time* mask (hide a whole frame,
  hide a window), this is the place to change, not `get_mask_indices`.

Reproducing the paper: `mask_mode=fixed`, `causal_attention=false`,
`masked_loss_include_anchor=true`.

## 5. Making masking more causal

### 5.1 The leakage that full attention leaves open

With the original full (bidirectional) attention over the `(t, s)` grid, a
query token for the masked child at `t=2` can attend to a *visible parent at
`t=4`*. The parent's future is exactly the information that should not be
available when explaining the child's past. In that regime the masked loss can
be solved by looking forward in time instead of reasoning about interaction.

### 5.2 Block-causal attention over time

`causal_attention: true` builds a mask in `build_attention_mask`:

```python
token_time = torch.arange(T).repeat_interleave(S)
attn_mask  = token_time.unsqueeze(0) > token_time.unsqueeze(1)   # True = blocked
```

* same frame: all slots see all slots (object-to-object reasoning survives),
* across frames: token `t` may only read times `≤ t`,
* future tokens are invisible to the past.

This is the minimum change that makes the objective a *prediction* problem
rather than an interpolation problem. It is also what makes the attention maps
interpretable as a directed, time-ordered graph: a parent can influence a child
at the same or a later time, never earlier.

### 5.3 Mask the effect, not the cause

Causal language: `do(parent)` then observe `child`. In a masked-slot model the
two operations are not symmetric:

* mask the **child** → the parents stay visible → the model must predict the
  effect. This is the interventional direction and the useful one.
* mask the **parent** → the child stays visible → the model performs
  abduction: "what state of the parent would explain this child?".

Uniform masking does both, half of the time, and spends capacity on the
backward direction. Asymmetric masking (§6) fixes that.

### 5.4 What is still leakage

* the `t=0` anchor: hiding the trajectory but keeping the appearance is
  intended, but if appearance alone predicts the trajectory (e.g. a static
  scene), the task is easy. Diagnostic: compare masked-slot MSE with and
  without the anchor.
* unmasked context objects at the *same* frame as a masked query: intended
  (that is the interaction signal), but it means "causal" here means
  "time-causal", not "no contemporaneous information".
* the target embedding: it comes from a detached / EMA encoder, otherwise the
  encoder and the predictor can collude.

## 6. "Add a little causal knowledge for one child"

The phrase is ambiguous, so here are three readings, from cheapest to most
invasive. All of them keep the mask as the interface.

### Reading A (soft prior): bias *which* slots get masked

`mask_slot_weights` is a per-slot sampling distribution. Put weight on the
slots that are usually the *effect* (the child, the pushed block, the ball being
hit) and ~0 on the slots that are usually the *cause* (the parent, the pusher,
the hand):

```yaml
mask_mode: per_sample
num_masked_slots: 2
mask_slot_weights: [0.0, 0.0, 1.0, 1.0]   # subjects 0,1 = causes; 2,3 = effects
```

Now the child is always masked and the parents are always visible: every step is
an `do(parent)`-style query. This adds one sentence of causal knowledge (a
partial order over slots) and nothing else: no new parameters, no new loss, no
labels. It is the natural "a little" version, and it is easy to ablate
(uniform → weighted).

Implementation detail: sampling is weighted-without-replacement
(Efraimidis–Spirakis), so the prior biases the distribution without forbidding
other masks; keep a small floor (e.g. `0.05`) on the parent weights if you want
the model to still see occasional abduction tasks.

### Reading B (curriculum): one child first, more later

Start with `num_masked_slots` around 1–2 and the child weighted high; after the
model has learned the pair, raise the number of masked slots and flatten the
weights. Cheap to implement as a per-epoch change to `num_masked_slots` and
`mask_slot_weights`. This avoids the cold-start problem where a heavily masked
scene has no visible cause at all.

### Reading C (supervision): a small auxiliary term

If a subset of data has a known parent→child relation (or a hand/object contact
label), add a weak loss on top of the existing one:

* attention asymmetry: penalise attention from parent queries to child keys;
* a small adjacency head over `S × S` slots, trained with `λ·BCE`, where `λ`
  is deliberately small (`0.01–0.1`);
* a conditioning bottleneck: add the pooled visible-parent state to the child's
  query token, so the child query is literally "given the parent, predict me".

Keep `λ` small and monitor the masked-slot MSE: if the auxiliary term dominates,
the predictor starts fitting the graph and stops fitting the dynamics.

### Failure modes to watch

* collapse to a static prior: the model predicts the dataset mean trajectory
  for every child. Symptom: masked MSE plateaus high, rollouts look frozen.
* anchor shortcut: appearance at `t=0` already determines the answer.
* weight leakage: if a slot's semantic role changes across samples (slot
  permutation), a fixed weight vector silently mismatches. Check that the slot
  encoder is roughly consistent, or use role-agnostic weights.
* the child is never masked with `fixed` mode: `mask_slot_weights` only affects
  `random` / `per_sample`.

## 7. Suggested ablation order

1. `fixed` vs `per_sample` (same compute, isolates the estimator).
2. `causal_attention` off → on.
3. `masked_loss_include_anchor` true → false.
4. `mask_slot_weights` uniform → child-only.
5. Then Reading C, if the graph is really the target.

Report, per setting: masked-slot MSE, multi-step rollout error, and an
asymmetry score from the attention maps (mean attention parent→child minus
child→parent at the same frame). A causal mask should raise the asymmetry
score; if it does not, the model is not using the parent.

## 8. Where things live

| file | role |
|---|---|
| `src/cjepa_predictor.py` | `MaskedSlotPredictor`, `mask_mode`, `causal_attention`, `mask_slot_weights`, `build_attention_mask`, `masked_slot_mse` |
| `configs/config_train_causal*.yaml` | `mask_mode`, `causal_attention`, `masked_loss_include_anchor`, `mask_slot_weights` |
| `src/train/train_causalwm*.py` | passes the config values to the predictor, uses `masked_slot_mse` |
| `tests/test_causal_masking.py` | fixed/random/per-sample behaviour, causality of attention, per-sample loss, weighted prior |
