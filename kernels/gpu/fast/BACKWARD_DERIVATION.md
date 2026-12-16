# Backward pass of causal RACE Attention

File references in this document (`kernels/...`, `tests/...`, `reference.py`, `src/...`) are to the source repository named in `README.md`, not to this one.

This document derives the vector-Jacobian product (VJP) that `kernels/race_causal_bwd.cu` implements, in the same decomposition the kernels use.
It is the exact gradient of the forward in this directory: paper Algorithm 1 made causal, with one global normalization per query and no eps.
Every formula below is checked numerically in fp64 by `tests/test_backward_reference.py` (section 10).
`reference.py::race_causal_backward_reference` is sections 2-5 written as PyTorch, and `reference.py::race_causal_backward_emulation` is section 7 (the kernels' tiles and sub-chunks) written as PyTorch.
The chain rule through φ, tanh and the planes is the non-causal one, derived in `src/noncausal/BACKWARD_DERIVATION.md` sections 6 and 7; it is summarized in section 6 here and not repeated.

## 1. The forward, as the backward sees it

Everything is per stream (one batch element and one head), except β, which is a single scalar shared by all streams.
Indices: i runs over queries, j over keys, s over the S = L·R features (s = l·R + r), c over the d columns.
Φ_Q,i = Φ(qᵢ) and Φ_K,j = Φ(kⱼ) are the feature vectors of `README.md` (the L tables' corner probabilities, table-major).
kᵢⱼ = ⟨Φ_Q,i, Φ_K,j⟩ > 0.

The forward computes, for every query i:

- the inclusive prefix states Aᵢ = ∑_{j≤i} Φ_K,j ∈ R^S and Bᵢ = ∑_{j≤i} Φ_K,j ⊗ vⱼ ∈ R^{S×d},
- Numᵢ = Bᵢᵀ Φ_Q,i = ∑_{j≤i} kᵢⱼ vⱼ and Denᵢ = Φ_Q,i · Aᵢ = ∑_{j≤i} kᵢⱼ,
- Oᵢ = Numᵢ / Denᵢ, and Oᵢ = 0 if Denᵢ = 0 (only after fp32 underflow at very large β).

The backward receives gᵢ = ∂ℒ/∂Oᵢ and returns ∂ℒ/∂q, ∂ℒ/∂k, ∂ℒ/∂v and ∂ℒ/∂β.
"dX" is short for ∂ℒ/∂X.
W is a fixed random buffer, so there is no dW.

## 2. Through the division

As in the non-causal case:

- dNumᵢ = gᵢ / Denᵢ,
- dDenᵢ = −(gᵢ · Oᵢ) / Denᵢ = −(gᵢ · Numᵢ) / Denᵢ².

The kernels use the second form with gNumᵢ = gᵢ · Numᵢ computed in fp32 from the same terms the query side needs anyway (section 3), not from the bf16 output O.
So the backward never reads O, and the bf16 rounding of O does not enter dDen.

If Denᵢ = 0 the forward's output does not depend on any input, so 1/Denᵢ and dDenᵢ are both set to 0 and query i sends no gradient anywhere.

Two per-token weights carry everything the key side needs from the query side:

  wᵢ = (1/Denᵢ, dDenᵢ).

Write ĝᵢ = [gᵢ / Denᵢ, dDenᵢ] ∈ R^{d+1} and v̂ⱼ = [vⱼ, 1] ∈ R^{d+1}.
The extra column carries the denominator, the same trick as [V | 1] in the forward.

## 3. Query side

Numᵢ and Denᵢ are linear in Φ_Q,i, with coefficients Bᵢ and Aᵢ, so

  dΦ_Q,i = Bᵢ dNumᵢ + Aᵢ dDenᵢ.

Define yᵢ = Bᵢ gᵢ ∈ R^S, the dot product of every row of the prefix state with gᵢ.
Then

- gNumᵢ = gᵢ · Numᵢ = Φ_Q,i · yᵢ,
- dDenᵢ = −gNumᵢ / Denᵢ²,
- dΦ_Q,i = yᵢ / Denᵢ + Aᵢ dDenᵢ.

This is the non-causal query side with the totals (A, B) replaced by the prefix states (Aᵢ, Bᵢ) of query i.
Since the forward's states are exactly these prefixes, the query side walks the sequence in the forward's order.

Equivalently, with ∂ℒ/∂kᵢⱼ = ⟨ĝᵢ, v̂ⱼ⟩ for j ≤ i, dΦ_Q,i = ∑_{j≤i} ⟨ĝᵢ, v̂ⱼ⟩ Φ_K,j = [Bᵢ | Aᵢ] ĝᵢ (design section 11.1).
The kernel cannot use that form directly on the query side, because ĝᵢ contains dDenᵢ, which needs gNumᵢ, which needs yᵢ; section 7 shows how the sub-chunk form gets yᵢ first.

## 4. Key side: suffix states

kᵢⱼ appears in the outputs of every query i ≥ j, so the key side sums over the future.
Define the inclusive suffix states

  ZBⱼ = ∑_{i≥j} Φ_Q,i ⊗ (gᵢ / Denᵢ) ∈ R^{S×d},   ZAⱼ = ∑_{i≥j} Φ_Q,i dDenᵢ ∈ R^S.

They have exactly the shape of the forward's prefix states, with keys replaced by queries, values by gᵢ/Denᵢ and the unit mass by dDenᵢ, and they are summed from the end.
Then

- dvⱼ = ∑_{i≥j} kᵢⱼ gᵢ / Denᵢ = ZBⱼᵀ Φ_K,j,
- dΦ_K,j = ∑_{i≥j} ⟨ĝᵢ, v̂ⱼ⟩ Φ_Q,i = ZBⱼ vⱼ + ZAⱼ.

This is the non-causal key side (dv = ∑ φ dB, dφ_K = dB · v + dA) with the totals (dA, dB) replaced by the suffix states (ZAⱼ, ZBⱼ) of key j.

## 5. Why the prefix and suffix forms are the exact VJP

ℒ depends on kᵢⱼ only through Numᵢ and Denᵢ for j ≤ i, so ∂ℒ/∂kᵢⱼ = dNumᵢ · vⱼ + dDenᵢ = ⟨ĝᵢ, v̂ⱼ⟩ for j ≤ i and 0 otherwise.
kᵢⱼ is bilinear in (Φ_Q,i, Φ_K,j), so dΦ_Q,i = ∑ⱼ ∂ℒ/∂kᵢⱼ Φ_K,j and dΦ_K,j = ∑ᵢ ∂ℒ/∂kᵢⱼ Φ_Q,i.
Substituting the mask j ≤ i gives the prefix sum of section 3 and the suffix sum of section 4.
v enters only through Numᵢ, linearly, which gives dvⱼ.
The diagonal i = j is in both sums, as in the forward's inclusive mask.

## 6. Through φ to q, k and β

For one token, one table and a corner gradient γ[r] = ∂ℒ/∂φ[r] (γ = dΦ_Q on the query side, dΦ_K on the key side), with uₜ = tanh(w_{l,t} · x), pₜ = σ(2βuₜ) and cᵣₜ = sᵣₜ − (2pₜ − 1) (evaluated as 2σ(−2βuₜ) for s = +1 and −2σ(2βuₜ) for s = −1, without cancellation):

- hₜ = ∑ᵣ φ[r] γ[r] cᵣₜ,
- ∂ℒ/∂zₜ = β hₜ (1 − uₜ²) for zₜ = w_{l,t} · x,
- ∂ℒ/∂x = ∑ₗ ∑ₜ ∂ℒ/∂z_{l,t} w_{l,t},
- this token's contribution to dβ is ∑ₜ uₜ hₜ.

dβ is the sum of ∑ₜ uₜ hₜ over every query and every key, every table, and, since β is one scalar, every batch element and head.
The non-causal derivation (sections 6 and 7) shows why the factor is β and not 2β, and why β = 0 gives dq = dk = 0 exactly; both carry over unchanged because only φ's dependence on x and β is involved.

## 7. The decomposition the kernels use

The forward's two levels carry over: tiles of T_blk tokens (the forward's tile length, so its saved tile prefixes can be reused) and sub-chunks of C = 32 tokens inside a tile.
C = 32 divides every forward tile length (the forward's C is 32 or 64).

### 7.1 Query side (B3a): forward walk

One CTA per (tile, stream) starts from the forward's exclusive tile prefix (A, B), saved from the forward (section 8), and walks its sub-chunks in order.
For a sub-chunk with rows Φ_Q, Φ_K, V, g (C rows each) and the state (A, B) before it:

- Y = g Bᵀ + tril(g Vᵀ) Φ_K (C×S): row i is yᵢ = Bᵢ gᵢ, the carry term from the state plus the masked in-chunk keys.
- A_inc = 1 Aᵀ + tril(1) Φ_K (C×S): row i is Aᵢ.
- Denᵢ = Φ_Q,i · A_inc,i and gNumᵢ = Φ_Q,i · Yᵢ.
- 1/Denᵢ, dDenᵢ = −(gNumᵢ / Denᵢ) / Denᵢ, and dΦ_Q = Y / Den + A_inc dDen, row by row.
- Through φ (section 6) to dq; the per-token weights wᵢ go to global memory.
- Then the state moves past the sub-chunk: B ← B + Φ_Kᵀ V and A ← A + colsum(Φ_K).

Den is formed as Φ_Q · Aᵢ rather than the forward's Φ_Q · A_prev + rowsum(G); the two are equal in exact arithmetic, differ by fp32 rounding, and the backward needs only its own consistent value.
This avoids computing G on the query side at all.

### 7.2 Suffix tile totals and scan (B1, B2)

- B1: per tile, ZB_t = ∑_{i in tile} Φ_Q,i ⊗ gᵢ/Denᵢ and ZA_t = ∑_{i in tile} Φ_Q,i dDenᵢ.
  This is the forward's K1 with (keys, values) replaced by (queries, g) and per-token weights wᵢ, exactly as the non-causal backward reuses its bucket build.
- B2: exclusive scan over tiles from the end: tile t receives ∑_{t' > t} Z_t'.
  This is the forward's K2 walking the tiles in reverse index order.

### 7.3 Key side (B3b): reverse walk

One CTA per (tile, stream) starts from the tile's exclusive suffix (ZA, ZB) and walks its sub-chunks in reverse order.
For a sub-chunk, with ĝ = g / Den row by row and the suffix state (ZA, ZB) after the sub-chunk:

- E = tril(ĝ Vᵀ + dDen 1ᵀ) (C×C): Eᵢⱼ = ⟨ĝᵢ, v̂ⱼ⟩ for j ≤ i.
- G = tril(Φ_Q Φ_Kᵀ) (C×C).
- dΦ_K = V ZBᵀ + 1 ZAᵀ + Eᵀ Φ_Q (C×S).
- dV = Φ_K ZB + Gᵀ ĝ (C×d).
- Through φ (section 6) to dk.
- Then the state moves before the sub-chunk: ZB ← ZB + Φ_Qᵀ ĝ and ZA ← ZA + Φ_Qᵀ dDen.

### 7.4 dβ (B4)

B3a and B3b each write one dβ partial per CTA; B4 is one CTA that sums all partials in a fixed order (serial per thread, then a fixed pairwise tree), the non-causal `beta_grad_reduce_kernel`.

### 7.5 Order of the launches

B3a, B1, B2, B3b, B4.
B3a must run first because B1 and B3b need the weights wᵢ, which need gNumᵢ.
Design section 11.2 ran B1 first, with dDen formed from the saved bf16 O and a saved Den; section 8 says why that is not done.

## 8. What is saved and what is recomputed

Saved by `RaceCausalFunction` (`ops.py`):

- q, k, v, W, β (the inputs).
- The forward's workspace after K2, the exclusive prefix (A, B) at each tile start: fp32 [tiles, B·H, L, R·(d+1)], S·(d+1) floats per tile per stream, and the tile length.
  At the training shape (d = 128, P = 3, L = 3, T = 2048) with the automatic tile length this is at most 64 tiles × 24 · 129 floats = 0.76 MiB per stream (the forward picks short tiles at small B·H to fill the GPU, longer ones at large B·H).
  At T = 2²¹, B·H = 8, d = 64, P = 4, L = 4 it is 130 MiB (design section 8), 65 bytes per token.

The training forward is the unchanged K1, K2, K3; it only keeps the workspace instead of freeing it, so its output is bitwise the output of the inference forward.

Not saved:

- O.
  dDen uses gNum = Φ_Q · y, and y is needed for dΦ_Q anyway, so O costs nothing to avoid, and the bf16 rounding of O never enters the gradient.
- Den per token.
  B3a recomputes it from A_inc, which it needs for dΦ_Q anyway; saving it from the forward would mean changing K3.
- Φ, u and the sigmoids, G, all in-tile running states: recomputed from q and k.
  Nothing O(T·S) is stored.

Temporary memory of the backward:

- the suffix workspace, the same size as the forward workspace,
- the per-token weights wᵢ, 8 bytes per token,
- the dβ partials, 2 floats per (tile, stream).

Second derivatives are not supported: `backward` is decorated with `once_differentiable`, so a double backward raises instead of being silently wrong.

## 9. Determinism

- Every dq row is written by the one B3a CTA whose tile holds it, and every dk and dv row by the one B3b CTA whose tile holds it.
  Every per-token weight is written once, by B3a.
- Every sum inside a CTA has an order fixed by the code: products are register micro-tiles with a serial k loop, row sums are fixed shuffle trees, and the state updates have one owner per element.
- B1 sums each tile in the forward K1's fixed order, B2 walks the tiles in a fixed (reverse) order, and B4 sums the dβ partials in a fixed order.
- Nothing uses atomics.

So the gradients are bitwise identical run to run on the same GPU, binary and tile length, which `tests/test_backward_cuda.py::test_backward_is_bitwise_deterministic` checks.
A different tile length changes the summation order of the forward and of the backward, so results then differ by rounding.

## 10. Numerical check of the derivation

`tests/test_backward_reference.py` runs on CPU in fp64 in about 7 seconds:

- `race_causal_backward_reference` against `torch.autograd` of `race_causal_reference`, for P ∈ {1, 3, 4, 5}, L ∈ {1, 3, 4}, d ∈ {64, 128} and β ∈ {1/√128, 1, 4}, with B = H = 2, T = 23 and 8-token blocks.
- `race_causal_backward_emulation` (tiles, sub-chunks, the forward walk of B3a, the reverse scan of B2 and the reverse walk of B3b) against autograd, with one partial tile, one full tile, several tiles with a partial last sub-chunk, tile = sub-chunk, and C = 32 with 64-token tiles at d = 128, P = 3, L = 3; and its per-token weights against the reference's.
- `torch.autograd.gradcheck` of an autograd function whose backward is `race_causal_backward_reference`, which compares the decomposition with finite differences independently of autograd.
- β = 0 (dq = dk = 0 exactly), the β symmetry, a gradient on O₀ alone (O₀ = v₀, so only dv₀ = g₀ survives), and a query whose Den underflows in fp32.

Largest errors over the grid, relative to the largest entry of each autograd gradient (for dβ, relative to ∑|uₜhₜ|):

| gradient | reference | emulation |
|---|---|---|
| dq | 9.5 × 10⁻¹⁴ | 1.5 × 10⁻¹³ |
| dk | 2.0 × 10⁻¹⁴ | 1.7 × 10⁻¹⁴ |
| dv | 8.6 × 10⁻¹⁶ | 1.7 × 10⁻¹⁵ |
| dβ | 4.6 × 10⁻¹⁵ | 4.4 × 10⁻¹⁵ |

These are fp64 roundoff (dq is largest because y/Den and A dDen nearly cancel, section 11), so both decompositions are the exact VJP of the forward.

## 11. Edge cases and conditioning

- Den underflow: section 2.
- Saturated tanh: as in the non-causal backward, many dq and dk rows are tiny because 1 − u² ≈ 4 exp(−2|z|), and fp32 evaluates 1 − u² with an absolute error near 2⁻²³, so the test tolerances scale with ∂ℒ/∂u rather than with ∂ℒ/∂x (`tests/causal_numerics.py`).
- Cancellation in dΦ_Q: yᵢ/Denᵢ and Aᵢ dDenᵢ nearly cancel when the buckets' mean values are close to Oᵢ; the fp32 error then scales with the two terms, and the tolerance scale takes both in absolute value.
  The key side has the same structure in ZBⱼ vⱼ and ZAⱼ.
- Early queries: query i sees i + 1 keys, so the first rows of a sequence have the least averaging; nothing in the backward divides by the number of keys, so they need no special care.
