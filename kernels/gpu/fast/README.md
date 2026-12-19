# Fast causal RACE kernels with global normalization (optional backend)

These are bf16 CUDA kernels for the causal forward and backward of RACE Attention with global normalization (Algorithm 1 of the paper, made causal).
They are an opt-in alternative to `RaceCausalFn` for new training runs; nothing in the existing per-bucket path uses them.
The Python entry points are in `scaling/race_causal_fast.py` (`race_causal_global`, `RaceCausalFast`), and nanochat selects them with `GPTConfig.race_backend = "global_fast"`.

## Where the code comes from

The kernel sources, headers and the torch binding come from github.com/Arunjay4213/race-attention-kernel, branch `causal-backward` at commit 4449777 (files under `src/causal_v2/kernels/` and two headers from `src/noncausal/kernels/`), under the MIT license in `LICENSE` in this directory.
The only change is the include paths, flattened into this directory.
Comments in the sources that cite `docs/...`, `src/...` or `tests/...` refer to that repository.
`BACKWARD_DERIVATION.md` is the derivation of the backward from the same commit.
`race_fast_build.py` is new: it compiles the extension for the GPU that is running.

## What it computes

With the bucket probabilities pQ_i, pK_j ∈ R^S of `race_common.soft_hash_probs` (same planes, corner order and temperature 1/√D):

- A_i = ∑_{j≤i} pK_j and B_i = ∑_{j≤i} pK_j ⊗ v_j (prefix sums over all S = L·2^Kbits buckets).
- O_i = (pQ_i · B_i) / (pQ_i · A_i): one denominator over all buckets of all tables, and no eps.
- `RaceCausalFn` computes O_i = ∑_s pQ_i[s] · B_i[s] / (A_i[s] + eps) instead, a different function.
  Each table's probabilities sum to 1, so that output is about L times the global one, and `race_causal_global` multiplies the output by L by default (`scale`, `GPTConfig.race_global_scale`; V is scaled, not the bf16 output, since the output is linear in V).
  With the factor, a d12 nanochat run tracks the per-bucket path's val loss, and the released d24 checkpoints run on this backend at +0.2% val loss (both measured on an H200); `scale=1` gives the unscaled formula.
- The backward is the exact gradient of the formula above (`BACKWARD_DERIVATION.md`); W (the planes) and the temperature get no gradient, as in the existing path.
- Hashing happens inside the kernels from bf16 Q and K; the [N, T, S] probabilities are never written to memory.

## Shapes, precision, determinism

- Head dim D ∈ {64, 128}, Kbits (P) ≤ 5, L ≤ 4; `race_causal_fast.check_supported` raises a ValueError for anything else.
- Q, K, V, dO are read as bf16 and O, dQ, dK, dV are written as bf16; all sums are fp32.
  Measured on an L4 against an fp64 reference: forward and gradient errors are about one bf16 rounding (max error / max reference entry up to 4.5e-3 for the gradients and 2.5e-3 for the output, against 2⁻⁸ = 3.9e-3 for one bf16 rounding).
- With the L scale and L = 3, bf16(3 · V) is one more rounding, so the output against an exact fp64 computation is up to 5.2e-3 at the nanochat shape (2.2e-3 unscaled).
- Bitwise deterministic: no atomics, one writer per output row and a fixed order for every sum.
- Calls where no input requires grad (or under `no_grad` / `inference_mode`, as in `GPT.generate`) run the forward alone, on tensor cores (`race_causal_fwd_tc.cu`) when the shape fits, and do not need the backward to fit.
  Calls that need gradients run the fp32 CUDA-core forward and save its state for the backward.
- The kernels are registered as `torch.library` custom ops (`race_fast::forward`, `race_fast::forward_train`, `race_fast::backward`) with an autograd formula and fake implementations, so `torch.compile` traces them without a graph break; the shared-memory checks run once per shape and GPU.
- Needs sm_80 or newer and nvcc; the first call compiles for the running GPU (about 40 s) and torch caches the build.
- Shared memory per block limits some shapes: on GPUs with 99 KiB per block (L4, L40S, A10G) see below; by shared-memory size an A100 (163 KiB) has room for every shape except (D, Kbits, L) = (128, 5, 4), and an H100 (227 KiB) has room for all of them (computed from the sizes, not measured).
  The backward has been run on an L4 only; the forward has also run on an A10G, an L40S, an A100 and an H100 in the source repository.
  Backward dynamic shared memory in KiB (query walk / key walk), by (D, Kbits) for L = 1..4:

| D | Kbits | L = 1 | L = 2 | L = 3 | L = 4 |
|---|---|---|---|---|---|
| 64 | 1 | 30.1 / 38.2 | 30.9 / 39.0 | 31.6 / 39.8 | 32.4 / 40.5 |
| 64 | 2 | 30.9 / 39.0 | 32.4 / 40.5 | 33.9 / 42.0 | 35.4 / 43.5 |
| 64 | 3 | 31.6 / 39.8 | 33.9 / 42.0 | 44.2 / 52.4 | 46.5 / 54.6 |
| 64 | 4 | 32.4 / 40.5 | 43.5 / 51.6 | 58.6 / 62.8 | 73.8 / 73.9 |
| 64 | 5 | 41.2 / 49.4 | 69.2 / 69.4 | 97.2 / 93.2 | 125.2 / 117.2 |
| 128 | 1 | 50.4 / 62.5 | 51.4 / 63.5 | 52.4 / 64.5 | 53.4 / 65.5 |
| 128 | 2 | 51.4 / 63.5 | 53.4 / 65.5 | 55.4 / 67.5 | 57.4 / 69.5 |
| 128 | 3 | 52.4 / 64.5 | 55.4 / 67.5 | 70.5 / 82.6 | 73.5 / 85.6 |
| 128 | 4 | 53.4 / 65.5 | 69.5 / 81.6 | 85.6 / 97.8 | 101.8 / 113.9 |
| 128 | 5 | 66.5 / 78.6 | 95.8 / 107.9 | 133.0 / 137.1 | 170.2 / 166.4 |

So on a 99 KiB GPU training does not run for (D, Kbits, L) = (64, 5, 4), (128, 4, 4) or (128, 5, L ≥ 2); `race_causal_global` raises a ValueError naming the shape.
Inference still runs for (64, 5, 4), (128, 4, 4) and (128, 5, 2); the forward of (128, 5, 3) and (128, 5, 4) does not fit either.
The nanochat shape (D = 128, Kbits = 3, L = 3) needs 82.6 KiB.

## Tests

`python scaling/test_fast_global.py` (exit 0 iff all checks pass) checks the forward and the gradients against `race_causal_global_ref` in fp64, that the kernels' bucket probabilities equal `soft_hash_probs` on the same planes (so the only difference from `RaceCausalFn` is the normalization), the L scale, no-grad calls on the tensor-core forward, `torch.compile` with `fullgraph=True`, determinism, `RaceCausalFast` with M = 2, the shape errors, and a tiny nanochat GPT trained with `race_backend = "global_fast"` against the same model on the reference.
On an L4 (torch 2.11, CUDA 12.8): 136 passed, 0 failed.

## Speed (NVIDIA L4)

Forward + backward of one attention call, median of 3 interleaved rounds, torch 2.11, CUDA 12.8.
The two columns compute different normalizations (above), so these are timings of two different functions on the same inputs, not two implementations of one.
"RaceCausalCuda" is the existing path from fp32 Q, K, V (soft hash in PyTorch, then `race_fused_fwd` and `race_backward`, built for sm_89 with the same flags).

| shape | global fast (this) | RaceCausalCuda | ratio |
|---|---|---|---|
| D = 128, Kbits = 3, L = 3, 6 heads, T = 2048, batch 1 | 0.51 ms | 5.73 ms | 11.3x |
| same, batch 8 | 4.47 ms | 30.2 ms | 6.7x |
| same, batch 32 | 16.9 ms | 121.3 ms | 7.2x |
| D = 64, Kbits = 4, L = 4, B·H = 8, T = 2^14 | 5.56 ms | 47.0 ms | 8.5x |
| same, T = 2^17 | 41.6 ms | 460.1 ms | 11.1x |
| same, T = 2^19 | 173.2 ms | 2992 ms | 17.3x |
| same, T = 2^20 | 344.7 ms | out of memory (24 GB) | - |

Peak memory at D = 64, T = 2^19: 4.2 GB (this) against 13.8 GB.

With global normalization this is normalized causal linear attention with an S-dimensional positive feature map, so a short chunked PyTorch version of the same formula is the natural comparison.
Under `torch.compile` on an H200, a d12 nanochat trains at 448K tok/s on the kernels against 340K on that version, with peak memory of 16.0 against 32.3 GiB; the kernels are also bitwise deterministic and faster at small batch.
Full tables and the method: `benchmarks/l4_causal_backward.md` in the source repository.
