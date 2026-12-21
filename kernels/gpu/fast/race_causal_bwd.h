// Host launchers for the causal RACE Attention backward, v2a (fp32 CUDA cores).
// Math and the kernel plan: src/causal_v2/BACKWARD_DERIVATION.md.
//
// The backward is the exact VJP of the forward in race_causal_fwd.h (global
// normalization, O_i = (Phi_Q,i . B_i) / (Phi_Q,i . A_i), no eps). It reads
// the forward's workspace after K2 (the exclusive prefix state at each tile
// start, saved by the training forward) and launches, on one stream:
//   B3a race_causal_query_grad   tiles walk their sub-chunks forward from the
//                                saved prefixes: dq and the per-token weights
//                                (1 / Den_i, dDen_i)
//   B1  race_causal_weighted_tile_sums (race_causal_fwd.h) over (q, dO) with
//                                those weights: suffix tile totals
//   B2  race_causal_tile_scan (race_causal_fwd.h, ScanOrder::kReverse)
//   B3b race_causal_key_grad     tiles walk their sub-chunks backward from the
//                                scanned suffixes: dk and dv
//   B4  race_causal_beta_grad_reduce   d beta from the per-CTA partials
// race_causal_backward runs all five (B3a only when no key-side gradient is
// wanted, see KeySide).
//
// Tensor layouts (row-major, contiguous): grad_out, q, k, v, dq, dk, dv are
// [BH, T, D] bf16; planes [L, P, D] fp32; beta and grad_beta one fp32 value
// in device memory; prefix_workspace the forward's [tiles, BH, L, R * (D + 1)]
// fp32 workspace after K2, for tile length tile_tokens.
// Supported: the forward's shapes whose backward shared memory fits the
// device (race_causal_backward_fits), with tile_tokens a positive multiple
// of kBackwardSubChunkTokens (every forward tile length is one).
// Results are bitwise reproducible for a fixed tile length: no atomics, and
// every sum has a fixed order.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

#include "race_causal_fwd.h"

namespace race {
namespace causal {

// Sub-chunk length C of the backward walks (B3a, B3b).
constexpr int kBackwardSubChunkTokens = 32;

// Whether the key side (B1, B2, B3b) runs. kSkip leaves dk, dv and grad_beta
// unwritten; for callers that need only dq.
enum class KeySide { kRun, kSkip };

// Dynamic shared memory of B3a and B3b in bytes, the larger of the two (0 if
// the shape is unsupported).
size_t backward_smem_bytes(const CausalShape& shape);

// Whether B3a and B3b fit the current device's opt-in shared memory.
cudaError_t race_causal_backward_fits(const CausalShape& shape, bool* fits, int* limit_bytes);

bool is_valid_backward_tile_tokens(const CausalShape& shape, int tile_tokens);

// Temporary floats race_causal_backward needs in `workspace`: the suffix
// workspace (workspace_floats), the per-token weights (2 * BH * T) and the
// d beta partials (2 * BH * tiles), each rounded up to a multiple of 4.
size_t backward_workspace_floats(const CausalShape& shape, int tile_tokens);

// B3a. token_weights: [BH, T] float2 (1 / Den_i, dDen_i), written.
// beta_partials: [BH, tiles] floats, written.
cudaError_t race_causal_query_grad(const __nv_bfloat16* grad_out, const __nv_bfloat16* q,
                                   const __nv_bfloat16* k, const __nv_bfloat16* v,
                                   const float* planes, const float* beta,
                                   const float* prefix_workspace, __nv_bfloat16* dq,
                                   float2* token_weights, float* beta_partials,
                                   const CausalShape& shape, int tile_tokens,
                                   cudaStream_t stream);

// B3b. suffix_workspace: the B1 totals after the reverse B2 scan.
// beta_partials: [BH, tiles] floats, written.
cudaError_t race_causal_key_grad(const __nv_bfloat16* grad_out, const __nv_bfloat16* q,
                                 const __nv_bfloat16* k, const __nv_bfloat16* v,
                                 const float* planes, const float* beta,
                                 const float2* token_weights, const float* suffix_workspace,
                                 __nv_bfloat16* dk, __nv_bfloat16* dv, float* beta_partials,
                                 const CausalShape& shape, int tile_tokens, cudaStream_t stream);

// B4: grad_beta = the sum of `count` partials, in a fixed order.
cudaError_t race_causal_beta_grad_reduce(const float* beta_partials, size_t count,
                                         float* grad_beta, cudaStream_t stream);

// All of the above in order. workspace: backward_workspace_floats floats.
cudaError_t race_causal_backward(const __nv_bfloat16* grad_out, const __nv_bfloat16* q,
                                 const __nv_bfloat16* k, const __nv_bfloat16* v,
                                 const float* planes, const float* beta,
                                 const float* prefix_workspace, float* workspace,
                                 __nv_bfloat16* dq, __nv_bfloat16* dk, __nv_bfloat16* dv,
                                 float* grad_beta, const CausalShape& shape, int tile_tokens,
                                 KeySide key_side, cudaStream_t stream);

}  // namespace causal
}  // namespace race
