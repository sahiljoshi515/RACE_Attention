// Causal RACE Attention backward, v2a (fp32 CUDA cores): the two walk kernels
// B3a and B3b, the d beta reduce B4, and the host launchers. B1 and B2 are the
// forward's K1 (weighted) and K2 (reverse order) in race_causal_fwd.cu.
// Math and plan: src/causal_v2/BACKWARD_DERIVATION.md (section numbers below
// refer to it).
//
// Per stream, with g_i = dO_i, the forward's inclusive prefix states A_i, B_i
// and the suffix states ZB_j = sum_{i>=j} Phi_Q,i (x) g_i / Den_i,
// ZA_j = sum_{i>=j} Phi_Q,i dDen_i:
//   query side  y_i = B_i g_i, Den_i = Phi_Q,i . A_i, gNum_i = Phi_Q,i . y_i,
//               dDen_i = -gNum_i / Den_i^2, dPhi_Q,i = y_i / Den_i + A_i dDen_i
//   key side    dv_j = ZB_j^T Phi_K,j, dPhi_K,j = ZB_j v_j + ZA_j
//   both        h_t = sum_r phi[r] dphi[r] c_{r,t}, dz_t = beta h_t (1 - u_t^2),
//               dx = sum_{l,t} dz_{l,t} w_{l,t}, d beta += u_t h_t
//
// Kernels (one CTA of 256 threads per (tile, stream), the forward's tiles):
//   B3a query_grad_kernel: starts from the forward's saved exclusive prefix
//       and walks the tile's sub-chunks of C = 32 tokens in order (section
//       7.1). Per sub-chunk:
//         1. stage Q, K, V, dO (bf16)
//         2. Phi_Q, Phi_K (and u, sigmoids of the queries); M = tril(dO V^T)
//         3. Y = dO B^T + M Phi_K and A_inc = A + tril(1) Phi_K
//         4. per row: Den, gNum, 1 / Den, dDen (also to global memory)
//         5. dPhi_Q = Y / Den + A_inc dDen through phi to dL/dz; then
//            B += Phi_K^T V, A += colsum(Phi_K)
//         6. dq = dL/dz W
//   B3b key_grad_kernel: starts from the reverse-scanned suffix totals and
//       walks the sub-chunks in reverse order (section 7.3). Per sub-chunk:
//         1. stage Q, K, V (bf16) and ghat = dO / Den (fp32), dDen
//         2. Phi_Q, Phi_K (and u, sigmoids of the keys); E = tril(ghat V^T + dDen)
//         3. G = tril(Phi_Q Phi_K^T); dPhi_K = V ZB^T + ZA + E^T Phi_Q
//         4. dV = Phi_K ZB + G^T ghat; dPhi_K through phi to dL/dz
//         5. dk = dL/dz W; then ZB += Phi_Q^T ghat, ZA += Phi_Q^T dDen
//   B4 beta_grad_reduce_kernel: one CTA, a fixed order.
//
// Products are register micro-tiles on a 16 x 16 thread grid (thread (ty, tx)
// owns rows ty + 16 a and columns tx + 16 b) with a serial k loop over shared
// memory. Matrices read along a column by 16 lanes have an odd row stride in
// words (state D + 1, Phi S16 + 1, square C + 1, staged bf16 rows (D + 2) / 2),
// so those reads spread over the banks. The feature axis is padded to S16, a
// multiple of 16, with zero features (zero Phi and zero state), which add
// nothing to any sum.
//
// Precision rules are the forward's: bf16 in and out, fp32 everywhere between,
// accurate tanhf / expf, no fast-math, no atomics. Phi is computed with the
// forward K3's operation order, so it matches K3's Phi bitwise. Each output
// row (dq, dk, dv) and each per-token weight is written by exactly one CTA,
// and every sum has a fixed order, so the gradients are bitwise reproducible.
#include "race_causal_bwd.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "race_common.cuh"
#include "race_internal.cuh"
#include "race_causal_internal.cuh"

namespace race {
namespace causal {
namespace {

using detail::bf16;
using detail::kMaxTables;
using detail::kThreads;
using detail::kWarps;

constexpr int kChunk = kBackwardSubChunkTokens;
constexpr int kGridSide = 16;
constexpr int kRowTiles = kChunk / kGridSide;  // rows ty + 16 a of a C-row product
static_assert(kGridSide * kGridSide == kThreads, "the walks assume a 16 x 16 thread grid");
static_assert(kChunk % kGridSide == 0, "C must be a multiple of the thread grid side");

// Which walk a kernel or layout belongs to. The walks keep the hash (u and
// the sigmoids) of their own side for the chain rule: queries in B3a, keys in
// B3b.
enum class Walk { kQuery, kKey };

__host__ __device__ constexpr int round_up4(int n) { return (n + 3) & ~3; }
__host__ __device__ constexpr int round_up16(int n) { return (n + 15) & ~15; }

// Shared-memory regions of one walk kernel, offsets in floats; every region
// starts at a multiple of 4 floats.
//   planes   fp32 [L * P][D]
//   state_b  fp32 [S16][D + 1]     B (B3a) or ZB (B3b)
//   state_a  fp32 [S16]            A or ZA
//   x_v      bf16 [C][D + 2]       staged V
//   rows     B3a: bf16 [C][D + 2]  staged dO
//            B3b: fp32 [C][D + 1]  ghat = dO / Den
//   weights  fp32 [2][C]           1 / Den, then dDen
//   scratch  B3a: staged Q and K (bf16 [C][D + 2] each), then Y and A_inc
//                 (fp32 [C][S16 + 1] each) once Phi exists
//            B3b: staged Q and K, then dPhi_K (fp32 [C][S16 + 1])
//   phi_q, phi_k  fp32 [C][S16 + 1]
//   hash     fp32 [C][L * P][3]    u, sigmoid(2 beta u), sigmoid(-2 beta u)
//   square_a fp32 [C][C + 1]       M (B3a) or E (B3b), [query i][key j]
//   square_b fp32 [C][C + 1]       G (B3b only), [query i][key j]
//   grad_z   fp32 [C][L * P + 1]   dL/dz per (token, table, plane)
struct WalkSmemLayout {
    int planes, state_b, state_a, x_v, rows, weights, scratch, phi_q, phi_k, hash, square_a,
        square_b, grad_z, total;
};

__host__ __device__ constexpr WalkSmemLayout walk_smem_layout(int head_dim, int num_planes,
                                                              int num_tables, Walk walk) {
    const int padded = round_up16(num_tables << num_planes);
    const int phi_floats = round_up4(kChunk * (padded + 1));
    const int x_floats = round_up4(kChunk * (head_dim + 2) / 2);
    const int square_floats = round_up4(kChunk * (kChunk + 1));
    const int plane_count = num_tables * num_planes;
    const int scratch_floats = walk == Walk::kQuery ? 2 * phi_floats : phi_floats;
    WalkSmemLayout layout{};
    int offset = 0;
    layout.planes = offset;
    offset += round_up4(plane_count * head_dim);
    layout.state_b = offset;
    offset += round_up4(padded * (head_dim + 1));
    layout.state_a = offset;
    offset += round_up4(padded);
    layout.x_v = offset;
    offset += x_floats;
    layout.rows = offset;
    offset += walk == Walk::kQuery ? x_floats : round_up4(kChunk * (head_dim + 1));
    layout.weights = offset;
    offset += 2 * kChunk;
    layout.scratch = offset;
    offset += 2 * x_floats > scratch_floats ? 2 * x_floats : scratch_floats;
    layout.phi_q = offset;
    offset += phi_floats;
    layout.phi_k = offset;
    offset += phi_floats;
    layout.hash = offset;
    offset += round_up4(kChunk * 3 * plane_count);
    layout.square_a = offset;
    offset += square_floats;
    layout.square_b = offset;
    offset += walk == Walk::kKey ? square_floats : 0;
    layout.grad_z = offset;
    offset += round_up4(kChunk * (plane_count + 1));
    layout.total = offset;
    return layout;
}

__host__ __device__ constexpr size_t walk_smem_bytes(int head_dim, int num_planes, int num_tables,
                                                     Walk walk) {
    return static_cast<size_t>(walk_smem_layout(head_dim, num_planes, num_tables, walk).total) *
           sizeof(float);
}

template <int D, int P, int L>
struct WalkTraits {
    static constexpr int kHeadDim = D;
    static constexpr int kCorners = 1 << P;
    static constexpr int kSliceFloats = kCorners * (D + 1);
    static constexpr int kFeatures = L * kCorners;
    static constexpr int kPadded = round_up16(kFeatures);
    static constexpr int kFeatureTiles = kPadded / kGridSide;
    static constexpr int kColTiles = D / kGridSide;
    static constexpr int kPlaneCount = L * P;
    static constexpr int kXStride = D + 2;  // bf16 per staged row
    static constexpr int kStateStride = D + 1;
    static constexpr int kGhatStride = D + 1;
    static constexpr int kPhiStride = kPadded + 1;
    static constexpr int kSquareStride = kChunk + 1;
    static constexpr int kHashFloats = 3 * kPlaneCount;  // per token
    static constexpr int kGradZStride = kPlaneCount + 1;
    static constexpr int kVectorsPerRow = D / 8;  // 16-byte vectors per bf16 row
    static constexpr int kLoadIters = kChunk * kVectorsPerRow / kThreads;

    static_assert(D == 64 || D == 128, "head_dim must be 64 or 128");
    static_assert(L >= 1 && L <= kMaxTables, "num_tables must be 1..4");
    static_assert((kChunk * kVectorsPerRow) % kThreads == 0, "loads must split evenly");
    static_assert(2 * kChunk * L <= kThreads, "the Phi step covers every (side, table, token) once");
    static_assert(kChunk * L <= kThreads, "the chain rule covers every (table, token) once");
    static_assert(kPadded <= kThreads, "threads 0..S16-1 own the A update");
};

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float bf16_at(const bf16* base, int index) {
    return __bfloat162float(base[index]);
}

// Issues this thread's 16-byte loads of C rows starting at `src` (rows at or
// past rows_valid read as zero).
template <class T>
__device__ __forceinline__ void load_rows(const bf16* __restrict__ src, int rows_valid,
                                          uint4 (&raw)[T::kLoadIters]) {
#pragma unroll
    for (int it = 0; it < T::kLoadIters; ++it) {
        const int vector = it * kThreads + threadIdx.x;
        const int row = vector / T::kVectorsPerRow;
        const int col = (vector % T::kVectorsPerRow) * 8;
        raw[it] = make_uint4(0u, 0u, 0u, 0u);
        if (row < rows_valid) {
            raw[it] = *reinterpret_cast<const uint4*>(src + static_cast<size_t>(row) * T::kHeadDim + col);
        }
    }
}

// Stores loaded rows into a staged bf16 region (row stride kXStride, which is
// 4-byte aligned only, so the 16 bytes go in as four words).
template <class T>
__device__ __forceinline__ void store_rows(const uint4 (&raw)[T::kLoadIters], bf16* dst) {
#pragma unroll
    for (int it = 0; it < T::kLoadIters; ++it) {
        const int vector = it * kThreads + threadIdx.x;
        const int row = vector / T::kVectorsPerRow;
        const int col = (vector % T::kVectorsPerRow) * 8;
        uint32_t* words = reinterpret_cast<uint32_t*>(dst + row * T::kXStride + col);
        words[0] = raw[it].x;
        words[1] = raw[it].y;
        words[2] = raw[it].z;
        words[3] = raw[it].w;
    }
}

// Copies the exclusive state of this (tile, stream) from a workspace in the
// forward's slice layout into state_b (row s = l * R + r, stride D + 1) and
// state_a, zeroes the padded feature rows, loads the planes, and zeroes the
// padded feature columns of phi_q and phi_k (never written afterwards).
template <int D, int P, int L>
__device__ __forceinline__ void load_walk_state(const float* __restrict__ tile_state,
                                                const float* __restrict__ planes, float* planes_s,
                                                float* state_b, float* state_a, float* phi_q,
                                                float* phi_k) {
    using T = WalkTraits<D, P, L>;
    constexpr int kBucketFloats = T::kCorners * D;
    for (int i = threadIdx.x; i < L * T::kSliceFloats; i += kThreads) {
        const int table = i / T::kSliceFloats;
        const int offset = i - table * T::kSliceFloats;
        if (offset < kBucketFloats) {
            const int row = offset / D;
            const int col = offset - row * D;
            state_b[(table * T::kCorners + row) * T::kStateStride + col] = tile_state[i];
        } else {
            state_a[table * T::kCorners + offset - kBucketFloats] = tile_state[i];
        }
    }
    constexpr int kPadRows = T::kPadded - T::kFeatures;
    if constexpr (kPadRows > 0) {
        for (int i = threadIdx.x; i < kPadRows * D; i += kThreads) {
            state_b[(T::kFeatures + i / D) * T::kStateStride + i % D] = 0.0f;
        }
        if (threadIdx.x < kPadRows) state_a[T::kFeatures + threadIdx.x] = 0.0f;
        for (int i = threadIdx.x; i < kChunk * kPadRows; i += kThreads) {
            const int token = i / kPadRows;
            const int s = T::kFeatures + i % kPadRows;
            phi_q[token * T::kPhiStride + s] = 0.0f;
            phi_k[token * T::kPhiStride + s] = 0.0f;
        }
    }
    for (int i = threadIdx.x; i < L * P * D; i += kThreads) planes_s[i] = planes[i];
}

// Phi of every (side, table, token) of the sub-chunk, one thread each, with
// the forward K3's arithmetic (compute_features in race_causal_fwd.cu), so
// the values are bitwise K3's. Rows at or past rows_valid get Phi = 0 on both
// sides, so they add nothing to any product. The walk's own side also stores
// u and the sigmoid pair per (token, table, plane) for the chain rule.
template <int D, int P, int L, Walk kWalk>
__device__ __forceinline__ void compute_features(const bf16* x_q, const bf16* x_k,
                                                 const float* planes_s, float beta, int rows_valid,
                                                 float* phi_q, float* phi_k, float* hash) {
    using T = WalkTraits<D, P, L>;
    constexpr int kPairsPerSide = kChunk * L;
    const int pair = threadIdx.x;
    if (pair >= 2 * kPairsPerSide) return;  // no barriers in this function
    const bool key_side = pair >= kPairsPerSide;
    const int within_side = key_side ? pair - kPairsPerSide : pair;
    const int table = within_side / kChunk;
    const int token = within_side - table * kChunk;
    const bf16* row = (key_side ? x_k : x_q) + token * T::kXStride;
    const float* table_planes = planes_s + table * P * D;

    float projection[P];
#pragma unroll
    for (int t = 0; t < P; ++t) projection[t] = 0.0f;
#pragma unroll 8
    for (int col = 0; col < D; col += 2) {
        const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + col));
#pragma unroll
        for (int t = 0; t < P; ++t) {
            const float2 w = *reinterpret_cast<const float2*>(table_planes + t * D + col);
            projection[t] = fmaf(x.x, w.x, projection[t]);
            projection[t] = fmaf(x.y, w.y, projection[t]);
        }
    }

    float prob_plus[P];
    float prob_minus[P];
    const bool own_side = key_side == (kWalk == Walk::kKey);
    float* token_hash = hash + token * T::kHashFloats + table * P * 3;
#pragma unroll
    for (int t = 0; t < P; ++t) {
        const float u = tanhf(projection[t]);
        sigmoid_pair(2.0f * beta * u, prob_plus[t], prob_minus[t]);
        if (own_side) {
            token_hash[3 * t] = u;
            token_hash[3 * t + 1] = prob_plus[t];
            token_hash[3 * t + 2] = prob_minus[t];
        }
    }

    const bool keep = token < rows_valid;
    float* dst = (key_side ? phi_k : phi_q) + token * T::kPhiStride + table * T::kCorners;
#pragma unroll
    for (int corner = 0; corner < T::kCorners; ++corner) {
        dst[corner] = keep ? bernoulli_product<P>(prob_plus, prob_minus, corner) : 0.0f;
    }
}

// Chain rule from the corner gradients of the walk's side to dL/dz, one
// thread per (table, token) (BACKWARD_DERIVATION.md section 6):
//   h_t = sum_r phi[r] dphi[r] c_{r,t}   (serial over r)
//   grad_z[token][l * P + t] = beta h_t (1 - u_t^2),   beta_grad += u_t h_t
// grad_phi(token, s) returns dPhi for feature s = l * R + r.
template <int D, int P, int L, typename GradPhiFn>
__device__ __forceinline__ void features_to_grad_z(const float* phi, const float* hash, float beta,
                                                   GradPhiFn&& grad_phi, float* grad_z,
                                                   float& beta_grad) {
    using T = WalkTraits<D, P, L>;
    const int pair = threadIdx.x;
    if (pair >= kChunk * L) return;  // no barriers in this function
    const int table = pair / kChunk;
    const int token = pair - table * kChunk;
    const float* token_hash = hash + token * T::kHashFloats + table * P * 3;
    float prob_plus[P];
    float prob_minus[P];
    float h[P];
#pragma unroll
    for (int t = 0; t < P; ++t) {
        prob_plus[t] = token_hash[3 * t + 1];
        prob_minus[t] = token_hash[3 * t + 2];
        h[t] = 0.0f;
    }
    const float* token_phi = phi + token * T::kPhiStride + table * T::kCorners;
#pragma unroll 4
    for (int r = 0; r < T::kCorners; ++r) {
        const float weighted = token_phi[r] * grad_phi(token, table * T::kCorners + r);
#pragma unroll
        for (int t = 0; t < P; ++t) {
            h[t] = fmaf(weighted, corner_coefficient<P>(prob_plus[t], prob_minus[t], r, t), h[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < P; ++t) {
        const float u = token_hash[3 * t];
        beta_grad = fmaf(u, h[t], beta_grad);
        grad_z[token * T::kGradZStride + table * P + t] = beta * h[t] * fmaf(-u, u, 1.0f);
    }
}

// dx[i][c] = sum_{l,t} grad_z[i][l * P + t] w_{l,t}[c] for the C rows of the
// sub-chunk, rounded to bf16 and stored for rows below rows_valid. The 16
// lanes of a half-warp store 16 consecutive bf16 of one row.
template <int D, int P, int L>
__device__ __forceinline__ void grad_z_to_rows(const float* grad_z, const float* planes_s,
                                               int rows_valid, bf16* __restrict__ out_rows) {
    using T = WalkTraits<D, P, L>;
    const int ty = threadIdx.x / kGridSide;
    const int tx = threadIdx.x % kGridSide;
    float acc[kRowTiles][T::kColTiles];
#pragma unroll
    for (int a = 0; a < kRowTiles; ++a) {
#pragma unroll
        for (int b = 0; b < T::kColTiles; ++b) acc[a][b] = 0.0f;
    }
#pragma unroll 4
    for (int lt = 0; lt < T::kPlaneCount; ++lt) {
        float weight[kRowTiles];
        float plane[T::kColTiles];
#pragma unroll
        for (int a = 0; a < kRowTiles; ++a) weight[a] = grad_z[(ty + kGridSide * a) * T::kGradZStride + lt];
#pragma unroll
        for (int b = 0; b < T::kColTiles; ++b) plane[b] = planes_s[lt * D + tx + kGridSide * b];
#pragma unroll
        for (int a = 0; a < kRowTiles; ++a) {
#pragma unroll
            for (int b = 0; b < T::kColTiles; ++b) acc[a][b] = fmaf(weight[a], plane[b], acc[a][b]);
        }
    }
#pragma unroll
    for (int a = 0; a < kRowTiles; ++a) {
        const int i = ty + kGridSide * a;
        if (i < rows_valid) {
#pragma unroll
            for (int b = 0; b < T::kColTiles; ++b) {
                out_rows[static_cast<size_t>(i) * D + tx + kGridSide * b] = __float2bfloat16_rn(acc[a][b]);
            }
        }
    }
}

// state_b[s][c] += sum_j weight(j, s) * value(j, c) and state_a[s] +=
// sum_j weight(j, s) * mass(j) over the C rows of the sub-chunk: the state
// update of either walk (B += Phi_K^T V, A += colsum(Phi_K) in B3a;
// ZB += Phi_Q^T ghat, ZA += Phi_Q^T dDen in B3b). The partial is formed
// first and then added, one add per element per sub-chunk. B is covered in
// passes of 16 rows, thread (ty, tx) owning row 16 m + ty and columns
// tx + 16 b; threads 0..S16-1 update A.
template <int D, int P, int L, typename WeightFn, typename ValueFn, typename MassFn>
__device__ __forceinline__ void update_walk_state(WeightFn&& weight, ValueFn&& value,
                                                  MassFn&& mass, float* state_b, float* state_a) {
    using T = WalkTraits<D, P, L>;
    const int ty = threadIdx.x / kGridSide;
    const int tx = threadIdx.x % kGridSide;
#pragma unroll 1
    for (int m = 0; m < T::kFeatureTiles; ++m) {
        const int s = kGridSide * m + ty;
        float acc[T::kColTiles];
#pragma unroll
        for (int b = 0; b < T::kColTiles; ++b) acc[b] = 0.0f;
#pragma unroll 4
        for (int j = 0; j < kChunk; ++j) {
            const float w = weight(j, s);
#pragma unroll
            for (int b = 0; b < T::kColTiles; ++b) acc[b] = fmaf(w, value(j, tx + kGridSide * b), acc[b]);
        }
#pragma unroll
        for (int b = 0; b < T::kColTiles; ++b) state_b[s * T::kStateStride + tx + kGridSide * b] += acc[b];
    }
    if (threadIdx.x < T::kPadded) {
        const int s = threadIdx.x;
        float total = 0.0f;
#pragma unroll 8
        for (int j = 0; j < kChunk; ++j) total = fmaf(weight(j, s), mass(j), total);
        state_a[s] += total;
    }
}

// Sums the per-thread beta gradients of a CTA (a butterfly per warp, then the
// warps in order) and writes the CTA's partial. Called by every thread.
__device__ __forceinline__ void write_beta_partial(float beta_grad, float* warp_beta_s,
                                                   float* __restrict__ beta_partial) {
    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const float warp_sum = warp_allreduce_sum(beta_grad);
    if (lane == 0) warp_beta_s[warp] = warp_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) total += warp_beta_s[w];
        *beta_partial = total;
    }
}

// ---------------------------------------------------------------------------
// B3a: query side, forward walk
// ---------------------------------------------------------------------------

// Grid: x = tile, y = stream. prefix_workspace is the forward's workspace
// after K2. beta_partials receives one value per CTA at [bh][tile].
template <int D, int P, int L>
__global__ void __launch_bounds__(kThreads, 1)
    query_grad_kernel(const bf16* __restrict__ grad_out, const bf16* __restrict__ queries,
                      const bf16* __restrict__ keys, const bf16* __restrict__ values,
                      const float* __restrict__ planes, const float* __restrict__ beta_ptr,
                      const float* __restrict__ prefix_workspace, bf16* __restrict__ grad_queries,
                      float2* __restrict__ token_weights, float* __restrict__ beta_partials,
                      int seq_len, int batch_heads, int tile_tokens) {
    using T = WalkTraits<D, P, L>;
    constexpr WalkSmemLayout kLayout = walk_smem_layout(D, P, L, Walk::kQuery);
    extern __shared__ __align__(16) float smem[];
    __shared__ float warp_beta_s[kWarps];
    float* planes_s = smem + kLayout.planes;
    float* state_b = smem + kLayout.state_b;
    float* state_a = smem + kLayout.state_a;
    bf16* x_v = reinterpret_cast<bf16*>(smem + kLayout.x_v);
    bf16* x_g = reinterpret_cast<bf16*>(smem + kLayout.rows);
    float* inv_den = smem + kLayout.weights;
    float* grad_den = inv_den + kChunk;
    bf16* x_q = reinterpret_cast<bf16*>(smem + kLayout.scratch);
    bf16* x_k = x_q + kChunk * T::kXStride;
    float* y = smem + kLayout.scratch;  // aliases x_q, x_k once Phi exists
    float* mass_inc = y + kChunk * T::kPhiStride;
    float* phi_q = smem + kLayout.phi_q;
    float* phi_k = smem + kLayout.phi_k;
    float* hash = smem + kLayout.hash;
    float* grad_value_dot = smem + kLayout.square_a;  // M = tril(dO V^T), [i][j]
    float* grad_z = smem + kLayout.grad_z;

    const int tile = blockIdx.x;
    const int bh = blockIdx.y;
    const int ty = threadIdx.x / kGridSide;
    const int tx = threadIdx.x % kGridSide;
    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const int tile_begin = tile * tile_tokens;
    const int tile_end = min(seq_len, tile_begin + tile_tokens);

    load_walk_state<D, P, L>(
        prefix_workspace + (static_cast<size_t>(tile) * batch_heads + bh) * L * T::kSliceFloats,
        planes, planes_s, state_b, state_a, phi_q, phi_k);
    const float beta = *beta_ptr;
    float beta_grad = 0.0f;
    const size_t stream_offset = static_cast<size_t>(bh) * seq_len * D;

    // Barrier invariant as in the forward K3: each phase reads only what an
    // earlier phase wrote before a barrier in between, and a region is
    // rewritten only after the barrier that follows its last read.
    for (int chunk_begin = tile_begin; chunk_begin < tile_end; chunk_begin += kChunk) {
        const int rows_valid = min(kChunk, tile_end - chunk_begin);
        const size_t chunk_offset = stream_offset + static_cast<size_t>(chunk_begin) * D;

        // 1. Stage Q, K, V, dO.
        {
            uint4 raw[4][T::kLoadIters];
            load_rows<T>(queries + chunk_offset, rows_valid, raw[0]);
            load_rows<T>(keys + chunk_offset, rows_valid, raw[1]);
            load_rows<T>(values + chunk_offset, rows_valid, raw[2]);
            load_rows<T>(grad_out + chunk_offset, rows_valid, raw[3]);
            store_rows<T>(raw[0], x_q);
            store_rows<T>(raw[1], x_k);
            store_rows<T>(raw[2], x_v);
            store_rows<T>(raw[3], x_g);
        }
        __syncthreads();  // staged rows ready (and, first time, the state and planes)

        // 2. Phi and M = tril(dO V^T).
        compute_features<D, P, L, Walk::kQuery>(x_q, x_k, planes_s, beta, rows_valid, phi_q,
                                                 phi_k, hash);
        {
            float acc[kRowTiles][kRowTiles] = {};
#pragma unroll 4
            for (int c = 0; c < D; ++c) {
                float grad[kRowTiles];
                float value[kRowTiles];
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) {
                    grad[a] = bf16_at(x_g, (ty + kGridSide * a) * T::kXStride + c);
                    value[a] = bf16_at(x_v, (tx + kGridSide * a) * T::kXStride + c);
                }
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) {
#pragma unroll
                    for (int b = 0; b < kRowTiles; ++b) acc[a][b] = fmaf(grad[a], value[b], acc[a][b]);
                }
            }
#pragma unroll
            for (int a = 0; a < kRowTiles; ++a) {
                const int i = ty + kGridSide * a;
#pragma unroll
                for (int b = 0; b < kRowTiles; ++b) {
                    const int j = tx + kGridSide * b;
                    grad_value_dot[i * T::kSquareStride + j] = j <= i ? acc[a][b] : 0.0f;
                }
            }
        }
        __syncthreads();  // Phi, hash and M ready; x_q and x_k are dead

        // 3. Y = dO B^T + M Phi_K and A_inc = A + tril(1) Phi_K.
        {
            float acc[kRowTiles][T::kFeatureTiles];
            float mass[kRowTiles][T::kFeatureTiles];
#pragma unroll
            for (int a = 0; a < kRowTiles; ++a) {
#pragma unroll
                for (int b = 0; b < T::kFeatureTiles; ++b) {
                    acc[a][b] = 0.0f;
                    mass[a][b] = state_a[tx + kGridSide * b];
                }
            }
#pragma unroll 2
            for (int c = 0; c < D; ++c) {
                float grad[kRowTiles];
                float carried[T::kFeatureTiles];
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) grad[a] = bf16_at(x_g, (ty + kGridSide * a) * T::kXStride + c);
#pragma unroll
                for (int b = 0; b < T::kFeatureTiles; ++b) {
                    carried[b] = state_b[(tx + kGridSide * b) * T::kStateStride + c];
                }
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) {
#pragma unroll
                    for (int b = 0; b < T::kFeatureTiles; ++b) acc[a][b] = fmaf(grad[a], carried[b], acc[a][b]);
                }
            }
#pragma unroll 2
            for (int j = 0; j < kChunk; ++j) {
                float weight[kRowTiles];
                float key[T::kFeatureTiles];
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) weight[a] = grad_value_dot[(ty + kGridSide * a) * T::kSquareStride + j];
#pragma unroll
                for (int b = 0; b < T::kFeatureTiles; ++b) key[b] = phi_k[j * T::kPhiStride + tx + kGridSide * b];
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) {
                    const bool seen = j <= ty + kGridSide * a;
#pragma unroll
                    for (int b = 0; b < T::kFeatureTiles; ++b) {
                        acc[a][b] = fmaf(weight[a], key[b], acc[a][b]);
                        if (seen) mass[a][b] += key[b];
                    }
                }
            }
#pragma unroll
            for (int a = 0; a < kRowTiles; ++a) {
                const int i = ty + kGridSide * a;
#pragma unroll
                for (int b = 0; b < T::kFeatureTiles; ++b) {
                    y[i * T::kPhiStride + tx + kGridSide * b] = acc[a][b];
                    mass_inc[i * T::kPhiStride + tx + kGridSide * b] = mass[a][b];
                }
            }
        }
        __syncthreads();  // Y and A_inc ready

        // 4. Per row: Den = Phi_Q . A_inc, gNum = Phi_Q . Y (a butterfly per
        // warp, 4 rows per warp), 1 / Den and dDen = -(gNum / Den) / Den.
        // Den = 0 (only after fp32 underflow) gives 0 for both: the forward's
        // output for such a row is 0 and depends on no input.
        for (int i = warp; i < kChunk; i += kWarps) {
            float den = 0.0f;
            float grad_num = 0.0f;
            for (int s = lane; s < T::kPadded; s += kWarpSize) {
                const float query = phi_q[i * T::kPhiStride + s];
                den = fmaf(query, mass_inc[i * T::kPhiStride + s], den);
                grad_num = fmaf(query, y[i * T::kPhiStride + s], grad_num);
            }
            den = warp_allreduce_sum(den);
            grad_num = warp_allreduce_sum(grad_num);
            const float inv = den == 0.0f ? 0.0f : 1.0f / den;
            const float grad_d = -(grad_num * inv) * inv;
            if (lane == 0) {
                inv_den[i] = inv;
                grad_den[i] = grad_d;
                if (i < rows_valid) {
                    token_weights[static_cast<size_t>(bh) * seq_len + chunk_begin + i] =
                        make_float2(inv, grad_d);
                }
            }
        }
        __syncthreads();  // 1 / Den and dDen ready

        // 5. dPhi_Q = Y / Den + A_inc dDen through phi to dL/dz; then the
        // state moves past the sub-chunk (the state was last read in step 3).
        features_to_grad_z<D, P, L>(
            phi_q, hash, beta,
            [&](int i, int s) {
                return fmaf(y[i * T::kPhiStride + s], inv_den[i],
                            mass_inc[i * T::kPhiStride + s] * grad_den[i]);
            },
            grad_z, beta_grad);
        update_walk_state<D, P, L>(
            [&](int j, int s) { return phi_k[j * T::kPhiStride + s]; },
            [&](int j, int c) { return bf16_at(x_v, j * T::kXStride + c); },
            [](int) { return 1.0f; }, state_b, state_a);
        __syncthreads();  // grad_z ready; state updated; staged rows, Y and A_inc free

        // 6. dq. Reads only grad_z and the planes, which the next sub-chunk
        // rewrites only after two more barriers.
        grad_z_to_rows<D, P, L>(grad_z, planes_s, rows_valid, grad_queries + chunk_offset);
    }

    write_beta_partial(beta_grad, warp_beta_s,
                       beta_partials + static_cast<size_t>(bh) * gridDim.x + tile);
}

// ---------------------------------------------------------------------------
// B3b: key side, reverse walk
// ---------------------------------------------------------------------------

// Grid: x = tile, y = stream. suffix_workspace holds, for every tile, the B1
// totals of all later tiles (after the reverse B2 scan). beta_partials
// receives one value per CTA at [bh][tile].
template <int D, int P, int L>
__global__ void __launch_bounds__(kThreads, 1)
    key_grad_kernel(const bf16* __restrict__ grad_out, const bf16* __restrict__ queries,
                    const bf16* __restrict__ keys, const bf16* __restrict__ values,
                    const float* __restrict__ planes, const float* __restrict__ beta_ptr,
                    const float2* __restrict__ token_weights,
                    const float* __restrict__ suffix_workspace, bf16* __restrict__ grad_keys,
                    bf16* __restrict__ grad_values, float* __restrict__ beta_partials,
                    int seq_len, int batch_heads, int tile_tokens) {
    using T = WalkTraits<D, P, L>;
    constexpr WalkSmemLayout kLayout = walk_smem_layout(D, P, L, Walk::kKey);
    extern __shared__ __align__(16) float smem[];
    __shared__ float warp_beta_s[kWarps];
    float* planes_s = smem + kLayout.planes;
    float* state_b = smem + kLayout.state_b;  // ZB
    float* state_a = smem + kLayout.state_a;  // ZA
    bf16* x_v = reinterpret_cast<bf16*>(smem + kLayout.x_v);
    float* ghat = smem + kLayout.rows;
    float* grad_den = smem + kLayout.weights + kChunk;
    bf16* x_q = reinterpret_cast<bf16*>(smem + kLayout.scratch);
    bf16* x_k = x_q + kChunk * T::kXStride;
    float* grad_phi_k = smem + kLayout.scratch;  // aliases x_q, x_k once Phi exists
    float* phi_q = smem + kLayout.phi_q;
    float* phi_k = smem + kLayout.phi_k;
    float* hash = smem + kLayout.hash;
    float* pair_grad = smem + kLayout.square_a;  // E, [i][j]
    float* gram = smem + kLayout.square_b;       // G, [i][j]
    float* grad_z = smem + kLayout.grad_z;

    const int tile = blockIdx.x;
    const int bh = blockIdx.y;
    const int ty = threadIdx.x / kGridSide;
    const int tx = threadIdx.x % kGridSide;
    const int tile_begin = tile * tile_tokens;
    const int tile_end = min(seq_len, tile_begin + tile_tokens);

    load_walk_state<D, P, L>(
        suffix_workspace + (static_cast<size_t>(tile) * batch_heads + bh) * L * T::kSliceFloats,
        planes, planes_s, state_b, state_a, phi_q, phi_k);
    const float beta = *beta_ptr;
    float beta_grad = 0.0f;
    const size_t stream_offset = static_cast<size_t>(bh) * seq_len * D;
    const float2* stream_weights = token_weights + static_cast<size_t>(bh) * seq_len;
    const int last_chunk = tile_begin + ((tile_end - tile_begin - 1) / kChunk) * kChunk;

    for (int chunk_begin = last_chunk; chunk_begin >= tile_begin; chunk_begin -= kChunk) {
        const int rows_valid = min(kChunk, tile_end - chunk_begin);
        const size_t chunk_offset = stream_offset + static_cast<size_t>(chunk_begin) * D;

        // 1. Stage Q, K, V (bf16), ghat = dO / Den (fp32) and dDen; rows past
        // the end get 0.
        {
            uint4 raw[4][T::kLoadIters];
            load_rows<T>(queries + chunk_offset, rows_valid, raw[0]);
            load_rows<T>(keys + chunk_offset, rows_valid, raw[1]);
            load_rows<T>(values + chunk_offset, rows_valid, raw[2]);
            load_rows<T>(grad_out + chunk_offset, rows_valid, raw[3]);
            store_rows<T>(raw[0], x_q);
            store_rows<T>(raw[1], x_k);
            store_rows<T>(raw[2], x_v);
#pragma unroll
            for (int it = 0; it < T::kLoadIters; ++it) {
                const int vector = it * kThreads + threadIdx.x;
                const int row = vector / T::kVectorsPerRow;
                const int col = (vector % T::kVectorsPerRow) * 8;
                const float scale = row < rows_valid ? stream_weights[chunk_begin + row].x : 0.0f;
                const uint32_t words[4] = {raw[3][it].x, raw[3][it].y, raw[3][it].z, raw[3][it].w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    __nv_bfloat162 pair;
                    memcpy(&pair, &words[w], sizeof(pair));
                    const float2 grad = __bfloat1622float2(pair);
                    ghat[row * T::kGhatStride + col + 2 * w] = grad.x * scale;
                    ghat[row * T::kGhatStride + col + 2 * w + 1] = grad.y * scale;
                }
            }
            if (threadIdx.x < kChunk) {
                grad_den[threadIdx.x] =
                    threadIdx.x < rows_valid ? stream_weights[chunk_begin + threadIdx.x].y : 0.0f;
            }
        }
        __syncthreads();  // staged rows, ghat and dDen ready (and, first time, the state)

        // 2. Phi and E = tril(ghat V^T + dDen 1^T): E[i][j] = <ghat_i, vhat_j>.
        compute_features<D, P, L, Walk::kKey>(x_q, x_k, planes_s, beta, rows_valid, phi_q, phi_k,
                                               hash);
        {
            float acc[kRowTiles][kRowTiles] = {};
#pragma unroll 4
            for (int c = 0; c < D; ++c) {
                float grad[kRowTiles];
                float value[kRowTiles];
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) {
                    grad[a] = ghat[(ty + kGridSide * a) * T::kGhatStride + c];
                    value[a] = bf16_at(x_v, (tx + kGridSide * a) * T::kXStride + c);
                }
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) {
#pragma unroll
                    for (int b = 0; b < kRowTiles; ++b) acc[a][b] = fmaf(grad[a], value[b], acc[a][b]);
                }
            }
#pragma unroll
            for (int a = 0; a < kRowTiles; ++a) {
                const int i = ty + kGridSide * a;
#pragma unroll
                for (int b = 0; b < kRowTiles; ++b) {
                    const int j = tx + kGridSide * b;
                    pair_grad[i * T::kSquareStride + j] = j <= i ? acc[a][b] + grad_den[i] : 0.0f;
                }
            }
        }
        __syncthreads();  // Phi, hash and E ready; x_q and x_k are dead

        // 3. G = tril(Phi_Q Phi_K^T) and dPhi_K = V ZB^T + ZA + E^T Phi_Q.
        {
            float acc[kRowTiles][kRowTiles] = {};
#pragma unroll 4
            for (int s = 0; s < T::kPadded; ++s) {
                float query[kRowTiles];
                float key[kRowTiles];
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) {
                    query[a] = phi_q[(ty + kGridSide * a) * T::kPhiStride + s];
                    key[a] = phi_k[(tx + kGridSide * a) * T::kPhiStride + s];
                }
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) {
#pragma unroll
                    for (int b = 0; b < kRowTiles; ++b) acc[a][b] = fmaf(query[a], key[b], acc[a][b]);
                }
            }
#pragma unroll
            for (int a = 0; a < kRowTiles; ++a) {
                const int i = ty + kGridSide * a;
#pragma unroll
                for (int b = 0; b < kRowTiles; ++b) {
                    const int j = tx + kGridSide * b;
                    gram[i * T::kSquareStride + j] = j <= i ? acc[a][b] : 0.0f;
                }
            }
        }
        {
            float acc[kRowTiles][T::kFeatureTiles];
#pragma unroll
            for (int a = 0; a < kRowTiles; ++a) {
#pragma unroll
                for (int b = 0; b < T::kFeatureTiles; ++b) acc[a][b] = state_a[tx + kGridSide * b];
            }
#pragma unroll 2
            for (int c = 0; c < D; ++c) {
                float value[kRowTiles];
                float carried[T::kFeatureTiles];
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) value[a] = bf16_at(x_v, (ty + kGridSide * a) * T::kXStride + c);
#pragma unroll
                for (int b = 0; b < T::kFeatureTiles; ++b) {
                    carried[b] = state_b[(tx + kGridSide * b) * T::kStateStride + c];
                }
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) {
#pragma unroll
                    for (int b = 0; b < T::kFeatureTiles; ++b) acc[a][b] = fmaf(value[a], carried[b], acc[a][b]);
                }
            }
#pragma unroll 2
            for (int i = 0; i < kChunk; ++i) {
                float weight[kRowTiles];
                float query[T::kFeatureTiles];
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) weight[a] = pair_grad[i * T::kSquareStride + ty + kGridSide * a];
#pragma unroll
                for (int b = 0; b < T::kFeatureTiles; ++b) query[b] = phi_q[i * T::kPhiStride + tx + kGridSide * b];
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) {
#pragma unroll
                    for (int b = 0; b < T::kFeatureTiles; ++b) acc[a][b] = fmaf(weight[a], query[b], acc[a][b]);
                }
            }
#pragma unroll
            for (int a = 0; a < kRowTiles; ++a) {
                const int j = ty + kGridSide * a;
#pragma unroll
                for (int b = 0; b < T::kFeatureTiles; ++b) {
                    grad_phi_k[j * T::kPhiStride + tx + kGridSide * b] = acc[a][b];
                }
            }
        }
        __syncthreads();  // G and dPhi_K ready

        // 4. dV = Phi_K ZB + G^T ghat, stored; dPhi_K through phi to dL/dz.
        {
            float acc[kRowTiles][T::kColTiles];
#pragma unroll
            for (int a = 0; a < kRowTiles; ++a) {
#pragma unroll
                for (int b = 0; b < T::kColTiles; ++b) acc[a][b] = 0.0f;
            }
#pragma unroll 2
            for (int s = 0; s < T::kPadded; ++s) {
                float key[kRowTiles];
                float carried[T::kColTiles];
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) key[a] = phi_k[(ty + kGridSide * a) * T::kPhiStride + s];
#pragma unroll
                for (int b = 0; b < T::kColTiles; ++b) carried[b] = state_b[s * T::kStateStride + tx + kGridSide * b];
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) {
#pragma unroll
                    for (int b = 0; b < T::kColTiles; ++b) acc[a][b] = fmaf(key[a], carried[b], acc[a][b]);
                }
            }
#pragma unroll 2
            for (int i = 0; i < kChunk; ++i) {
                float weight[kRowTiles];
                float grad[T::kColTiles];
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) weight[a] = gram[i * T::kSquareStride + ty + kGridSide * a];
#pragma unroll
                for (int b = 0; b < T::kColTiles; ++b) grad[b] = ghat[i * T::kGhatStride + tx + kGridSide * b];
#pragma unroll
                for (int a = 0; a < kRowTiles; ++a) {
#pragma unroll
                    for (int b = 0; b < T::kColTiles; ++b) acc[a][b] = fmaf(weight[a], grad[b], acc[a][b]);
                }
            }
#pragma unroll
            for (int a = 0; a < kRowTiles; ++a) {
                const int j = ty + kGridSide * a;
                if (j < rows_valid) {
#pragma unroll
                    for (int b = 0; b < T::kColTiles; ++b) {
                        grad_values[chunk_offset + static_cast<size_t>(j) * D + tx + kGridSide * b] =
                            __float2bfloat16_rn(acc[a][b]);
                    }
                }
            }
        }
        features_to_grad_z<D, P, L>(
            phi_k, hash, beta, [&](int j, int s) { return grad_phi_k[j * T::kPhiStride + s]; },
            grad_z, beta_grad);
        __syncthreads();  // grad_z ready; ZB, ZA, G, dPhi_K no longer read

        // 5. dk; then the suffix state moves before the sub-chunk.
        grad_z_to_rows<D, P, L>(grad_z, planes_s, rows_valid, grad_keys + chunk_offset);
        update_walk_state<D, P, L>(
            [&](int i, int s) { return phi_q[i * T::kPhiStride + s]; },
            [&](int i, int c) { return ghat[i * T::kGhatStride + c]; },
            [&](int i) { return grad_den[i]; }, state_b, state_a);
        __syncthreads();  // state updated; every staged region is free
    }

    write_beta_partial(beta_grad, warp_beta_s,
                       beta_partials + static_cast<size_t>(bh) * gridDim.x + tile);
}

// ---------------------------------------------------------------------------
// B4: beta gradient reduce
// ---------------------------------------------------------------------------

// One CTA. Thread t sums partials t, t + kThreads, ... serially, then a fixed
// pairwise tree over the threads; the order depends only on `count`. The
// non-causal beta_grad_reduce_kernel.
__global__ void __launch_bounds__(kThreads)
    beta_grad_reduce_kernel(const float* __restrict__ partials, int64_t count,
                            float* __restrict__ grad_beta) {
    __shared__ float sums_s[kThreads];
    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < count; i += kThreads) sum += partials[i];
    sums_s[threadIdx.x] = sum;
    __syncthreads();
#pragma unroll
    for (int width = kThreads / 2; width > 0; width >>= 1) {
        if (threadIdx.x < width) sums_s[threadIdx.x] += sums_s[threadIdx.x + width];
        __syncthreads();
    }
    if (threadIdx.x == 0) *grad_beta = sums_s[0];
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

// Calls fn(integral_constant<D>, integral_constant<P>, integral_constant<L>).
template <typename Fn>
cudaError_t dispatch_walk_shape(const CausalShape& shape, Fn&& fn) {
    return dispatch_shape(shape, [&](auto dim, auto planes_count) {
        switch (shape.num_tables) {
            case 1: return fn(dim, planes_count, std::integral_constant<int, 1>{});
            case 2: return fn(dim, planes_count, std::integral_constant<int, 2>{});
            case 3: return fn(dim, planes_count, std::integral_constant<int, 3>{});
            case 4: return fn(dim, planes_count, std::integral_constant<int, 4>{});
            default: return cudaErrorInvalidValue;
        }
    });
}

size_t round_up4_floats(size_t n) { return (n + 3) & ~static_cast<size_t>(3); }

size_t token_weight_floats(const CausalShape& shape) {
    return 2 * static_cast<size_t>(shape.batch_heads) * shape.seq_len;
}

size_t beta_partial_floats(const CausalShape& shape, int tile_tokens) {
    return 2 * static_cast<size_t>(shape.batch_heads) * num_tiles(shape, tile_tokens);
}

}  // namespace

size_t backward_smem_bytes(const CausalShape& shape) {
    if (!is_supported(shape)) return 0;
    return std::max(
        walk_smem_bytes(shape.head_dim, shape.num_planes, shape.num_tables, Walk::kQuery),
        walk_smem_bytes(shape.head_dim, shape.num_planes, shape.num_tables, Walk::kKey));
}

cudaError_t race_causal_backward_fits(const CausalShape& shape, bool* fits, int* limit_bytes) {
    *fits = false;
    *limit_bytes = 0;
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    err = cudaDeviceGetAttribute(limit_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (err != cudaSuccess) return err;
    const size_t needed = backward_smem_bytes(shape);
    // Each walk kernel also holds kWarps floats of static shared memory.
    *fits = needed > 0 && needed + kWarps * sizeof(float) <= static_cast<size_t>(*limit_bytes);
    return cudaSuccess;
}

bool is_valid_backward_tile_tokens(const CausalShape& shape, int tile_tokens) {
    return is_supported(shape) && tile_tokens > 0 && tile_tokens % kChunk == 0 &&
           tile_tokens <= std::numeric_limits<int>::max() - shape.seq_len;
}

size_t backward_workspace_floats(const CausalShape& shape, int tile_tokens) {
    return round_up4_floats(workspace_floats(shape, tile_tokens)) +
           round_up4_floats(token_weight_floats(shape)) +
           round_up4_floats(beta_partial_floats(shape, tile_tokens));
}

cudaError_t race_causal_query_grad(const bf16* grad_out, const bf16* q, const bf16* k,
                                   const bf16* v, const float* planes, const float* beta,
                                   const float* prefix_workspace, bf16* dq, float2* token_weights,
                                   float* beta_partials, const CausalShape& shape,
                                   int tile_tokens, cudaStream_t stream) {
    if (!is_valid_backward_tile_tokens(shape, tile_tokens)) return cudaErrorInvalidValue;
    const dim3 grid(num_tiles(shape, tile_tokens), shape.batch_heads);
    return dispatch_walk_shape(shape, [&](auto dim, auto planes_count, auto tables) {
        constexpr int D = decltype(dim)::value;
        constexpr int P = decltype(planes_count)::value;
        constexpr int L = decltype(tables)::value;
        auto* kernel = query_grad_kernel<D, P, L>;
        constexpr size_t kSmemBytes = walk_smem_bytes(D, P, L, Walk::kQuery);
        const cudaError_t err = opt_in_shared_memory(kernel, kSmemBytes);
        if (err != cudaSuccess) return err;
        kernel<<<grid, kThreads, kSmemBytes, stream>>>(grad_out, q, k, v, planes, beta,
                                                       prefix_workspace, dq, token_weights,
                                                       beta_partials, shape.seq_len,
                                                       shape.batch_heads, tile_tokens);
        return cudaGetLastError();
    });
}

cudaError_t race_causal_key_grad(const bf16* grad_out, const bf16* q, const bf16* k,
                                 const bf16* v, const float* planes, const float* beta,
                                 const float2* token_weights, const float* suffix_workspace,
                                 bf16* dk, bf16* dv, float* beta_partials,
                                 const CausalShape& shape, int tile_tokens, cudaStream_t stream) {
    if (!is_valid_backward_tile_tokens(shape, tile_tokens)) return cudaErrorInvalidValue;
    const dim3 grid(num_tiles(shape, tile_tokens), shape.batch_heads);
    return dispatch_walk_shape(shape, [&](auto dim, auto planes_count, auto tables) {
        constexpr int D = decltype(dim)::value;
        constexpr int P = decltype(planes_count)::value;
        constexpr int L = decltype(tables)::value;
        auto* kernel = key_grad_kernel<D, P, L>;
        constexpr size_t kSmemBytes = walk_smem_bytes(D, P, L, Walk::kKey);
        const cudaError_t err = opt_in_shared_memory(kernel, kSmemBytes);
        if (err != cudaSuccess) return err;
        kernel<<<grid, kThreads, kSmemBytes, stream>>>(grad_out, q, k, v, planes, beta,
                                                       token_weights, suffix_workspace, dk, dv,
                                                       beta_partials, shape.seq_len,
                                                       shape.batch_heads, tile_tokens);
        return cudaGetLastError();
    });
}

cudaError_t race_causal_beta_grad_reduce(const float* beta_partials, size_t count,
                                         float* grad_beta, cudaStream_t stream) {
    beta_grad_reduce_kernel<<<1, kThreads, 0, stream>>>(beta_partials,
                                                        static_cast<int64_t>(count), grad_beta);
    return cudaGetLastError();
}

cudaError_t race_causal_backward(const bf16* grad_out, const bf16* q, const bf16* k,
                                 const bf16* v, const float* planes, const float* beta,
                                 const float* prefix_workspace, float* workspace, bf16* dq,
                                 bf16* dk, bf16* dv, float* grad_beta, const CausalShape& shape,
                                 int tile_tokens, KeySide key_side, cudaStream_t stream) {
    if (!is_valid_backward_tile_tokens(shape, tile_tokens)) return cudaErrorInvalidValue;
    // Region offsets are multiples of 4 floats, so every region keeps the
    // buffer's 16-byte alignment (token_weights needs 8).
    const size_t tiles_by_streams =
        static_cast<size_t>(shape.batch_heads) * num_tiles(shape, tile_tokens);
    float* suffix_workspace = workspace;
    float2* token_weights =
        reinterpret_cast<float2*>(workspace + round_up4_floats(workspace_floats(shape, tile_tokens)));
    float* query_beta_partials = workspace + round_up4_floats(workspace_floats(shape, tile_tokens)) +
                                 round_up4_floats(token_weight_floats(shape));
    float* key_beta_partials = query_beta_partials + tiles_by_streams;

    cudaError_t err = race_causal_query_grad(grad_out, q, k, v, planes, beta, prefix_workspace, dq,
                                             token_weights, query_beta_partials, shape,
                                             tile_tokens, stream);
    if (err != cudaSuccess || key_side == KeySide::kSkip) return err;
    err = race_causal_weighted_tile_sums(q, grad_out, token_weights, planes, beta,
                                         suffix_workspace, shape, tile_tokens, stream);
    if (err != cudaSuccess) return err;
    err = race_causal_tile_scan(suffix_workspace, nullptr, shape, tile_tokens, stream,
                                ScanOrder::kReverse);
    if (err != cudaSuccess) return err;
    err = race_causal_key_grad(grad_out, q, k, v, planes, beta, token_weights, suffix_workspace,
                               dk, dv, key_beta_partials, shape, tile_tokens, stream);
    if (err != cudaSuccess) return err;
    return race_causal_beta_grad_reduce(query_beta_partials, 2 * tiles_by_streams, grad_beta,
                                        stream);
}

}  // namespace causal
}  // namespace race
