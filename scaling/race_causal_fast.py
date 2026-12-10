"""Causal RACE with global normalization on the bf16 CUDA kernels in kernels/gpu/fast/.

This is Algorithm 1 of the paper made causal, with one normalization over all
buckets of all tables:

    O_i = sum_s pQ_i[s] * B_i[s] / sum_s pQ_i[s] * A_i[s]
    A_i[s] = sum_{j <= i} pK_j[s],   B_i[s] = sum_{j <= i} pK_j[s] * v_j

with no eps, where pQ, pK are exactly the bucket probabilities of
race_common.soft_hash_probs. RaceCausalCuda / RaceCausalFn compute the
per-bucket form sum_s pQ_i[s] * B_i[s] / (A_i[s] + eps) instead, so the two
are different models: checkpoints trained with one do not run with the other.
The backward kernels compute the exact gradient of the global form above
(kernels/gpu/fast/BACKWARD_DERIVATION.md); test_fast_global.py checks both
passes against race_causal_global_ref, a plain PyTorch version of the formula.

Exposes:
  * race_causal_global(Q, K, V, planes_T, L, Kbits, M, share_planes):
      [B,H,T,D] -> [B,H,T,D], differentiable in Q, K, V; what nanochat calls
      with race_backend = "global_fast".
  * RaceCausalFast: nn.Module with RaceCausalCuda's interface (minus eps).
  * race_causal_global_ref: the plain PyTorch reference (any dtype, fp64 too).

Limits: D in {64, 128}, Kbits <= 5, L <= 4, and the backward must fit the
GPU's shared memory (kernels/gpu/fast/README.md has the table). The kernels
read and write bf16, accumulate in fp32, and are bitwise deterministic.
"""
import math
import os
import sys

import torch
import torch.nn as nn
from torch.autograd import Function
from torch.autograd.function import once_differentiable

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "kernels", "gpu", "fast"))
from race_fast_build import load_fast_ext  # noqa: E402

from race_common import build_planes_protos  # noqa: E402

SUPPORTED_HEAD_DIMS = (64, 128)
MAX_KBITS = 5
MAX_L = 4


def check_supported(d_k, Kbits, L):
    """Raises ValueError for a shape the fast kernels do not implement."""
    problems = []
    if d_k not in SUPPORTED_HEAD_DIMS:
        problems.append(f"head dim {d_k} (supported: {SUPPORTED_HEAD_DIMS})")
    if not 1 <= Kbits <= MAX_KBITS:
        problems.append(f"Kbits = {Kbits} (supported: 1..{MAX_KBITS})")
    if not 1 <= L <= MAX_L:
        problems.append(f"L = {L} (supported: 1..{MAX_L})")
    if problems:
        raise ValueError("the global fast RACE kernels do not support " + ", ".join(problems)
                         + "; use the per-bucket path (RaceCausalFn) for this shape")


def planes_to_W(planes_T, L, Kbits):
    """planes_T [D, L*Kbits] (build_planes_protos, shared) -> W [L, Kbits, D] fp32, the kernels' layout."""
    D = planes_T.shape[0]
    return planes_T.T.reshape(L, Kbits, D).float().contiguous()


class RaceGlobalFn(Function):
    """o = global causal RACE(q, k, v) for bf16 [B,H,T,D] q, k, v; W [L,Kbits,D]; beta 1-element fp32.

    Saves q, k, v, W, beta and the forward's per-tile prefix states (fp32,
    L * 2**Kbits * (D + 1) floats per tile per head). Gradients for q, k, v;
    W and beta are fixed here (the soft hash's temperature 1/sqrt(D)).
    """

    @staticmethod
    def forward(ctx, q, k, v, W, beta):
        ext = load_fast_ext()
        out, workspace, tile_tokens = ext.forward_train(q, k, v, W, beta)
        ctx.save_for_backward(q, k, v, W, beta, workspace)
        ctx.tile_tokens = tile_tokens
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        if not (needs_q or needs_k or needs_v):
            return None, None, None, None, None
        q, k, v, W, beta, workspace = ctx.saved_tensors
        dq, dk, dv, _ = load_fast_ext().backward(
            grad_out.to(q.dtype).contiguous(), q, k, v, W, beta, workspace, ctx.tile_tokens,
            key_side=needs_k or needs_v)
        return (dq if needs_q else None, dk if needs_k else None, dv if needs_v else None, None, None)


def _check_fits(ext, D, Kbits, L, training):
    if not ext.fits_on_device(D, Kbits, L, False):
        raise ValueError(f"the global fast RACE forward for D = {D}, Kbits = {Kbits}, L = {L} "
                         "does not fit this GPU's shared memory")
    if training and not ext.backward_fits_on_device(D, Kbits, L):
        raise ValueError(f"the global fast RACE backward for D = {D}, Kbits = {Kbits}, L = {L} needs "
                         f"{ext.backward_smem_bytes(D, Kbits, L)} bytes of shared memory per block, "
                         "more than this GPU allows (table in kernels/gpu/fast/README.md)")


def race_causal_global(Q, K, V, planes_T, L, Kbits, M=1, share_planes=True):
    """Global-normalization causal RACE on the fast kernels: [B,H,T,D] -> [B,H,T,D] in Q's dtype.

    Hashing is soft_hash_probs's (same planes, corner order and temperature
    1/sqrt(D)). Q, K, V are cast to bf16 for the kernels. M ensembles are
    averaged as RaceCausalCuda does; with shared planes the M ensembles are
    identical, so one is computed.
    """
    B, H, T, D = Q.shape
    check_supported(D, Kbits, L)
    ext = load_fast_ext()
    training = torch.is_grad_enabled() and any(x.requires_grad for x in (Q, K, V))
    _check_fits(ext, D, Kbits, L, training)
    q, k, v = (x.to(torch.bfloat16).contiguous() for x in (Q, K, V))
    beta = torch.tensor([1.0 / math.sqrt(D)], dtype=torch.float32, device=Q.device)
    if share_planes:
        out = RaceGlobalFn.apply(q, k, v, planes_to_W(planes_T, L, Kbits), beta)
    else:
        outs = [RaceGlobalFn.apply(q, k, v, planes_to_W(planes_T[m], L, Kbits), beta) for m in range(M)]
        out = torch.stack([o.float() for o in outs]).mean(0)
    return out.to(Q.dtype)


class RaceCausalFast(nn.Module):
    """Causal RACE over Q, K, V: [B,H,T,D] -> [B,H,T,D], global normalization, fast kernels.

    Same constructor and planes as RaceCausalCuda (no eps: global
    normalization has none). Output dtype = Q's dtype; the kernels run in bf16.
    """

    def __init__(self, d_k, Kbits, L, M, device="cuda", share_planes=True, seed=0):
        super().__init__()
        check_supported(d_k, Kbits, L)
        self.d_k, self.Kbits, self.L, self.M = d_k, Kbits, L, M
        self.share_planes = share_planes
        planes_T, protos_T = build_planes_protos(
            d_k, Kbits, L, M, device=device, share_planes=share_planes, seed=seed
        )
        self.register_buffer("planes_T", planes_T)
        self.register_buffer("protos_T", protos_T)

    def forward(self, Q, K, V):
        return race_causal_global(Q, K, V, self.planes_T, self.L, self.Kbits, self.M, self.share_planes)


# --- plain PyTorch reference (any dtype, CPU or GPU) ---

def soft_hash_ref(X, planes_T, protos_T, L, Kbits):
    """soft_hash_probs's bucket probabilities in X's dtype: [B,H,T,D] -> [B,H,T,L*R]."""
    B, H, T, D = X.shape
    proj = (X @ planes_T.to(X.dtype)).view(B, H, T, L, Kbits)
    logits = (proj.tanh() / math.sqrt(D)) @ protos_T.to(X.dtype)
    return torch.softmax(logits, dim=-1).reshape(B, H, T, -1)


def race_causal_global_ref(Q, K, V, planes_T, protos_T, L, Kbits, M=1, share_planes=True):
    """Global-normalization causal RACE from the prefix sums, differentiable, O(T*S*D) memory."""
    if not share_planes:
        return torch.stack([race_causal_global_ref(Q, K, V, planes_T[m], protos_T, L, Kbits)
                            for m in range(M)]).mean(0)
    pQ = soft_hash_ref(Q, planes_T, protos_T, L, Kbits)
    pK = soft_hash_ref(K, planes_T, protos_T, L, Kbits)
    A = pK.cumsum(dim=2)                                              # [B,H,T,S]
    Bp = (pK.unsqueeze(-1) * V.unsqueeze(-2)).cumsum(dim=2)           # [B,H,T,S,D]
    num = torch.einsum("bhts,bhtsd->bhtd", pQ, Bp)
    den = torch.einsum("bhts,bhts->bht", pQ, A)
    return num / den.unsqueeze(-1)
