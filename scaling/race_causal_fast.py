"""Causal RACE with global normalization on the bf16 CUDA kernels in kernels/gpu/fast/.

This is Algorithm 1 of the paper made causal, with one normalization over all
buckets of all tables:

    O_i = sum_s pQ_i[s] * B_i[s] / sum_s pQ_i[s] * A_i[s]
    A_i[s] = sum_{j <= i} pK_j[s],   B_i[s] = sum_{j <= i} pK_j[s] * v_j

with no eps, where pQ, pK are exactly the bucket probabilities of
race_common.soft_hash_probs. RaceCausalCuda / RaceCausalFn compute the
per-bucket form sum_s pQ_i[s] * B_i[s] / (A_i[s] + eps) instead. Each table's
probabilities sum to 1, so that output is about L times the global one, and
race_causal_global multiplies by L by default (scale=1 turns it off). With the
factor, checkpoints trained on the per-bucket path run here at a small loss
cost (+0.2% val loss measured on the released d24).
The backward kernels compute the exact gradient of the global form above
(kernels/gpu/fast/BACKWARD_DERIVATION.md); test_fast_global.py checks both
passes against race_causal_global_ref, a plain PyTorch version of the formula.

Exposes:
  * race_causal_global(Q, K, V, planes_T, L, Kbits, M, share_planes, scale):
      [B,H,T,D] -> [B,H,T,D], differentiable in Q, K, V; what nanochat calls
      with race_backend = "global_fast". torch.compile keeps it in the graph.
  * RaceCausalFast: nn.Module with RaceCausalCuda's interface (minus eps, plus scale).
  * race_causal_global_ref: the plain PyTorch reference (any dtype, fp64 too).

Limits: D in {64, 128}, Kbits <= 5, L <= 4, and for training the backward must
fit the GPU's shared memory (kernels/gpu/fast/README.md has the table). The kernels
read and write bf16, accumulate in fp32, and are bitwise deterministic.
"""
import functools
import math
import os
import sys

import torch
import torch.nn as nn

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


# The kernels are registered as torch.library custom ops, so torch.compile
# keeps them in the graph (a pybind call is a graph break). The op bodies run
# eagerly; the shared-memory checks inside them are cached per shape and device.

@functools.lru_cache(maxsize=None)
def _fits(device_index, D, Kbits, L, training):
    """Which forward variant to use (True = tensor cores, v2b); raises if the shape does not fit."""
    ext = load_fast_ext()
    if training:
        if not ext.fits_on_device(D, Kbits, L, False):
            raise ValueError(f"the global fast RACE forward for D = {D}, Kbits = {Kbits}, L = {L} "
                             "does not fit this GPU's shared memory")
        if not ext.backward_fits_on_device(D, Kbits, L):
            raise ValueError(f"the global fast RACE backward for D = {D}, Kbits = {Kbits}, L = {L} needs "
                             f"{ext.backward_smem_bytes(D, Kbits, L)} bytes of shared memory per block, "
                             "more than this GPU allows (table in kernels/gpu/fast/README.md)")
        return False
    if ext.fits_on_device(D, Kbits, L, True):
        return True
    if ext.fits_on_device(D, Kbits, L, False):
        return False
    raise ValueError(f"the global fast RACE forward for D = {D}, Kbits = {Kbits}, L = {L} "
                     "does not fit this GPU's shared memory")


@functools.lru_cache(maxsize=None)
def _tile_tokens(device_index, BH, T, D, Kbits, L):
    """The tile length forward_train picks automatically for v2a (it depends on the GPU's SM count)."""
    if BH == 0 or T == 0:
        return 0
    with torch.cuda.device(device_index):
        return load_fast_ext().select_tile_tokens(BH, T, D, Kbits, L, False)


def _check(q, W, training):
    with torch.cuda.device(q.device):
        return _fits(q.device.index, q.shape[3], W.shape[1], W.shape[0], training)


@torch.library.custom_op("race_fast::forward", mutates_args=(), device_types="cuda")
def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: torch.Tensor, beta: float) -> torch.Tensor:
    """Inference forward: the tensor-core forward (v2b) when it fits, else v2a; no backward check."""
    tensor_cores = _check(q, W, training=False)
    return load_fast_ext().forward(q, k, v, W, torch.tensor([beta]), tensor_cores=tensor_cores)


@_forward.register_fake
def _(q, k, v, W, beta):
    return torch.empty_like(q)


@torch.library.custom_op("race_fast::forward_train", mutates_args=(), device_types="cuda")
def _forward_train(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: torch.Tensor,
                   beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Training forward (v2a): o and the per-tile prefix states the backward reads."""
    _check(q, W, training=True)
    out, workspace, tile = load_fast_ext().forward_train(q, k, v, W, torch.tensor([beta]))
    # The backward op recomputes the tile length; it must be the one this forward used.
    B, H, T, D = q.shape
    expected = _tile_tokens(q.device.index, B * H, T, D, W.shape[1], W.shape[0])
    if tile != expected:
        raise RuntimeError(f"forward_train used tile length {tile}, select_tile_tokens gives {expected}")
    return out, workspace


@_forward_train.register_fake
def _(q, k, v, W, beta):
    # Workspace: [tiles, B * H, L, 2**Kbits * (D + 1)] fp32, flat (workspace_floats in race_causal_fwd.cu).
    B, H, T, D = (int(x) for x in q.shape)
    L, Kbits = int(W.shape[0]), int(W.shape[1])
    tile = _tile_tokens(q.device.index, B * H, T, D, Kbits, L)
    n = -(-T // tile) * B * H * L * (2 ** Kbits) * (D + 1) if tile else 0
    return torch.empty_like(q), q.new_empty((n,), dtype=torch.float32)


@torch.library.custom_op("race_fast::backward", mutates_args=(), device_types="cuda")
def _backward_op(grad_out: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: torch.Tensor,
                 workspace: torch.Tensor, beta: float,
                 key_side: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """dq, dk, dv (dk, dv empty when key_side is False). The tile length is forward_train's automatic one."""
    B, H, T, D = q.shape
    tile = _tile_tokens(q.device.index, B * H, T, D, W.shape[1], W.shape[0])
    dq, dk, dv, _ = load_fast_ext().backward(grad_out, q, k, v, W, torch.tensor([beta]), workspace, tile,
                                             key_side=key_side)
    if not key_side:
        dk, dv = q.new_empty(0), q.new_empty(0)
    return dq, dk, dv


@_backward_op.register_fake
def _(grad_out, q, k, v, W, workspace, beta, key_side):
    if key_side:
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    return torch.empty_like(q), q.new_empty(0), q.new_empty(0)


def _setup_context(ctx, inputs, output):
    q, k, v, W, beta = inputs
    ctx.save_for_backward(q, k, v, W, output[1])
    ctx.beta = beta
    ctx.mark_non_differentiable(output[1])


def _backward(ctx, grad_out, _grad_workspace):
    # W and beta are fixed (the soft hash's temperature 1/sqrt(D)); gradients for q, k, v only.
    needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
    if not (needs_q or needs_k or needs_v):
        return None, None, None, None, None
    q, k, v, W, workspace = ctx.saved_tensors
    dq, dk, dv = _backward_op(grad_out.to(q.dtype).contiguous(), q, k, v, W, workspace, ctx.beta,
                              needs_k or needs_v)
    return (dq if needs_q else None, dk if needs_k else None, dv if needs_v else None, None, None)


_forward_train.register_autograd(_backward, setup_context=_setup_context)


def race_causal_global(Q, K, V, planes_T, L, Kbits, M=1, share_planes=True, scale=None):
    """Global-normalization causal RACE on the fast kernels: [B,H,T,D] -> [B,H,T,D] in Q's dtype.

    Hashing is soft_hash_probs's (same planes, corner order and temperature
    1/sqrt(D)). Q, K, V are cast to bf16 for the kernels. M ensembles are
    averaged as RaceCausalCuda does; with shared planes the M ensembles are
    identical, so one is computed.

    The output is multiplied by scale, L by default. Each table's bucket
    probabilities sum to 1, so the per-bucket output of RaceCausalFn is about L
    times the global one; with the factor, training tracks the per-bucket path
    and its checkpoints run here (measured +0.2% val loss on the released d24).
    scale=1 gives the formula above unscaled.

    With gradients needed for Q, K or V this runs the training forward, which
    saves state for the backward and needs the backward to fit the GPU. Otherwise
    (no_grad, inference_mode, or no input requiring grad) it runs the forward
    alone, on tensor cores when the shape fits.
    """
    B, H, T, D = Q.shape
    check_supported(D, Kbits, L)
    if scale is None:
        scale = L
    training = torch.is_grad_enabled() and any(x.requires_grad for x in (Q, K, V))
    # The output is linear in V, so V is scaled rather than the bf16 output, which
    # would round a second time. A bf16 V is multiplied in fp32 and rounded once,
    # so no fp32 copy of V is made.
    if scale != 1:
        V = V * scale
    q, k, v = (x.to(torch.bfloat16).contiguous() for x in (Q, K, V))
    beta = 1.0 / math.sqrt(D)

    def one(W):
        if training:
            return _forward_train(q, k, v, W, beta)[0]
        return _forward(q, k, v, W, beta)

    if share_planes:
        out = one(planes_to_W(planes_T, L, Kbits))
    else:
        out = torch.stack([one(planes_to_W(planes_T[m], L, Kbits)).float() for m in range(M)]).mean(0)
    return out.to(Q.dtype)


class RaceCausalFast(nn.Module):
    """Causal RACE over Q, K, V: [B,H,T,D] -> [B,H,T,D], global normalization, fast kernels.

    Same constructor and planes as RaceCausalCuda (no eps: global
    normalization has none). Output dtype = Q's dtype; the kernels run in bf16.
    scale multiplies the output, L by default (see race_causal_global).
    """

    def __init__(self, d_k, Kbits, L, M, device="cuda", share_planes=True, seed=0, scale=None):
        super().__init__()
        check_supported(d_k, Kbits, L)
        self.d_k, self.Kbits, self.L, self.M = d_k, Kbits, L, M
        self.share_planes = share_planes
        self.scale = scale
        planes_T, protos_T = build_planes_protos(
            d_k, Kbits, L, M, device=device, share_planes=share_planes, seed=seed
        )
        self.register_buffer("planes_T", planes_T)
        self.register_buffer("protos_T", protos_T)

    def forward(self, Q, K, V):
        return race_causal_global(Q, K, V, self.planes_T, self.L, self.Kbits, self.M, self.share_planes,
                                  self.scale)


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
