"""Correctness tests: the global-normalization fast kernels (race_causal_fast) vs fp64 references.

Ground truth is race_causal_fast.race_causal_global_ref in fp64 on the same
bf16-rounded Q, K, V the kernels read (autograd through it gives the fp64
gradients); race_causal_global scales V by L before its bf16 cast, so the
kernels read bf16(L * V). Checked:
  * forward out and dQ, dK, dV across D in {64, 128}, several (L, Kbits)
    including the nanochat shape (D = 128, L = 3, Kbits = 3), T from 1 to
    several tiles, B*H > 1;
  * the bridge: the kernels' bucket probabilities equal soft_hash_probs's on
    the same planes, and the kernels' output equals the global normalization
    computed from soft_hash_probs's own probabilities, so the only difference
    from RaceCausalFn is the normalization;
  * the output scale (L by default, scale=1 is the unscaled formula);
  * no-grad calls: they use the tensor-core forward, match the training
    forward, and run for a shape whose backward does not fit the GPU;
  * torch.compile with fullgraph=True (no graph break) for forward + backward;
  * determinism (bitwise), RaceCausalFast with M > 1, the shape errors;
  * a tiny nanochat GPT with race_backend = "global_fast" trains, its
    gradients match the same model on the plain PyTorch reference, and so does
    its early loss curve (run_gpt explains the limits of that comparison).

Tolerances (relerr = max |got - ref| / max |ref|, as in test_kernels.py): the
kernels write bf16, whose rounding alone is up to 2^-9 of each entry, so the
forward uses 2^-8; gradients carry the bf16 rounding of dO, of the inputs'
gradients and fp32 sums of thousands of terms, so they use 2^-7. Measured
worst cases are printed with every check.

Run: python scaling/test_fast_global.py   (needs a CUDA GPU of sm_80 or newer + nvcc).
Exit 0 iff all checks pass.
"""
import math
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from race_common import build_planes_protos, soft_hash_probs                      # noqa: E402
import race_causal_fast                                                           # noqa: E402
from race_causal_fast import (RaceCausalFast, check_supported, load_fast_ext,     # noqa: E402
                              race_causal_global, race_causal_global_ref)

DEV = "cuda"
N_FAIL = 0
N_PASS = 0
LINES = []
FWD_TOL = 2.0 ** -8
GRAD_TOL = 2.0 ** -7
SHAPES = [(64, 4, 4), (128, 3, 3), (64, 2, 2), (128, 2, 3), (64, 3, 1)]   # (D, L, Kbits)


def relerr(a, b):
    return (a.double() - b.double()).abs().max().item() / (b.double().abs().max().item() + 1e-30)


def check(name, ok, detail):
    global N_FAIL, N_PASS
    LINES.append(f"  [{'PASS' if ok else 'FAIL'}] {name:44s} {detail}")
    if ok:
        N_PASS += 1
    else:
        N_FAIL += 1
    return ok


def check_close(name, got, ref, tol, abs_floor=0.0):
    # abs_floor: for references that are exactly 0 in exact arithmetic (dQ and
    # dK at T = 1, where O_0 = v_0 does not depend on q or k), where relerr
    # would divide fp32 cancellation noise by fp64 noise.
    re = relerr(got, ref)
    worst = (got.double() - ref.double()).abs().max().item()
    ok = re <= tol or worst <= abs_floor
    return check(name, ok, f"relerr={re:.2e} (tol {tol:.1e})" + (f" max abs {worst:.1e} (floor {abs_floor:.0e})" if abs_floor else ""))


def make_inputs(B, H, T, D, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    Q, K, V, dO = (torch.randn(B, H, T, D, generator=g, device=DEV).to(torch.bfloat16) for _ in range(4))
    return Q, K, V, dO


def ref_fwd_bwd(Q, K, V, dO, planes_T, protos_T, L, Kbits):
    """fp64 output and dQ, dK, dV of the reference on the values the kernels read (V scaled by L)."""
    VL = (V.float() * L).to(torch.bfloat16)
    q, k, v = (x.double().requires_grad_(True) for x in (Q, K, VL))
    out = race_causal_global_ref(q, k, v, planes_T.double(), protos_T.double(), L, Kbits)
    out.backward(dO.double())
    return out.detach(), q.grad, k.grad, L * v.grad


def fast_fwd_bwd(Q, K, V, dO, planes_T, L, Kbits):
    q, k, v = (x.clone().requires_grad_(True) for x in (Q, K, V))
    out = race_causal_global(q, k, v, planes_T, L, Kbits)
    out.backward(dO)
    return out.detach(), q.grad, k.grad, v.grad


def fits(D, L, Kbits):
    ext = load_fast_ext()
    return ext.fits_on_device(D, Kbits, L, False) and ext.backward_fits_on_device(D, Kbits, L)


def run_case(B, H, T, D, L, Kbits, seed=0):
    LINES.append(f"--- B={B} H={H} T={T} D={D} L={L} Kbits={Kbits} ---")
    if not fits(D, L, Kbits):
        LINES.append("  [SKIP] does not fit this GPU's shared memory")
        return
    planes_T, protos_T = build_planes_protos(D, Kbits, L, 1, device=DEV, seed=seed)
    Q, K, V, dO = make_inputs(B, H, T, D, seed)
    ref = ref_fwd_bwd(Q, K, V, dO, planes_T, protos_T, L, Kbits)
    got = fast_fwd_bwd(Q, K, V, dO, planes_T, L, Kbits)
    check_close("fwd out", got[0], ref[0], FWD_TOL)
    # At T = 1 dQ and dK are exactly 0; the kernels' fp32 terms cancel to
    # about 1e-8 of the dV scale (|dV| ~ 1), so 1e-5 is far below any real gradient.
    floor = 1e-5 if T == 1 else 0.0
    check_close("gradQ", got[1], ref[1], GRAD_TOL, floor)
    check_close("gradK", got[2], ref[2], GRAD_TOL, floor)
    check_close("gradV", got[3], ref[3], GRAD_TOL)
    torch.cuda.empty_cache()


def run_bridge(D, L, Kbits, T=300, seed=5):
    """Same hashing as soft_hash_probs; the difference from RaceCausalFn is the normalization only."""
    LINES.append(f"--- bridge D={D} L={L} Kbits={Kbits} T={T} ---")
    planes_T, protos_T = build_planes_protos(D, Kbits, L, 1, device=DEV, seed=seed)
    Q, K, V, _ = make_inputs(1, 2, T, D, seed)
    probsK, probsQ, V2, N = soft_hash_probs(Q.float(), K.float(), V.float(), planes_T, protos_T, L, Kbits, 1)

    # The kernels' bucket probabilities: with every token in its own stream
    # (T = 1), the final mass state A is exactly that token's probabilities.
    ext = load_fast_ext()
    beta = torch.tensor([1.0 / math.sqrt(D)], device=DEV)
    W = race_causal_fast.planes_to_W(planes_T, L, Kbits)
    keys = K.reshape(1, -1, 1, D).contiguous()
    final_A = ext.forward_debug(keys, keys, keys, W, beta)[3]               # [1, N*T, L, R]
    check_close("kernel probs == soft_hash_probs", final_A.reshape(N, T, -1), probsK, 1e-5)

    # Global normalization computed from soft_hash_probs's own probabilities.
    A = probsK.double().cumsum(1)
    Bp = (probsK.double().unsqueeze(-1) * V2.double().unsqueeze(2)).cumsum(1)
    num = torch.einsum("nts,ntsd->ntd", probsQ.double(), Bp)
    den = torch.einsum("nts,nts->nt", probsQ.double(), A)
    global_from_theirs = (num / den.unsqueeze(-1)).view(1, 2, T, D)
    out = race_causal_global(Q, K, V, planes_T, L, Kbits)
    check_close("kernel out == L * global(soft_hash_probs)", out, L * global_from_theirs, FWD_TOL)
    ref = race_causal_global_ref(Q.double(), K.double(), V.double(), planes_T.double(), protos_T.double(), L, Kbits)
    check_close("reference == global(soft_hash_probs)", ref, global_from_theirs, 1e-5)


def run_determinism(D=128, L=3, Kbits=3, T=2048, seed=9):
    LINES.append(f"--- determinism D={D} L={L} Kbits={Kbits} B=2 H=6 T={T} ---")
    planes_T, _ = build_planes_protos(D, Kbits, L, 1, device=DEV, seed=seed)
    Q, K, V, dO = make_inputs(2, 6, T, D, seed)
    a = fast_fwd_bwd(Q, K, V, dO, planes_T, L, Kbits)
    b = fast_fwd_bwd(Q, K, V, dO, planes_T, L, Kbits)
    same = all(torch.equal(x, y) for x, y in zip(a, b))
    check("fwd + bwd bitwise identical across runs", same, "")


def run_module(D=64, L=2, Kbits=3, T=200):
    LINES.append(f"--- RaceCausalFast D={D} L={L} Kbits={Kbits} T={T}, M = 1 shared and M = 2 not shared ---")
    Q, K, V, dO = make_inputs(2, 3, T, D, 11)
    for M, share in ((1, True), (2, False)):
        m = RaceCausalFast(D, Kbits, L, M, device=DEV, share_planes=share, seed=3)
        q, k, v = (x.float().requires_grad_(True) for x in (Q, K, V))
        out = m(q, k, v)
        out.backward(dO.float())
        q64, k64, v64 = (x.double().requires_grad_(True) for x in (Q, K, V))
        ref = L * race_causal_global_ref(q64, k64, v64, m.planes_T.double(), m.protos_T.double(), L, Kbits, M, share)
        ref.backward(dO.double())
        check(f"M={M} output dtype follows the input", out.dtype == torch.float32, str(out.dtype))
        check_close(f"M={M} module out", out, ref, FWD_TOL)
        check_close(f"M={M} module gradQ", q.grad, q64.grad, GRAD_TOL)
        check_close(f"M={M} module gradK", k.grad, k64.grad, GRAD_TOL)
        check_close(f"M={M} module gradV", v.grad, v64.grad, GRAD_TOL)


def run_scale_and_inference(T=700, seed=21):
    """The L scale, and no-grad calls on the tensor-core forward (v2b) with no backward check."""
    ext = load_fast_ext()
    for D, L, Kbits in ((128, 3, 3), (64, 4, 4)):
        LINES.append(f"--- scale and no-grad D={D} L={L} Kbits={Kbits} B=2 H=3 T={T} ---")
        planes_T, protos_T = build_planes_protos(D, Kbits, L, 1, device=DEV, seed=seed)
        Q, K, V, dO = make_inputs(2, 3, T, D, seed)
        ref = race_causal_global_ref(Q.double(), K.double(), V.double(), planes_T.double(), protos_T.double(), L, Kbits)
        check_close("scale=1 out == unscaled formula", race_causal_global(Q, K, V, planes_T, L, Kbits, scale=1),
                    ref, FWD_TOL)
        train_out = fast_fwd_bwd(Q, K, V, dO, planes_T, L, Kbits)[0]
        with torch.no_grad():
            q, k, v = (x.clone().requires_grad_(True) for x in (Q, K, V))
            out = race_causal_global(q, k, v, planes_T, L, Kbits)
        check("no_grad output has no grad_fn", out.grad_fn is None, "")
        tc = ext.forward(Q, K, (V.float() * L).to(torch.bfloat16), race_causal_fast.planes_to_W(planes_T, L, Kbits),
                         torch.tensor([1.0 / math.sqrt(D)]), tensor_cores=True)
        check("no_grad out == tensor-core forward on L * V", torch.equal(out, tc), "bitwise")
        check_close("no_grad out vs fp64 reference * L", out, L * ref, FWD_TOL)
        check_close("no_grad out vs training forward", out, train_out, FWD_TOL)

    # A shape whose backward does not fit this GPU but whose forward does: inference runs, training raises.
    D, L, Kbits = 64, 4, 5
    if ext.fits_on_device(D, Kbits, L, False) and not ext.backward_fits_on_device(D, Kbits, L):
        LINES.append(f"--- no-grad with a backward that does not fit: D={D} L={L} Kbits={Kbits} ---")
        planes_T, protos_T = build_planes_protos(D, Kbits, L, 1, device=DEV, seed=seed)
        Q, K, V, _ = make_inputs(1, 2, 300, D, seed)
        with torch.no_grad():
            out = race_causal_global(Q, K, V, planes_T, L, Kbits)
        ref = race_causal_global_ref(Q.double(), K.double(), V.double(), planes_T.double(), protos_T.double(), L, Kbits)
        check_close("no_grad out vs fp64 reference * L", out, L * ref, FWD_TOL)
        try:
            race_causal_global(Q.clone().requires_grad_(True), K, V, planes_T, L, Kbits)
            check("training call rejected", False, "no error raised")
        except ValueError as e:
            check("training call rejected", True, str(e)[:60] + "...")
    else:
        LINES.append(f"  [SKIP] no-grad with a backward that does not fit: (64, 5, 4) fits this GPU's backward")


def run_compile(D=128, L=3, Kbits=3, T=512):
    """torch.compile(fullgraph=True) traces the op without a graph break, and matches eager."""
    LINES.append(f"--- torch.compile fullgraph D={D} L={L} Kbits={Kbits} B=2 H=3 T={T} ---")
    m = RaceCausalFast(D, Kbits, L, 1, device=DEV, seed=4)
    Q, K, V, dO = make_inputs(2, 3, T, D, 13)
    results = []
    for fn in (m, torch.compile(m, fullgraph=True)):
        q, k, v = (x.clone().requires_grad_(True) for x in (Q, K, V))
        out = fn(q, k, v)
        out.backward(dO)
        with torch.no_grad():
            out_ng = fn(Q, K, V)
        results.append((out.detach(), q.grad, k.grad, v.grad, out_ng))
    eager, compiled = results
    for name, a, b, tol in zip(("out", "gradQ", "gradK", "gradV", "no_grad out"), compiled, eager,
                               (FWD_TOL, GRAD_TOL, GRAD_TOL, GRAD_TOL, FWD_TOL)):
        check_close(f"compiled {name} vs eager", a, b, tol)
    torch._dynamo.reset()


def run_errors():
    LINES.append("--- unsupported shapes ---")
    for d_k, Kbits, L in ((96, 3, 3), (64, 6, 2), (128, 3, 5)):
        try:
            check_supported(d_k, Kbits, L)
            check(f"D={d_k} Kbits={Kbits} L={L} rejected", False, "no error raised")
        except ValueError as e:
            check(f"D={d_k} Kbits={Kbits} L={L} rejected", True, str(e)[:60] + "...")


def _tiny_gpt(backend, seed):
    from nanochat.gpt import GPT, GPTConfig
    config = GPTConfig(sequence_len=128, vocab_size=256, n_layer=2, n_head=2, n_kv_head=2, n_embd=128,
                       window_pattern="L", race_backend=backend)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=DEV)
    torch.manual_seed(seed)
    model.init_weights()
    return model


def _batch(seed=1):
    g = torch.Generator(device=DEV).manual_seed(seed)
    tokens = torch.randint(0, 256, (8, 129), generator=g, device=DEV)
    return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


def _train(model, steps, lr_scale=1.0):
    """steps of nanochat's own optimizer (Muon + AdamW) on one fixed batch; returns the losses."""
    optimizer = model.setup_optimizer()
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] = group["lr"] * lr_scale
    x, y = _batch()
    losses = []
    for _ in range(steps):
        loss = model(x, y)
        loss.backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)
        losses.append(loss.item())
    return losses


class _UseReference:
    """Swaps race_causal_global for the plain PyTorch formula in fp32 (cast to the model's dtype).

    Like race_causal_global it scales V by L before the bf16 cast, so both see
    the same rounded values: the trained model's q and k gradients react to
    that one rounding by up to 3%, which would hide the comparison.
    """

    def __enter__(self):
        self.original = race_causal_fast.race_causal_global

        def reference(Q, K, V, planes_T, L, Kbits, M=1, share_planes=True, scale=None):
            protos_T = build_planes_protos(Q.shape[-1], Kbits, L, M, device=Q.device)[1]
            V = (V.float() * (L if scale is None else scale)).to(torch.bfloat16)
            return race_causal_global_ref(Q.float(), K.float(), V.float(), planes_T, protos_T, L, Kbits,
                                          M, share_planes).to(Q.dtype)

        race_causal_fast.race_causal_global = reference

    def __exit__(self, *exc):
        race_causal_fast.race_causal_global = self.original


def run_gpt():
    """A tiny nanochat GPT (2 layers, 2 heads of 64, L = 3, Kbits = 3) with race_backend = "global_fast".

    1. With nanochat's optimizer settings the loss on a fixed batch falls.
    2. Gradient check inside the model: after 15 such steps (so c_proj is no
       longer 0 and gradients flow through attention), every attention weight's
       gradient with the kernels matches the gradient with the reference formula
       to 2^-7 in relative norm (bf16 activations; measured up to 2.8e-3).
    3. Loss curves: both backends start from the same weights and batch and the
       first losses agree to the bf16 rounding of the attention output, but
       training a tiny model to memorize one batch magnifies any difference
       step by step. At nanochat's learning rates the curves separate after
       about 8 steps (measured up to 25%, with a one-step spike in one run), so
       that comparison tests the optimizer, not the kernels. With the output
       scaled by L they separate after about 13 steps at 1/4 of the learning
       rates; at 1/8 they agree to about 1e-4 for 20 steps (measured 9e-5) and
       then separate the same way (about 10% by step 40); the check is a 1%
       bound over the first 20 steps, and the 40-step gap is printed.
    """
    LINES.append("--- nanochat GPT, race_backend = global_fast ---")
    chat_dir = os.path.join(os.path.dirname(_HERE), "chat")
    os.environ.setdefault("RACE_SCALING_DIR", _HERE)
    if chat_dir not in sys.path:
        sys.path.insert(0, chat_dir)
    try:
        from nanochat.gpt import GPTConfig, GPT
    except ImportError as e:
        LINES.append(f"  [SKIP] nanochat not importable here: {e}")
        return
    try:
        with torch.device("meta"):
            GPT(GPTConfig(n_embd=192, n_head=2, n_kv_head=2, n_layer=1, race_backend="global_fast"))
        check("GPT with head dim 96 rejected", False, "no error raised")
    except ValueError as e:
        check("GPT with head dim 96 rejected", True, str(e)[:60] + "...")

    model = _tiny_gpt("global_fast", seed=0)
    losses = _train(model, 15)
    more = _train(model, 25)
    losses += more
    LINES.append("  loss (nanochat lr): " + " ".join(f"{x:.3f}" for x in losses[::5] + losses[-1:]))
    check("loss falls (last < 0.5 * first)", losses[-1] < 0.5 * losses[0], f"{losses[0]:.3f} -> {losses[-1]:.3f}")

    model = _tiny_gpt("global_fast", seed=0)
    _train(model, 15)
    x, y = _batch()
    grads = []
    for use_reference in (False, True):
        model.zero_grad(set_to_none=True)
        if use_reference:
            with _UseReference():
                model(x, y).backward()
        else:
            model(x, y).backward()
        grads.append({n: p.grad.float().clone() for n, p in model.named_parameters()
                      if p.grad is not None and ".attn.c_" in n})
    for name in sorted(grads[1]):
        diff = ((grads[0][name] - grads[1][name]).norm() / grads[1][name].norm()).item()
        check(f"trained-model grad {name}", diff <= GRAD_TOL, f"rel norm diff {diff:.2e} (tol {GRAD_TOL:.1e})")

    fast = _train(_tiny_gpt("global_fast", seed=0), 40, lr_scale=0.125)
    with _UseReference():
        ref = _train(_tiny_gpt("global_fast", seed=0), 40, lr_scale=0.125)
    gaps = [abs(a - b) / b for a, b in zip(fast, ref)]
    LINES.append("  loss fast (lr / 8): " + " ".join(f"{x:.3f}" for x in fast[::5] + fast[-1:]))
    LINES.append("  loss ref  (lr / 8): " + " ".join(f"{x:.3f}" for x in ref[::5] + ref[-1:]))
    LINES.append(f"  max relative gap: first 20 steps {max(gaps[:20]):.2e}, all 40 steps {max(gaps):.2e}")
    check("loss curve within 1% of the reference (20 steps)", max(gaps[:20]) <= 0.01, f"{max(gaps[:20]):.2e}")


def main():
    print("torch", torch.__version__, "GPU", torch.cuda.get_device_name(0))
    for D, L, Kbits in SHAPES:
        for T in (1, 17, 300, 2500):
            run_case(2, 3, T, D, L, Kbits, seed=T + D + L)
    run_case(1, 6, 2048, 128, 3, 3, seed=1)        # nanochat: 6 heads of 128, L = 3, Kbits = 3, T = 2048
    run_case(1, 2, 8192, 64, 4, 4, seed=2)         # several tiles
    for D, L, Kbits in ((64, 4, 4), (128, 3, 3)):
        run_bridge(D, L, Kbits)
    run_determinism()
    run_module()
    run_scale_and_inference()
    run_compile()
    run_errors()
    run_gpt()
    print("\n".join(LINES))
    print(f"\n==== {N_PASS} passed, {N_FAIL} failed ====")
    sys.exit(1 if N_FAIL else 0)


if __name__ == "__main__":
    main()
