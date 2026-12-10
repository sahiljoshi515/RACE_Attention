"""JIT loader for the global-normalization causal RACE extension (bf16, fwd + bwd).

Compiles the sources in this directory into one extension for the GPU that is
running (its compute capability, sm_80 or newer) and returns it. The compile
happens on first call and is cached by torch (set TORCH_EXTENSIONS_DIR to
control where). Needs nvcc. Used by scaling/race_causal_fast.py.

torch's rebuild check hashes the listed sources but not the headers they
include, so a hash of the headers is passed as a define: editing a header
rebuilds the extension too.
"""
import hashlib
import os

import torch
from torch.utils.cpp_extension import load

_HERE = os.path.dirname(os.path.abspath(__file__))
_SOURCES = ["torch_binding.cpp", "race_causal_fwd.cu", "race_causal_fwd_tc.cu", "race_causal_bwd.cu"]
_HEADERS = ["race_causal_fwd.h", "race_causal_bwd.h", "race_causal_internal.cuh",
            "race_common.cuh", "race_internal.cuh", "race_fwd.h"]
_ext = {}


def _headers_digest():
    digest = hashlib.sha256()
    for name in _HEADERS:
        with open(os.path.join(_HERE, name), "rb") as f:
            digest.update(f.read())
    return digest.hexdigest()[:16]


def load_fast_ext(verbose=False):
    """Builds (if needed) and imports the extension for the current CUDA device."""
    major, minor = torch.cuda.get_device_capability()
    if major < 8:
        raise RuntimeError(f"the fast RACE kernels need sm_80 or newer (bf16), this GPU is sm_{major}{minor}")
    arch = f"{major}{minor}"
    if arch not in _ext:
        defines = [f"-DRACE_HEADERS_DIGEST={_headers_digest()}", "-DRACE_CAUSAL_PRECISE_CARRY=1"]
        _ext[arch] = load(
            name=f"race_fast_sm{arch}",
            sources=[os.path.join(_HERE, s) for s in _SOURCES],
            extra_cflags=["-O3"] + defines,
            extra_cuda_cflags=["-O3", "-lineinfo", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + defines,
            extra_include_paths=[_HERE],
            verbose=verbose,
        )
    return _ext[arch]


if __name__ == "__main__":
    ext = load_fast_ext(verbose=True)
    print("race_fast built OK:", ext.__file__)
