"""Native C++ PyTorch extension builder for BasisShieldLoRA v2 hot-path.

Compiles Cayley transform Q_t = (I - S_t)(I + S_t)^{-1} and the shielded
forward projection into a native C++ extension, with automatic fallback to
pure PyTorch if a C++ compiler or build toolchain is unavailable.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import ModuleType
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_CPP_SOURCE = r"""
#include <torch/extension.h>

// Fast Cayley transform for small rank r: Q = (I - S) * (I + S)^{-1}
torch::Tensor cayley_orthogonal(torch::Tensor S) {
    auto r = S.size(0);
    auto I = torch::eye(r, S.options());
    auto lhs = I - S;
    auto rhs = I + S;
    // Solve rhs^T Q^T = lhs^T  => Q = (solve(rhs.T, lhs.T)).T
    return torch::linalg_solve(rhs.t(), lhs.t(), /*left=*/true).t();
}

// Shielded LoRA projection in permuted space (without applying P2^T)
torch::Tensor shielded_lora_perm_forward(
    torch::Tensor x_lora,
    torch::Tensor perm1,
    torch::Tensor signs1,
    torch::Tensor A_prime,
    torch::Tensor Q_in,
    torch::Tensor Q_out,
    torch::Tensor B_prime,
    double scaling
) {
    auto x_perm = x_lora.index_select(-1, perm1) * signs1;
    auto h0 = torch::matmul(x_perm, A_prime);
    auto h_dyn = torch::matmul(h0, Q_in);
    auto h_unmasked = torch::matmul(h_dyn, Q_out.t());
    return torch::matmul(h_unmasked, B_prime) * scaling;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("cayley_orthogonal", &cayley_orthogonal, "Cayley orthogonal transform O(r)");
    m.def("shielded_lora_perm_forward", &shielded_lora_perm_forward, "Shielded LoRA perm forward");
}
"""

_CACHED_EXT: Optional[ModuleType] = None
_BUILD_ATTEMPTED: bool = False


def load_native_extension(force_rebuild: bool = False) -> Optional[ModuleType]:
    """Compile (once) and load the native C++ extension, or return None on fallback."""
    global _CACHED_EXT, _BUILD_ATTEMPTED
    if _CACHED_EXT is not None and not force_rebuild:
        return _CACHED_EXT
    if _BUILD_ATTEMPTED and not force_rebuild:
        return None

    _BUILD_ATTEMPTED = True
    try:
        from torch.utils.cpp_extension import load_inline

        build_dir = Path(__file__).resolve().parent / "_cpp_build"
        build_dir.mkdir(parents=True, exist_ok=True)
        ext = load_inline(
            name="basis_shield_v2_cpp",
            cpp_sources=[_CPP_SOURCE],
            functions=None,
            extra_cflags=["-O3"],
            build_directory=str(build_dir),
            verbose=False,
        )
        _CACHED_EXT = ext
        return ext
    except Exception as exc:  # pragma: no cover - fallback path
        logger.warning("Native C++ extension unavailable, using PyTorch fallback: %s", exc)
        _CACHED_EXT = None
        return None


if __name__ == "__main__":
    mod = load_native_extension(force_rebuild=True)
    if mod is not None:
        s = torch.randn(8, 8)
        s = s - s.T
        q = mod.cayley_orthogonal(s)
        err = torch.norm(q @ q.T - torch.eye(8)).item()
        print(f"Native C++ extension built successfully! Cayley orthogonality err={err:.2e}")
    else:
        print("C++ compiler unavailable; PyTorch fallback active.")
