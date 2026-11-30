"""BasisShieldLoRA v2: Weight-bound hash chain, Cayley O(r), and ShieldedRMSNorm."""

from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from experiments.v2_hash_chain.build_ext import load_native_extension


def _hmac_bytes(master_key: bytes, data: bytes) -> bytes:
    return hmac.new(master_key, data, hashlib.sha256).digest()


def _hmac_seed(master_key: bytes, layer_id: str, purpose: str) -> int:
    digest = _hmac_bytes(master_key, f"{layer_id}:{purpose}".encode("utf-8"))
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def cayley_orthogonal(skew: Tensor) -> Tensor:
    """Compute Q = (I - S)(I + S)^{-1} in O(r) for skew-symmetric S = M - M^T."""
    ext = load_native_extension()
    if ext is not None and skew.device.type == "cpu":
        return ext.cayley_orthogonal(skew)
    r = skew.shape[0]
    eye = torch.eye(r, device=skew.device, dtype=skew.dtype)
    # Solve (I + S)^T Q^T = (I - S)^T  => Q = solve((I+S)^T, (I-S)^T)^T
    return torch.linalg.solve((eye + skew).T, (eye - skew).T).T


def _sample_cayley_matrix(
    rank: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn((rank, rank), generator=gen, dtype=torch.float64) * 0.5
    skew = mat - mat.T
    eye = torch.eye(rank, dtype=torch.float64)
    q = torch.linalg.solve((eye + skew).T, (eye - skew).T).T
    return q.to(device=device, dtype=dtype)


def _sample_signed_permutation(
    dim: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Tensor, Tensor, Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(dim, generator=gen, dtype=torch.long)
    inv_perm = torch.argsort(perm)
    signs_bits = torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int64)
    signs = (signs_bits * 2 - 1).to(dtype=dtype)
    return perm.to(device), inv_perm.to(device), signs.to(device)


def compute_weight_digest(
    weight: Tensor,
    probe_v: Tensor,
    eps: float = 1e-3,
) -> bytes:
    """Compute quantized projection digest s_l = round((W_base @ v_l) / eps)."""
    with torch.no_grad():
        proj = weight.detach().float() @ probe_v.to(
            device=weight.device, dtype=torch.float32
        )
        quantized = torch.round(proj / eps).to(torch.int64)
        return hashlib.sha256(quantized.cpu().numpy().tobytes()).digest()


def compute_adapter_hash(A_prime: Tensor, B_prime: Tensor) -> bytes:
    """Compute compact SHA-256 fingerprint of obfuscated adapter tensors."""
    with torch.no_grad():
        h = hashlib.sha256()
        h.update(A_prime.detach().float().cpu().numpy().tobytes())
        h.update(B_prime.detach().float().cpu().numpy().tobytes())
        return h.digest()


@dataclass
class BasisShieldV2Key:
    """Key material and precomputed GPU Cayley pool for BasisShieldLoRA v2."""

    master_key: bytes
    layer_id: str
    in_features: int
    out_features: int
    rank: int
    perm1: Tensor
    signs1: Tensor
    perm2: Tensor
    inv_perm2: Tensor
    signs2: Tensor
    Q0: Tensor
    probe_v: Tensor
    q_pool: Tensor  # (pool_size, rank, rank)
    out_sign_pool: Tensor  # (pool_size, out_features) in {-1, +1}
    expected_weight_digest: Optional[bytes] = None
    pool_size: int = 256

    @classmethod
    def from_secret(
        cls,
        secret: Union[str, bytes],
        layer_id: str,
        in_features: int,
        out_features: int,
        rank: int,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
        pool_size: int = 256,
    ) -> "BasisShieldV2Key":
        master_key = secret.encode("utf-8") if isinstance(secret, str) else secret
        dev = torch.device(device)

        perm1, _, signs1 = _sample_signed_permutation(
            in_features, _hmac_seed(master_key, layer_id, "P1"), dev, dtype
        )
        perm2, inv_perm2, signs2 = _sample_signed_permutation(
            out_features, _hmac_seed(master_key, layer_id, "P2"), dev, dtype
        )
        q0 = _sample_cayley_matrix(
            rank, _hmac_seed(master_key, layer_id, "Q0"), dev, dtype
        )

        # Probe vector v_l in R^{d_in}
        gen_v = torch.Generator(device="cpu").manual_seed(
            _hmac_seed(master_key, layer_id, "probe_v")
        )
        probe_v = torch.randn(in_features, generator=gen_v, dtype=torch.float32)
        probe_v = (probe_v / (probe_v.norm() + 1e-8)).to(dev)

        # Precompute Cayley orthogonal pool on GPU/target device
        q_list = [
            _sample_cayley_matrix(
                rank, _hmac_seed(master_key, layer_id, f"QtPool:{i}"), dev, dtype
            )
            for i in range(pool_size)
        ]
        q_pool = torch.stack(q_list, dim=0)

        # Precompute output sign masks for hash-bound auto-break
        gen_s = torch.Generator(device="cpu").manual_seed(
            _hmac_seed(master_key, layer_id, "OutSignPool")
        )
        bits = torch.randint(0, 2, (pool_size, out_features), generator=gen_s)
        out_sign_pool = (bits * 2 - 1).to(device=dev, dtype=dtype)

        return cls(
            master_key=master_key,
            layer_id=layer_id,
            in_features=in_features,
            out_features=out_features,
            rank=rank,
            perm1=perm1,
            signs1=signs1,
            perm2=perm2,
            inv_perm2=inv_perm2,
            signs2=signs2,
            Q0=q0,
            probe_v=probe_v,
            q_pool=q_pool,
            out_sign_pool=out_sign_pool,
            expected_weight_digest=None,
            pool_size=pool_size,
        )

    def derive_chain_index(
        self,
        weight_digest: bytes,
        prev_adapter_hash: bytes,
        token_seed: int,
    ) -> int:
        payload = weight_digest + prev_adapter_hash + token_seed.to_bytes(8, "big", signed=False)
        h = _hmac_bytes(self.master_key, payload)
        return int.from_bytes(h[:4], "big") % self.pool_size

    def to(
        self,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "BasisShieldV2Key":
        dev = torch.device(device) if device is not None else self.Q0.device
        dt = dtype if dtype is not None else self.Q0.dtype
        return BasisShieldV2Key(
            master_key=self.master_key,
            layer_id=self.layer_id,
            in_features=self.in_features,
            out_features=self.out_features,
            rank=self.rank,
            perm1=self.perm1.to(dev),
            signs1=self.signs1.to(device=dev, dtype=dt),
            perm2=self.perm2.to(dev),
            inv_perm2=self.inv_perm2.to(dev),
            signs2=self.signs2.to(device=dev, dtype=dt),
            Q0=self.Q0.to(device=dev, dtype=dt),
            probe_v=self.probe_v.to(device=dev, dtype=torch.float32),
            q_pool=self.q_pool.to(device=dev, dtype=dt),
            out_sign_pool=self.out_sign_pool.to(device=dev, dtype=dt),
            expected_weight_digest=self.expected_weight_digest,
            pool_size=self.pool_size,
        )


class ShieldedRMSNorm(nn.Module):
    """Fused RMSNorm operating directly in the P2-permuted basis.

    Eliminates plain-basis intermediate tensors before the non-linearity,
    closing the linear Oracle Limit attack vector.
    """

    def __init__(
        self,
        base_norm: nn.Module,
        perm2: Tensor,
        inv_perm2: Tensor,
        signs2: Tensor,
    ) -> None:
        super().__init__()
        self.eps = getattr(base_norm, "variance_epsilon", getattr(base_norm, "eps", 1e-6))
        with torch.no_grad():
            gamma_perm = base_norm.weight.detach()[perm2] * signs2.to(base_norm.weight.dtype)
        self.gamma_perm = nn.Parameter(gamma_perm, requires_grad=False)
        self.register_buffer("inv_perm2", inv_perm2, persistent=False)

    def forward(self, x_perm: Tensor) -> Tensor:
        input_dtype = x_perm.dtype
        x_f32 = x_perm.to(torch.float32)
        variance = x_f32.pow(2).mean(-1, keepdim=True)
        normed_perm = (x_f32 * torch.rsqrt(variance + self.eps)).to(input_dtype) * self.gamma_perm
        # Unpermute only AFTER the non-linear RMSNorm
        return normed_perm[..., self.inv_perm2]


class BasisShieldLoRAV2(nn.Module):
    """BasisShieldLoRA v2 with weight-bound hash chain and Cayley O(r) masking."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int,
        lora_alpha: float = 16.0,
        key: Optional[BasisShieldV2Key] = None,
        lora_dtype: torch.dtype = torch.float32,
        fuse_p2_externally: bool = False,
        eps_digest: float = 1e-3,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / rank
        self.fuse_p2_externally = fuse_p2_externally
        self.eps_digest = eps_digest

        self._shield_key: Optional[BasisShieldV2Key] = key
        self._prev_layer_ref: Optional["BasisShieldLoRAV2"] = None
        self._step_counter: int = 0

        # Compute initial live digest strictly from actual base_linear.weight values
        # so substituting the weight file on disk before startup also breaks H_{l,t}.
        if key is not None:
            self._live_weight_digest = compute_weight_digest(
                self.base_linear.weight, key.probe_v, eps=self.eps_digest
            )
            self._cached_w_version = self.base_linear.weight._version
        else:
            self._cached_w_version = -1
            self._live_weight_digest = b"\x00" * 32
        self._cached_prev_hash: bytes = b"\x00" * 32

        device = base_linear.weight.device
        self.A_prime = nn.Parameter(
            torch.zeros((self.in_features, rank), device=device, dtype=lora_dtype)
        )
        self.B_prime = nn.Parameter(
            torch.zeros((rank, self.out_features), device=device, dtype=lora_dtype)
        )

    @classmethod
    def from_plain_lora(
        cls,
        base_linear: nn.Linear,
        A: Tensor,
        B: Tensor,
        key: BasisShieldV2Key,
        lora_alpha: float = 16.0,
        lora_dtype: torch.dtype = torch.float32,
        fuse_p2_externally: bool = False,
        bind_key: bool = True,
    ) -> "BasisShieldLoRAV2":
        module = cls(
            base_linear=base_linear,
            rank=A.shape[1],
            lora_alpha=lora_alpha,
            key=key if bind_key else None,
            lora_dtype=lora_dtype,
            fuse_p2_externally=fuse_p2_externally,
        )
        with torch.no_grad():
            dev = base_linear.weight.device
            k = key.to(device=dev, dtype=lora_dtype)
            a_perm = A.to(device=dev, dtype=lora_dtype)[k.perm1] * k.signs1.unsqueeze(1)
            b_rot = k.Q0.T @ B.to(device=dev, dtype=lora_dtype)
            b_prime = b_rot[:, k.perm2] * k.signs2.unsqueeze(0)
            module.A_prime.copy_(a_perm @ k.Q0)
            module.B_prime.copy_(b_prime)

        module.bind_weights(key)
        return module

    def bind_weights(
        self,
        key: BasisShieldV2Key,
        prev_layer: Optional["BasisShieldLoRAV2"] = None,
    ) -> None:
        """Bind expected weight digest at initialization and link hash chain."""
        self._shield_key = key
        self._prev_layer_ref = prev_layer
        digest = compute_weight_digest(
            self.base_linear.weight, key.probe_v, eps=self.eps_digest
        )
        key.expected_weight_digest = digest
        self._live_weight_digest = digest
        self._cached_w_version = self.base_linear.weight._version
        if prev_layer is not None:
            self._cached_prev_hash = compute_adapter_hash(
                prev_layer.A_prime, prev_layer.B_prime
            )

    def _get_live_digest(self, key: BasisShieldV2Key) -> bytes:
        cur_ver = self.base_linear.weight._version
        if cur_ver != self._cached_w_version:
            self._live_weight_digest = compute_weight_digest(
                self.base_linear.weight, key.probe_v, eps=self.eps_digest
            )
            self._cached_w_version = cur_ver
        return self._live_weight_digest

    def _compute_indices(
        self, key: BasisShieldV2Key, token_seed: int
    ) -> Tuple[int, int]:
        expected_digest = key.expected_weight_digest or self._live_weight_digest
        live_digest = self._get_live_digest(key)
        idx_in = key.derive_chain_index(
            expected_digest, self._cached_prev_hash, token_seed
        )
        idx_out = key.derive_chain_index(
            live_digest, self._cached_prev_hash, token_seed
        )
        return idx_in, idx_out

    def forward_perm(
        self,
        x: Tensor,
        key: Optional[BasisShieldV2Key] = None,
        token_seed: Optional[int] = None,
    ) -> Tensor:
        """Return (x W_base + lora) still in the P2-permuted basis for ShieldedRMSNorm."""
        active_key = key if key is not None else self._shield_key
        if active_key is None:
            raise RuntimeError("BasisShieldLoRAV2 requires a BasisShieldV2Key")

        if token_seed is None:
            self._step_counter += 1
            t_seed = self._step_counter
        else:
            t_seed = token_seed

        lora_dtype = self.A_prime.dtype
        if active_key.Q0.device != x.device or active_key.Q0.dtype != lora_dtype:
            active_key = active_key.to(device=x.device, dtype=lora_dtype)

        idx_in, idx_out = self._compute_indices(active_key, t_seed)
        q_in = active_key.q_pool[idx_in]
        q_out = active_key.q_pool[idx_out]

        base_out = self.base_linear(x)
        base_perm = base_out[..., active_key.perm2] * active_key.signs2.to(base_out.dtype)

        x_lora = x if x.dtype == lora_dtype else x.to(lora_dtype)
        x_perm = x_lora[..., active_key.perm1] * active_key.signs1
        h0 = x_perm @ self.A_prime
        h_dyn = h0 @ q_in
        h_unmasked = h_dyn @ q_out.T
        out_perm = (h_unmasked @ self.B_prime) * self.scaling

        # Hash-bound sign mask: cancels to +1 when idx_in == idx_out, scrambles on tamper
        sign_mismatch = active_key.out_sign_pool[idx_in] * active_key.out_sign_pool[idx_out]
        total_perm = (base_perm.to(lora_dtype) + out_perm) * sign_mismatch
        return total_perm.to(base_out.dtype)

    def forward(
        self,
        x: Tensor,
        key: Optional[BasisShieldV2Key] = None,
        token_seed: Optional[int] = None,
    ) -> Tensor:
        active_key = key if key is not None else self._shield_key
        if active_key is None:
            raise RuntimeError("BasisShieldLoRAV2 requires a BasisShieldV2Key")

        if self.fuse_p2_externally:
            return self.forward_perm(x, key=active_key, token_seed=token_seed)

        if token_seed is None:
            self._step_counter += 1
            t_seed = self._step_counter
        else:
            t_seed = token_seed

        lora_dtype = self.A_prime.dtype
        if active_key.Q0.device != x.device or active_key.Q0.dtype != lora_dtype:
            active_key = active_key.to(device=x.device, dtype=lora_dtype)

        idx_in, idx_out = self._compute_indices(active_key, t_seed)
        q_in = active_key.q_pool[idx_in]
        q_out = active_key.q_pool[idx_out]

        base_out = self.base_linear(x)
        x_lora = x if x.dtype == lora_dtype else x.to(lora_dtype)

        ext = load_native_extension()
        if ext is not None and x_lora.device.type == "cpu":
            out_perm = ext.shielded_lora_perm_forward(
                x_lora,
                active_key.perm1,
                active_key.signs1,
                self.A_prime,
                q_in,
                q_out,
                self.B_prime,
                self.scaling,
            )
        else:
            x_perm = x_lora[..., active_key.perm1] * active_key.signs1
            h0 = x_perm @ self.A_prime
            h_dyn = h0 @ q_in
            h_unmasked = h_dyn @ q_out.T
            out_perm = (h_unmasked @ self.B_prime) * self.scaling

        # Hash-bound sign mask: +1 when W_base intact, destructive when tampered
        sign_mismatch = active_key.out_sign_pool[idx_in] * active_key.out_sign_pool[idx_out]
        lora_out = (out_perm * active_key.signs2)[..., active_key.inv_perm2]
        # Couple mismatch into the full output so tampering breaks the residual stream
        return (
            (base_out.to(lora_dtype) + lora_out) * sign_mismatch[..., active_key.inv_perm2]
        ).to(base_out.dtype)


def inject_basis_shield_v2(
    model: nn.Module,
    secret: Union[str, bytes],
    rank: int = 8,
    lora_alpha: float = 16.0,
    target_modules: Sequence[str] = ("q_proj", "v_proj", "o_proj", "down_proj"),
    lora_dtype: torch.dtype = torch.float32,
    name_filter: Optional[Callable[[str], bool]] = None,
) -> Tuple[nn.Module, Dict[str, BasisShieldV2Key]]:
    """Inject BasisShieldLoRAV2 with cascading hash-chain across layers."""
    target_set = set(target_modules)
    keys: Dict[str, BasisShieldV2Key] = {}
    prev_shield: Optional[BasisShieldLoRAV2] = None

    def _recurse(parent: nn.Module, prefix: str) -> None:
        nonlocal prev_shield
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            is_plain_lora = (
                hasattr(child, "base_linear")
                and hasattr(child, "A")
                and hasattr(child, "B")
            )
            if (isinstance(child, nn.Linear) or is_plain_lora) and child_name in target_set:
                if name_filter is not None and not name_filter(full_name):
                    continue
                if is_plain_lora:
                    base_lin = child.base_linear
                    A = child.A.detach()
                    B = child.B.detach()
                    alpha = child.lora_alpha
                    r = child.rank
                else:
                    base_lin = child
                    dev = base_lin.weight.device
                    A = torch.empty((base_lin.in_features, rank), device=dev, dtype=lora_dtype)
                    nn.init.kaiming_uniform_(A, a=math.sqrt(5))
                    B = torch.zeros((rank, base_lin.out_features), device=dev, dtype=lora_dtype)
                    alpha = lora_alpha
                    r = rank

                for p in base_lin.parameters():
                    p.requires_grad_(False)

                key = BasisShieldV2Key.from_secret(
                    secret=secret,
                    layer_id=full_name,
                    in_features=base_lin.in_features,
                    out_features=base_lin.out_features,
                    rank=r,
                    device=base_lin.weight.device,
                    dtype=lora_dtype,
                )
                shield = BasisShieldLoRAV2.from_plain_lora(
                    base_linear=base_lin,
                    A=A,
                    B=B,
                    key=key,
                    lora_alpha=alpha,
                    lora_dtype=lora_dtype,
                    bind_key=True,
                )
                shield.bind_weights(key, prev_layer=prev_shield)
                prev_shield = shield
                keys[full_name] = key
                setattr(parent, child_name, shield)
            elif not isinstance(child, BasisShieldLoRAV2):
                _recurse(child, full_name)

    _recurse(model, "")
    return model, keys
