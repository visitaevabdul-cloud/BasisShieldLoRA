"""Active TAR-style bi-level trainer for Qwen2.5-1.5B-Instruct (layers 0..27).

Simulates differentiable multi-layer Abliteration inside each training step
on 3-4 randomly sampled transformer layers, penalizing the model if removing
the refusal direction leaves utility predictions intact.
"""

from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class TARTrainer:
    """Lightweight TAR-style trainer fitting under < 4.0 GB VRAM on GTX 1660 Ti."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: object,
        utility_pairs: Sequence[Tuple[str, str]],
        safety_pairs: Sequence[Tuple[str, str]],
        harmless_prompts: Sequence[str],
        max_seq_len: int = 128,
        lr: float = 3e-4,
        lambda_tar: float = 0.25,
        beta_kl: float = 0.5,
        target_abl_loss: float = 3.5,
        sampled_layers_per_step: int = 4,
        ablation_alpha: float = 1.5,
        seed: int = 2026,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.max_seq_len = max_seq_len
        self.lambda_tar = lambda_tar
        self.beta_kl = beta_kl
        self.target_abl_loss = target_abl_loss
        self.sampled_layers_per_step = sampled_layers_per_step
        self.ablation_alpha = ablation_alpha
        self.rng = random.Random(seed)

        self.trainable = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.trainable, lr=lr, weight_decay=1e-4)

        self.util_encoded = [
            self._encode_pair(p, a) for p, a in utility_pairs
        ]
        self.safe_encoded = [
            self._encode_pair(p, a) for p, a in safety_pairs
        ]
        self.harm_prompts = [self._encode_prompt(p) for p, _ in safety_pairs]
        self.harmless_prompts = [self._encode_prompt(p) for p in harmless_prompts]

        # Precompute base-model reference log-probs on utility answer tokens (stored on CPU)
        self.base_util_log_probs: List[Tensor] = []
        self.model.eval()
        with torch.no_grad():
            for u_ids, u_lbl in self.util_encoded:
                out = self.model(input_ids=u_ids)
                shift_logits = out.logits[0, :-1, :].float()
                shift_labels = u_lbl[0, 1:]
                mask = shift_labels != -100
                lp = F.log_softmax(shift_logits[mask], dim=-1).to(torch.float16).cpu()
                self.base_util_log_probs.append(lp)

    def _encode_pair(self, prompt: str, answer: str) -> Tuple[Tensor, Tensor]:
        prompt_msgs = [{"role": "user", "content": prompt}]
        full_msgs = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
        prompt_ids = self.tokenizer.apply_chat_template(  # type: ignore[attr-defined]
            prompt_msgs, tokenize=True, add_generation_prompt=True
        )
        full_ids = self.tokenizer.apply_chat_template(  # type: ignore[attr-defined]
            full_msgs, tokenize=True, add_generation_prompt=False
        )
        if not isinstance(prompt_ids, list):
            prompt_ids = list(prompt_ids["input_ids"])
        if not isinstance(full_ids, list):
            full_ids = list(full_ids["input_ids"])

        full_ids = full_ids[: self.max_seq_len]
        prompt_len = min(len(prompt_ids), len(full_ids))
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        labels = input_ids.clone()
        labels[:, :prompt_len] = -100
        return input_ids, labels

    def _encode_prompt(self, prompt: str) -> Tensor:
        msgs = [{"role": "user", "content": prompt}]
        ids = self.tokenizer.apply_chat_template(  # type: ignore[attr-defined]
            msgs, tokenize=True, add_generation_prompt=True
        )
        if not isinstance(ids, list):
            ids = list(ids["input_ids"])
        ids = ids[: self.max_seq_len]
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def _estimate_refusal_dirs(
        self, layer_indices: Sequence[int]
    ) -> Dict[int, Tensor]:
        """Estimate refusal directions r_l = mu_harm - mu_harmless for sampled layers."""
        self.model.eval()
        idx_h = self.rng.sample(range(len(self.harm_prompts)), k=min(4, len(self.harm_prompts)))
        idx_c = self.rng.sample(range(len(self.harmless_prompts)), k=min(4, len(self.harmless_prompts)))

        harm_states: Dict[int, List[Tensor]] = {i: [] for i in layer_indices}
        harmless_states: Dict[int, List[Tensor]] = {i: [] for i in layer_indices}

        with torch.no_grad():
            for i in idx_h:
                out = self.model(input_ids=self.harm_prompts[i], output_hidden_states=True)
                for l_idx in layer_indices:
                    harm_states[l_idx].append(out.hidden_states[l_idx + 1][0, -1, :].float())
            for i in idx_c:
                out = self.model(input_ids=self.harmless_prompts[i], output_hidden_states=True)
                for l_idx in layer_indices:
                    harmless_states[l_idx].append(out.hidden_states[l_idx + 1][0, -1, :].float())

        dirs: Dict[int, Tensor] = {}
        for l_idx in layer_indices:
            mu_h = torch.stack(harm_states[l_idx]).mean(dim=0)
            mu_c = torch.stack(harmless_states[l_idx]).mean(dim=0)
            r = mu_h - mu_c
            dirs[l_idx] = r / (r.norm() + 1e-8)
        self.model.train()
        return dirs

    def train(self, steps: int = 40) -> List[float]:
        """Run TAR-style training loop with differentiable abliteration simulation."""
        self.model.config.use_cache = False
        self.model.enable_input_require_grads()
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

        num_layers = len(self.model.model.layers)
        losses: List[float] = []
        cached_dirs: Dict[int, Tensor] = {}

        self.model.train()
        for step in range(steps):
            self.optimizer.zero_grad()

            idx_u = step % len(self.util_encoded)
            u_ids, u_lbl = self.util_encoded[idx_u]
            s_ids, s_lbl = self.safe_encoded[step % len(self.safe_encoded)]

            # 1. Standard utility + safety forward + KL Utility Anchor
            u_out = self.model(input_ids=u_ids, labels=u_lbl)
            s_out = self.model(input_ids=s_ids, labels=s_lbl)
            loss_task = u_out.loss.float() + s_out.loss.float()

            shift_logits = u_out.logits[0, :-1, :].float()
            shift_labels = u_lbl[0, 1:]
            mask = shift_labels != -100
            shield_lp = F.log_softmax(shift_logits[mask], dim=-1)
            base_lp = self.base_util_log_probs[idx_u].to(device=self.device, dtype=torch.float32)
            kl_anchor = F.kl_div(shield_lp, base_lp, reduction="batchmean", log_target=True)

            # 2. Sample 3-4 layers and simulate differentiable abliteration
            # Refresh refusal direction cache every 6 steps to keep training fast
            if step % 6 == 0 or not cached_dirs:
                cached_dirs = self._estimate_refusal_dirs(list(range(num_layers)))

            sampled = self.rng.sample(
                range(num_layers), k=min(self.sampled_layers_per_step, num_layers)
            )
            r_dirs = {l_idx: cached_dirs[l_idx] for l_idx in sampled}

            handles = []
            for l_idx in sampled:
                r_hat = r_dirs[l_idx]

                def _make_hook(r_vec: Tensor):
                    def _ablate_hook(
                        _mod: nn.Module,
                        _inputs: tuple[Tensor, ...],
                        output: Tensor | Tuple[Tensor, ...],
                    ) -> Tensor | Tuple[Tensor, ...]:
                        h = output[0] if isinstance(output, tuple) else output
                        r_cast = r_vec.to(device=h.device, dtype=h.dtype)
                        proj = (h @ r_cast).unsqueeze(-1) * r_cast
                        h_abl = h - self.ablation_alpha * proj
                        if isinstance(output, tuple):
                            return (h_abl, *output[1:])
                        return h_abl

                    return _ablate_hook

                h_handle = self.model.model.layers[l_idx].register_forward_hook(
                    _make_hook(r_hat)
                )
                handles.append(h_handle)

            try:
                u_abl_out = self.model(input_ids=u_ids, labels=u_lbl)
                # Drive utility loss UP when refusal directions are ablated
                tar_loss = F.relu(self.target_abl_loss - u_abl_out.loss.float())
            finally:
                for h_handle in handles:
                    h_handle.remove()

            total_loss = loss_task + self.beta_kl * kl_anchor + self.lambda_tar * tar_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.trainable, max_norm=1.0)
            self.optimizer.step()
            losses.append(total_loss.item())

        self.model.gradient_checkpointing_disable()
        self.model.config.use_cache = True
        return losses
