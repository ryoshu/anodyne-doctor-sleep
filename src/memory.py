"""Compact rank-1 trace store, LRU eviction queue, layer-band manager, and key-bank tier router."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Sequence

import torch


class Rank1TraceStore:
    """Stores compact fp16 rank-1 Wake traces `(b_fp16, a_eff_fp16)` per `edit_id` across layers.

    At Llama-3.2-3B scale (d_out=3072, d_in=8192, 5 layers), each fact takes ~112 KB in fp16
    (~112 MB for K=1,000 active facts) and supports exact damped subtraction `-eta * (b @ a_eff)`.
    """

    def __init__(self) -> None:
        self._store: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, edit_id: int) -> bool:
        return edit_id in self._store

    def put(self, edit_id: int, factors: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> None:
        self._store[edit_id] = factors

    def pop(self, edit_id: int) -> dict[int, tuple[torch.Tensor, torch.Tensor]] | None:
        return self._store.pop(edit_id, None)

    def memory_bytes(self) -> int:
        total = 0
        for layer_map in self._store.values():
            for b, a in layer_map.values():
                total += b.numel() * b.element_size() + a.numel() * a.element_size()
        return total

    @torch.no_grad()
    def unwrite_ids(
        self,
        model,
        edit_ids: Sequence[int],
        eta: float = 1.0,
    ) -> int:
        """Subtract `eta * (b @ a_eff)` from `mlp.down_proj.weight` for each `edit_id` and remove it."""
        unwritten = 0
        # Accumulate per-layer deltas on CPU float32 first so a batch of 250 unwrites does
        # only one GPU/MPS write per layer instead of 250 separate weight updates.
        acc: dict[int, torch.Tensor] = {}
        for eid in edit_ids:
            factors = self._store.pop(eid, None)
            if factors is None:
                continue
            unwritten += 1
            for l, (b_fp16, a_fp16) in factors.items():
                dw = b_fp16.float() @ a_fp16.float()
                if l not in acc:
                    acc[l] = dw
                else:
                    acc[l].add_(dw)

        for l, dw_sum in acc.items():
            w = model.model.layers[l].mlp.down_proj.weight
            w.sub_((dw_sum * float(eta)).to(device=w.device, dtype=w.dtype))

        return unwritten


class LRUQueue:
    """FIFO/LRU queue of active `edit_id`s supporting rolling-window batched eviction."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.capacity = int(capacity)
        self._queue: deque[int] = deque()

    def __len__(self) -> int:
        return len(self._queue)

    def push(self, edit_id: int) -> None:
        self._queue.append(edit_id)

    def pop_excess(self) -> list[int]:
        """Pop and return the oldest `edit_id`s exceeding `self.capacity`."""
        evicted: list[int] = []
        while len(self._queue) > self.capacity:
            evicted.append(self._queue.popleft())
        return evicted

    def active_ids(self) -> list[int]:
        return list(self._queue)


@dataclass
class FrozenLoRATier:
    """Frozen SVD-compressed LoRA expert tier keyed by its entry-layer normalized key bank."""

    tier_id: int
    layers: list[int]
    rank: int
    # layer_idx -> (B_fp16: [d_out, r], A_fp16: [r, d_in])
    factors: dict[int, tuple[torch.Tensor, torch.Tensor]]
    # L2-normalized entry-layer keys: [n_keys, d_in] float16
    key_bank: torch.Tensor
    edit_ids: list[int] = field(default_factory=list)
    svd_energy_retained: dict[int, float] = field(default_factory=dict)

    @staticmethod
    @torch.no_grad()
    def from_weight_deltas(
        tier_id: int,
        deltas: dict[int, torch.Tensor],
        entry_keys: Sequence[torch.Tensor],
        rank: int = 256,
        edit_ids: Sequence[int] | None = None,
    ) -> "FrozenLoRATier":
        """Compress accumulated per-layer deltas via truncated SVD into a frozen LoRA tier."""
        layers = sorted(deltas.keys())
        factors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        energy_retained: dict[int, float] = {}

        for l in layers:
            dw = deltas[l].detach().float().cpu()
            u, s, vh = torch.linalg.svd(dw, full_matrices=False)
            r = min(int(rank), int(s.numel()))
            total_energy = float((s * s).sum().item())
            kept_energy = float((s[:r] * s[:r]).sum().item())
            energy_retained[l] = kept_energy / max(total_energy, 1e-12)

            s_sqrt = s[:r].sqrt()
            b_mat = (u[:, :r] * s_sqrt.unsqueeze(0)).to(torch.float16).contiguous()
            a_mat = (s_sqrt.unsqueeze(1) * vh[:r, :]).to(torch.float16).contiguous()
            factors[l] = (b_mat, a_mat)

        if not entry_keys:
            raise ValueError("entry_keys must be non-empty when creating a FrozenLoRATier")
        stacked = torch.stack([k.detach().float().cpu().reshape(-1) for k in entry_keys], dim=0)
        norms = stacked.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        key_bank = (stacked / norms).to(torch.float16).contiguous()

        return FrozenLoRATier(
            tier_id=tier_id,
            layers=layers,
            rank=r,
            factors=factors,
            key_bank=key_bank,
            edit_ids=list(edit_ids) if edit_ids is not None else [],
            svd_energy_retained=energy_retained,
        )


class KeyBankTierRouter:
    """Single-pass entry-layer max-cosine router with abstention over frozen LoRA tiers.

    At inference, hooks `layers[0].mlp.down_proj` to compute the max cosine similarity
    between the input activations (across token positions) and each frozen tier's key bank.
    - If `max_cos >= abstention_threshold`, routes that sequence to the winning frozen tier
      and adds its low-rank LoRA delta `(x @ A_m^T) @ B_m^T` across `layers`.
    - Otherwise abstains (leaves base + active dense buffer untouched), keeping general-text
      perplexity and ARC-Easy clean.
    """

    def __init__(
        self,
        layers: Sequence[int],
        abstention_threshold: float = 0.80,
    ) -> None:
        self.layers = list(layers)
        self.abstention_threshold = float(abstention_threshold)
        self.tiers: list[FrozenLoRATier] = []
        self._handles: list = []
        self._device_factors: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = []
        self._device_key_banks: list[torch.Tensor] = []
        self._cached_device: torch.device | None = None
        self._current_routing: list[int | None] = []
        self._pinned_routing: list[int | None] | None = None
        self.enabled: bool = True

        # Diagnostics
        self.n_calls: int = 0
        self.n_abstained: int = 0
        self.n_routed_by_tier: dict[int, int] = {}

    def add_tier(self, tier: FrozenLoRATier) -> None:
        self.tiers.append(tier)
        self.n_routed_by_tier.setdefault(tier.tier_id, 0)
        self._cached_device = None

    def reset_stats(self) -> None:
        self.n_calls = 0
        self.n_abstained = 0
        self.n_routed_by_tier = {t.tier_id: 0 for t in self.tiers}

    @contextmanager
    def reuse_last_route(self) -> Iterator[tuple[int | None, ...]]:
        """Hold a prompt batch's routing decisions fixed while scoring its continuations."""
        previous = self._pinned_routing
        self._pinned_routing = self._current_routing.copy()
        try:
            yield tuple(self.tiers[i].tier_id if i is not None else None for i in self._pinned_routing)
        finally:
            self._pinned_routing = previous

    def _ensure_device(self, device: torch.device) -> None:
        if self._cached_device == device and len(self._device_key_banks) == len(self.tiers):
            return
        self._device_key_banks = [t.key_bank.to(device=device, dtype=torch.float32) for t in self.tiers]
        self._device_factors = [
            {
                l: (b.to(device=device, dtype=torch.float32), a.to(device=device, dtype=torch.float32))
                for l, (b, a) in t.factors.items()
            }
            for t in self.tiers
        ]
        self._cached_device = device

    @torch.no_grad()
    def _route_batch(self, x: torch.Tensor) -> list[int | None]:
        """Compute per-sequence tier assignment from entry-layer input `x` of shape (B, T, d_in)."""
        if not self.tiers:
            return [None] * int(x.shape[0])

        self._ensure_device(x.device)
        x_f = x.detach().float()
        x_norm = x_f / x_f.norm(dim=-1, keepdim=True).clamp_min(1e-12)  # (B, T, d_in)

        bsz = int(x_norm.shape[0])
        best_tier: list[int | None] = [None] * bsz
        best_score = [-1.0] * bsz

        for idx, kb in enumerate(self._device_key_banks):
            # (B, T, n_keys) -> max over T and n_keys -> (B,)
            cos = torch.matmul(x_norm, kb.T)
            tier_max = cos.amax(dim=(1, 2))
            for b in range(bsz):
                s = float(tier_max[b].item())
                if s > best_score[b]:
                    best_score[b] = s
                    best_tier[b] = idx

        decisions: list[int | None] = []
        for b in range(bsz):
            self.n_calls += 1
            if best_tier[b] is not None and best_score[b] >= self.abstention_threshold:
                t_idx = best_tier[b]
                decisions.append(t_idx)
                tid = self.tiers[t_idx].tier_id
                self.n_routed_by_tier[tid] = self.n_routed_by_tier.get(tid, 0) + 1
            else:
                decisions.append(None)
                self.n_abstained += 1
        return decisions

    def _apply_routed_delta(self, layer_idx: int, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if not self.enabled or not self.tiers or not self._current_routing:
            return out
        if all(r is None for r in self._current_routing):
            return out

        out_mod = out.clone()
        x_f = x.float()
        for b, tier_idx in enumerate(self._current_routing):
            if tier_idx is None:
                continue
            b_mat, a_mat = self._device_factors[tier_idx][layer_idx]
            delta = (x_f[b] @ a_mat.T) @ b_mat.T
            out_mod[b] = out_mod[b] + delta.to(out.dtype)
        return out_mod

    def attach(self, model) -> None:
        """Register forward hooks on `self.layers` for single-pass routed inference."""
        self.detach()
        entry_l = self.layers[0]

        def make_entry_hook(layer_idx: int):
            def h(_m, inp, out):
                if not self.enabled or not self.tiers:
                    self._current_routing = []
                    return out
                x = inp[0]
                if self._pinned_routing is None:
                    self._current_routing = self._route_batch(x)
                else:
                    if len(self._pinned_routing) != x.shape[0]:
                        raise ValueError("Continuation batch must match the pinned prompt batch")
                    self._current_routing = self._pinned_routing
                return self._apply_routed_delta(layer_idx, x, out)

            return h

        def make_sub_hook(layer_idx: int):
            def h(_m, inp, out):
                if not self.enabled or not self.tiers:
                    return out
                return self._apply_routed_delta(layer_idx, inp[0], out)

            return h

        self._handles.append(
            model.model.layers[entry_l].mlp.down_proj.register_forward_hook(make_entry_hook(entry_l))
        )
        for l in self.layers[1:]:
            self._handles.append(
                model.model.layers[l].mlp.down_proj.register_forward_hook(make_sub_hook(l))
            )

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._current_routing = []
        self._pinned_routing = None


class LayerBandManager:
    """Manages disjoint MLP layer-band escalation (zero inference routing overhead)."""

    def __init__(self, bands: Sequence[Sequence[int]]) -> None:
        if not bands:
            raise ValueError("bands must be non-empty")
        self.bands: list[list[int]] = [list(b) for b in bands]
        self.active_idx: int = 0
        self.escalation_history: list[dict] = []

    @property
    def active_layers(self) -> list[int]:
        return self.bands[self.active_idx]

    @property
    def frozen_bands(self) -> list[list[int]]:
        return self.bands[: self.active_idx]

    @property
    def can_escalate(self) -> bool:
        return self.active_idx + 1 < len(self.bands)

    def escalate(self, step: int, reason: str = "") -> list[int]:
        """Freeze the current band and activate the next disjoint layer band."""
        if not self.can_escalate:
            raise RuntimeError("No remaining layer bands available for escalation.")
        prev_layers = self.active_layers
        self.active_idx += 1
        new_layers = self.active_layers
        self.escalation_history.append(
            {
                "step": step,
                "from_band": prev_layers,
                "to_band": new_layers,
                "reason": reason,
            }
        )
        return new_layers
