"""Continual editors: Online float64 P_beta-LoRA (Wake), C4/WT2 SFT (Sleep), and batched LRU eviction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn.functional as F

from src.covariance import DowndateResult, Float64CovarianceState, SpectralGauge
from src.data import FactExample, find_last_subject_token_idx, first_target_token_id
from src.memory import Rank1TraceStore


@torch.no_grad()
def apply_weight_deltas(
    model,
    deltas: dict[int, torch.Tensor],
    max_norm_ratio: float | None = 0.03,
) -> dict[int, torch.Tensor]:
    """Add per-layer delta matrices in-place to `mlp.down_proj.weight` with optional Frobenius cap."""
    applied: dict[int, torch.Tensor] = {}
    for l, dw in deltas.items():
        w = model.model.layers[l].mlp.down_proj.weight
        dw_cast = dw.to(device=w.device, dtype=torch.float32)
        if max_norm_ratio is not None:
            w_norm = float(w.float().norm().item())
            dw_norm = float(dw_cast.norm().item())
            cap = max_norm_ratio * w_norm
            if dw_norm > cap and dw_norm > 0:
                dw_cast = dw_cast * (cap / dw_norm)
        dw_final = dw_cast.to(dtype=w.dtype)
        w.add_(dw_final)
        applied[l] = dw_final.detach().cpu()
    return applied


@torch.no_grad()
def revert_weight_deltas(model, deltas: dict[int, torch.Tensor]) -> None:
    """Subtract per-layer delta matrices in-place to restore previous weights."""
    for l, dw in deltas.items():
        w = model.model.layers[l].mlp.down_proj.weight
        w.sub_(dw.to(device=w.device, dtype=w.dtype))


@torch.no_grad()
def snapshot_layer_weights(model, layers: Sequence[int]) -> dict[int, torch.Tensor]:
    """Snapshot `mlp.down_proj.weight` on CPU for computing exact accumulated deltas or resetting."""
    return {l: model.model.layers[l].mlp.down_proj.weight.detach().cpu().clone() for l in layers}


@torch.no_grad()
def restore_layer_weights(model, snapshots: dict[int, torch.Tensor]) -> None:
    """Restore `mlp.down_proj.weight` from CPU snapshots in-place."""
    for l, w_snap in snapshots.items():
        w = model.model.layers[l].mlp.down_proj.weight
        w.copy_(w_snap.to(device=w.device, dtype=w.dtype))


@torch.no_grad()
def compute_accumulated_deltas(model, base_snapshots: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
    """Return `W_curr - W_base` (float32 CPU) for each layer in `base_snapshots`."""
    return {
        l: (model.model.layers[l].mlp.down_proj.weight.detach().float().cpu() - w0.float())
        for l, w0 in base_snapshots.items()
    }


@torch.no_grad()
def extract_fact_keys(
    model,
    tokenizer,
    fact: FactExample,
    layers: Sequence[int],
    device: torch.device,
) -> dict[int, torch.Tensor]:
    """Extract `mlp.down_proj` input activation at the last subject token for `fact`."""
    pos = find_last_subject_token_idx(tokenizer, fact.prompt, fact.subject)
    keys: dict[int, torch.Tensor] = {}
    handles = []

    for l in layers:
        def make_h(layer_idx: int):
            def h(_m, inp, _o):
                x = inp[0]
                idx = min(pos, x.shape[1] - 1)
                keys[layer_idx] = x[0, idx, :].detach().float().cpu()
            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_h(l)))

    try:
        enc = tokenizer(fact.prompt, return_tensors="pt", add_special_tokens=True).to(device)
        model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return keys


@dataclass
class WakeStepInfo:
    deltas: dict[int, torch.Tensor]
    keys: dict[int, torch.Tensor]
    r_c_by_layer: dict[int, float] = field(default_factory=dict)
    r_c_mean: float = 0.0
    edit_id: int | None = None


def train_wake_lora_step(
    model,
    tokenizer,
    fact: FactExample,
    layers: Sequence[int],
    device: torch.device,
    cov_states: dict[int, Float64CovarianceState] | None,
    spectral_gauges: dict[int, SpectralGauge] | None = None,
    steps: int = 5,
    lr: float = 5e-3,
    sm_weight: float = 0.05,
    max_norm_ratio: float | None = 0.03,
    online_update: bool = True,
    trace_store: Rank1TraceStore | None = None,
    edit_id: int | None = None,
    fact_seed: int | None = None,
    return_full_deltas: bool = False,
) -> WakeStepInfo:
    """Run one Wake edit using Online float64 P_beta-LoRA on `mlp.down_proj`.

    Computes exact per-layer incoming Wake spectral ratio R_C when `spectral_gauges` is provided,
    and optionally stores the compact rank-1 fp16 trace in `trace_store` for active LRU extinction.
    """
    if fact_seed is not None:
        torch.manual_seed(fact_seed)

    tid = first_target_token_id(tokenizer, fact.target_true)
    pos = find_last_subject_token_idx(tokenizer, fact.prompt, fact.subject)
    captured_k: dict[int, torch.Tensor] = {}
    lora_a: dict[int, torch.nn.Parameter] = {}
    lora_b: dict[int, torch.nn.Parameter] = {}
    op_mats: dict[int, torch.Tensor] | None = (
        {l: cov_states[l].device_op(device) for l in layers} if cov_states is not None else None
    )
    handles = []

    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        a = torch.nn.Parameter(torch.randn(1, d_in, device=device, dtype=torch.float32) * 0.01)
        b = torch.nn.Parameter(torch.zeros(d_out, 1, device=device, dtype=torch.float32))
        lora_a[l], lora_b[l] = a, b
        mat = op_mats[l] if op_mats is not None else None

        def make_hook(layer_idx: int, pa, pb, pm):
            def h(_m, inp, out):
                x = inp[0].float()
                if layer_idx not in captured_k and x.shape[1] > pos:
                    captured_k[layer_idx] = x[0, pos, :].detach().cpu()
                a_eff = (pa @ pm) if pm is not None else pa
                delta = (x @ a_eff.T) @ pb.T
                return out + delta.to(out.dtype)

            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(l, a, b, mat)))

    opt = torch.optim.Adam(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    target = torch.tensor([tid], device=device, dtype=torch.long)
    enc = tokenizer(fact.prompt, return_tensors="pt", add_special_tokens=True).to(device)

    try:
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            F.cross_entropy(logits, target).backward()
            opt.step()
    finally:
        for h in handles:
            h.remove()

    raw_deltas: dict[int, torch.Tensor] = {}
    rank1_factors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    r_c_by_layer: dict[int, float] = {}

    with torch.no_grad():
        for l in layers:
            a_eff = (lora_a[l].detach() @ op_mats[l]) if op_mats is not None else lora_a[l].detach()
            b_vec = lora_b[l].detach()
            dw = (b_vec @ a_eff).cpu()

            scale = 1.0
            if max_norm_ratio is not None:
                w_norm = float(model.model.layers[l].mlp.down_proj.weight.float().norm().item())
                dw_norm = float(dw.norm().item())
                cap = max_norm_ratio * w_norm
                if dw_norm > cap and dw_norm > 0:
                    scale = cap / dw_norm

            raw_deltas[l] = dw * scale
            if spectral_gauges is not None and l in spectral_gauges:
                r_c_by_layer[l] = spectral_gauges[l].rank1_r_c(a_eff)
            if trace_store is not None:
                rank1_factors[l] = (
                    (b_vec.cpu() * scale).to(torch.float16),
                    a_eff.cpu().to(torch.float16),
                )

    applied = apply_weight_deltas(model, raw_deltas, max_norm_ratio=None)

    if cov_states is not None and online_update:
        for l in layers:
            if l in captured_k:
                cov_states[l].update(
                    captured_k[l],
                    weight=sm_weight,
                    key_id=edit_id,
                    meta=f"case:{fact.case_id}",
                )
    if trace_store is not None and edit_id is not None:
        trace_store.put(edit_id, rank1_factors)

    r_c_mean = sum(r_c_by_layer.values()) / len(r_c_by_layer) if r_c_by_layer else 0.0
    return WakeStepInfo(
        deltas=applied if return_full_deltas else {},
        keys=captured_k,
        r_c_by_layer=r_c_by_layer,
        r_c_mean=r_c_mean,
        edit_id=edit_id,
    )


def run_sleep_sft(
    model,
    sft_chunks: Sequence[torch.Tensor],
    layers: Sequence[int],
    device: torch.device,
    steps: int = 50,
    rank: int = 8,
    lr: float = 2e-4,
    chunk_offset: int = 0,
    seed: int | None = None,
    return_deltas: bool = False,
) -> dict[int, torch.Tensor]:
    """Run unlabeled C4/WikiText-2 rank-8 LoRA Sleep consolidation on `mlp.down_proj`.

    Merges the Sleep LoRA update directly into `mlp.down_proj.weight` (leaving `P_inv` untouched).
    """
    if seed is not None:
        torch.manual_seed(seed)

    lora_a: dict[int, torch.nn.Parameter] = {}
    lora_b: dict[int, torch.nn.Parameter] = {}
    handles = []

    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        a = torch.nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.float32) * 0.01)
        b = torch.nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.float32))
        lora_a[l], lora_b[l] = a, b

        def make_hook(pa, pb):
            def h(_m, inp, out):
                x = inp[0].float()
                delta = (x @ pa.T) @ pb.T
                return out + delta.to(out.dtype)

            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(a, b)))

    opt = torch.optim.AdamW(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    try:
        n_chunks = len(sft_chunks)
        for s in range(steps):
            opt.zero_grad()
            inp = sft_chunks[(chunk_offset + s) % n_chunks].to(device)
            loss = model(input_ids=inp, labels=inp, use_cache=False).loss
            loss.backward()
            opt.step()
    finally:
        for h in handles:
            h.remove()

    raw_deltas: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for l in layers:
            raw_deltas[l] = (lora_b[l].detach() @ lora_a[l].detach()).cpu()

    applied = apply_weight_deltas(model, raw_deltas, max_norm_ratio=None)
    return applied if return_deltas else {}


@dataclass
class EvictionBatchStats:
    n_requested: int
    n_downdated_by_layer: dict[int, int]
    n_guard_skips_by_layer: dict[int, int]
    min_denom_by_layer: dict[int, float | None]
    n_traces_unwritten: int


@torch.no_grad()
def batched_lru_evict(
    model,
    cov_states: dict[int, Float64CovarianceState],
    evict_ids: Sequence[int],
    layers: Sequence[int],
    trace_store: Rank1TraceStore | None = None,
    downdate_alpha: float = 1.0,
    downdate_guard_eps: float = 1e-6,
    trace_eta: float = 1.0,
    active_trace: bool = True,
) -> EvictionBatchStats:
    """Perform batched coordinated float64 P_inv downdating + optional rank-1 trace unwrite.

    Designed to run right before a C4 Sleep cycle so Sleep immediately heals any residual
    perpendicular compensation left behind by the unwound traces.
    """
    n_downdated: dict[int, int] = {}
    n_skips: dict[int, int] = {}
    min_denoms: dict[int, float | None] = {}

    for l in layers:
        res: DowndateResult = cov_states[l].downdate_by_ids(
            evict_ids,
            guard_eps=downdate_guard_eps,
            damping_alpha=downdate_alpha,
        )
        n_downdated[l] = len(res.downdated_ids)
        n_skips[l] = len(res.skipped_guard_ids)
        min_denoms[l] = res.min_denom

    n_unwritten = 0
    if active_trace and trace_store is not None and evict_ids:
        n_unwritten = trace_store.unwrite_ids(model, evict_ids, eta=trace_eta)
    elif trace_store is not None:
        # Clean up stored traces even in passive mode so memory stays bounded.
        for eid in evict_ids:
            trace_store.pop(eid)

    return EvictionBatchStats(
        n_requested=len(evict_ids),
        n_downdated_by_layer=n_downdated,
        n_guard_skips_by_layer=n_skips,
        min_denom_by_layer=min_denoms,
        n_traces_unwritten=n_unwritten,
    )
