"""Part 3: Capacity-Gated Neurogenesis (B = 4,000, Unbounded Retention).

Uses the unlabeled intrinsic saturation thermostat from Part 1 (incremental post-Sleep KL drift
and/or relative incoming Wake R_C) to allocate new parameter capacity *only* when the active
dense low-variance tail saturates.

Compares 3 conditions on `unsloth/Llama-3.2-3B` (B = 4,000, C4 Sleep every 250 edits):
  1. `layer_escalation`      : Disjoint 5-layer MLP bands (6-10 -> 11-15 -> 16-20 -> 21-25),
                               zero routing overhead, Sleep restricted to the active band.
  2. `routed_neurogenesis`   : Freeze saturated 6-10 delta as SVD-compressed LoRA tier +
                               entry-layer key-bank router with abstention, reset active buffer.
  3. `fixed_schedule_routed` : Naive fixed-schedule routed expansion every 500 edits (baseline).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import psutil
import torch
from tqdm import tqdm

from src.covariance import Float64CovarianceState, SpectralGauge, compute_or_load_key_covariance
from src.data import (
    get_device,
    load_arc_easy,
    load_c4_chunks,
    load_counterfact,
    load_model_and_tokenizer,
    load_regression_and_unseen_facts,
    load_wikitext_chunks,
    score_fact_recall,
)
from src.editors import (
    compute_accumulated_deltas,
    restore_layer_weights,
    run_sleep_sft,
    snapshot_layer_weights,
    train_wake_lora_step,
)
from src.eval import (
    collect_base_logprobs,
    eval_arc_easy,
    eval_kl_vs_base,
    eval_ppl,
    score_fact_subset,
)
from src.memory import FrozenLoRATier, KeyBankTierRouter, LayerBandManager


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _mem_stats() -> dict[str, float]:
    rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    stats = {"rss_gb": round(rss_gb, 2)}
    if torch.backends.mps.is_available():
        stats["mps_alloc_gb"] = round(torch.mps.current_allocated_memory() / (1024 ** 3), 2)
        stats["mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / (1024 ** 3), 2)
    elif torch.cuda.is_available():
        stats["cuda_alloc_gb"] = round(torch.cuda.memory_allocated() / (1024 ** 3), 2)
    return stats


@torch.no_grad()
def _eval_neurogenesis_state(
    model,
    tokenizer,
    edit_facts,
    step: int,
    reg_facts,
    wt2_val_chunks,
    c4_val_chunks,
    kl_chunks,
    kl_base_lps,
    arc_questions,
    device: torch.device,
    router: KeyBankTierRouter | None,
    eval_arc: bool,
) -> dict:
    """Evaluate all eras (Old50, Q1, Mid50, Q3, New50), general fluency, and router abstention."""
    if router is not None:
        router.enabled = True
        router.reset_stats()

    edited = edit_facts[:step]
    old50 = edited[: min(50, step)]
    new50 = edited[max(0, step - 50) :]
    old_acc, _ = score_fact_subset(model, tokenizer, old50, device, eval_paraphrase=False)
    new_acc = (
        old_acc
        if step <= 50
        else score_fact_subset(model, tokenizer, new50, device, eval_paraphrase=False)[0]
    )

    mid_acc: float | None = None
    if step >= 1025:
        mid_start = max(0, (step // 2) - 25)
        mid_acc, _ = score_fact_subset(
            model, tokenizer, edited[mid_start : mid_start + 50], device, eval_paraphrase=False
        )

    era_accs: dict[str, float] = {}
    for era_start in range(0, step, 1000):
        era_slice = edited[era_start : min(era_start + 50, step)]
        if era_slice:
            acc, _ = score_fact_subset(model, tokenizer, era_slice, device, eval_paraphrase=False)
            era_accs[f"era_{era_start}_{era_start+50}"] = round(acc, 4)

    fact_router_stats = None
    if router is not None:
        fact_router_stats = {
            "calls": router.n_calls,
            "abstained": router.n_abstained,
            "routed_by_tier": dict(router.n_routed_by_tier),
        }
        router.reset_stats()

    reg_stats = score_fact_recall(model, tokenizer, reg_facts, device, batch_size=32)
    regs = sum(1 for s in reg_stats.values() if not s.recalled)

    wt2_ppl = eval_ppl(model, wt2_val_chunks, device)
    c4_ppl = eval_ppl(model, c4_val_chunks, device)
    kl_vs_base = eval_kl_vs_base(model, kl_chunks, kl_base_lps, device)

    general_router_stats = None
    if router is not None:
        general_router_stats = {
            "calls": router.n_calls,
            "abstained": router.n_abstained,
            "abstention_rate": round(router.n_abstained / max(router.n_calls, 1), 4),
            "routed_by_tier": dict(router.n_routed_by_tier),
        }

    arc = eval_arc_easy(model, tokenizer, arc_questions, device) if (eval_arc and arc_questions) else None

    if router is not None:
        router.enabled = False

    return {
        "B": step,
        "old50_acc": round(old_acc, 4),
        "mid50_acc": round(mid_acc, 4) if mid_acc is not None else None,
        "new50_acc": round(new_acc, 4),
        "era_accs": era_accs,
        "regs": regs,
        "n_reg": len(reg_facts),
        "wikitext_ppl": round(wt2_ppl, 3),
        "c4_ppl": round(c4_ppl, 3),
        "kl_vs_base": kl_vs_base,
        "arc_easy": round(arc, 4) if arc is not None else None,
        "fact_router_stats": fact_router_stats,
        "general_router_stats": general_router_stats,
    }


def run_layer_escalation(
    bands: list[list[int]],
    model,
    tokenizer,
    edit_facts,
    reg_facts,
    covs: dict[int, torch.Tensor],
    wt2_val_chunks,
    c4_train_chunks,
    c4_val_chunks,
    kl_chunks,
    kl_base_lps,
    arc_questions,
    device: torch.device,
    sleep_interval: int,
    sleep_steps: int,
    sleep_rank: int,
    sleep_lr: float,
    wake_steps: int,
    wake_lr: float,
    sm_weight: float,
    ridge_lambda: float,
    kl_threshold: float,
    rc_threshold: float,
    min_edits_per_tier: int,
    seed: int,
    out_path: Path,
    base_metrics: dict,
    arc_every: int = 500,
) -> dict:
    """Zero-overhead disjoint layer-band escalation triggered by intrinsic saturation."""
    all_layers = sorted({l for b in bands for l in b})
    base_snap = snapshot_layer_weights(model, all_layers)
    mgr = LayerBandManager(bands)

    def _init_band(layers: list[int]):
        cs = {l: Float64CovarianceState(covs[l], ridge_lambda=ridge_lambda, beta=1.0, track_keys=False) for l in layers}
        gs = {l: SpectralGauge(covs[l]) for l in layers}
        return cs, gs

    cov_states, gauges = _init_band(mgr.active_layers)
    checkpoints: list[dict] = []
    window_rc_mean: list[float] = []
    band_baseline_rc: float | None = None
    tier_start_kl: float = 0.0
    edits_in_tier: int = 0
    sleep_cycle_idx = 0
    t0 = time.time()

    def _save_progress() -> dict:
        payload = {
            "condition": "layer_escalation",
            "bands": bands,
            "n_edits_target": len(edit_facts),
            "kl_threshold": kl_threshold,
            "rc_threshold": rc_threshold,
            "min_edits_per_tier": min_edits_per_tier,
            "n_tiers_used": mgr.active_idx + 1,
            "escalation_history": mgr.escalation_history,
            "seed": seed,
            "base_metrics": base_metrics,
            "elapsed_sec": round(time.time() - t0, 1),
            "checkpoints": checkpoints,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        return payload

    try:
        pbar = tqdm(enumerate(edit_facts, start=1), total=len(edit_facts), desc="Part 3 [layer_escalation]")
        for step, fact in pbar:
            active_layers = mgr.active_layers
            info = train_wake_lora_step(
                model=model,
                tokenizer=tokenizer,
                fact=fact,
                layers=active_layers,
                device=device,
                cov_states=cov_states,
                spectral_gauges=gauges,
                steps=wake_steps,
                lr=wake_lr,
                sm_weight=sm_weight,
                online_update=True,
                edit_id=step,
                fact_seed=seed * 100_000 + step,
            )
            window_rc_mean.append(info.r_c_mean)
            edits_in_tier += 1

            if step % sleep_interval == 0 or step == len(edit_facts):
                rc_mean = statistics.mean(window_rc_mean) if window_rc_mean else 0.0
                if band_baseline_rc is None:
                    band_baseline_rc = max(rc_mean, 1e-12)
                rc_rel = rc_mean / band_baseline_rc

                run_sleep_sft(
                    model=model,
                    sft_chunks=c4_train_chunks,
                    layers=active_layers,
                    device=device,
                    steps=sleep_steps,
                    rank=sleep_rank,
                    lr=sleep_lr,
                    chunk_offset=sleep_cycle_idx * sleep_steps,
                    seed=seed * 1000 + sleep_cycle_idx,
                )
                sleep_cycle_idx += 1

                do_arc = (step % arc_every == 0) or (step == len(edit_facts))
                post_metrics = _eval_neurogenesis_state(
                    model=model,
                    tokenizer=tokenizer,
                    edit_facts=edit_facts,
                    step=step,
                    reg_facts=reg_facts,
                    wt2_val_chunks=wt2_val_chunks,
                    c4_val_chunks=c4_val_chunks,
                    kl_chunks=kl_chunks,
                    kl_base_lps=kl_base_lps,
                    arc_questions=arc_questions,
                    device=device,
                    router=None,
                    eval_arc=do_arc,
                )

                delta_kl = post_metrics["kl_vs_base"] - tier_start_kl
                triggered_reason = None
                if step < len(edit_facts) and edits_in_tier >= min_edits_per_tier and mgr.can_escalate:
                    if delta_kl >= kl_threshold:
                        triggered_reason = f"delta_kl={delta_kl:.3f}>={kl_threshold}"
                    elif rc_rel >= rc_threshold:
                        triggered_reason = f"rc_rel={rc_rel:.2f}x>={rc_threshold}x"

                mem = _mem_stats()
                ckpt = {
                    "step": step,
                    "sleep_cycle": sleep_cycle_idx,
                    "active_band_idx": mgr.active_idx,
                    "active_layers": list(active_layers),
                    "edits_in_tier": edits_in_tier,
                    "wake_r_c_mean": round(rc_mean, 6),
                    "wake_r_c_rel": round(rc_rel, 4),
                    "delta_kl_in_tier": round(delta_kl, 5),
                    "triggered_escalation": triggered_reason,
                    "post_sleep": post_metrics,
                    "memory": mem,
                    "elapsed_sec": round(time.time() - t0, 1),
                }
                checkpoints.append(ckpt)

                if triggered_reason is not None:
                    for st in cov_states.values():
                        st.release()
                    del cov_states, gauges
                    _free()
                    new_layers = mgr.escalate(step=step, reason=triggered_reason)
                    cov_states, gauges = _init_band(new_layers)
                    band_baseline_rc = None
                    tier_start_kl = post_metrics["kl_vs_base"]
                    edits_in_tier = 0
                    print(f"\n[Step {step}] Escalated -> band {mgr.active_idx} {new_layers} ({triggered_reason})")

                _save_progress()
                pbar.set_postfix(
                    band=mgr.active_idx,
                    ppl=f"{post_metrics['wikitext_ppl']:.2f}",
                    kl=f"{post_metrics['kl_vs_base']:.3f}",
                    old50=f"{post_metrics['old50_acc']*100:.0f}%",
                    rss=f"{mem['rss_gb']:.1f}G",
                )
                window_rc_mean.clear()
                _free()

        return _save_progress()
    finally:
        restore_layer_weights(model, base_snap)
        for st in cov_states.values():
            st.release()
        del cov_states, gauges, base_snap
        _free()


def run_routed_neurogenesis(
    condition: str,
    layers: list[int],
    model,
    tokenizer,
    edit_facts,
    reg_facts,
    covs: dict[int, torch.Tensor],
    wt2_val_chunks,
    c4_train_chunks,
    c4_val_chunks,
    kl_chunks,
    kl_base_lps,
    arc_questions,
    device: torch.device,
    sleep_interval: int,
    sleep_steps: int,
    sleep_rank: int,
    sleep_lr: float,
    wake_steps: int,
    wake_lr: float,
    sm_weight: float,
    ridge_lambda: float,
    kl_threshold: float,
    rc_threshold: float,
    min_edits_per_tier: int,
    fixed_interval: int | None,
    max_frozen_tiers: int,
    tier_svd_rank: int,
    route_threshold: float,
    seed: int,
    out_path: Path,
    base_metrics: dict,
    arc_every: int = 500,
    checkpoint_audit: Callable[[int, KeyBankTierRouter], dict] | None = None,
    keys_per_tier: int | None = None,
    fill_tier_budget: bool = False,
    freeze_warning: Callable[[float, float | None], str | None] | None = None,
) -> dict:
    """Key-bank routed parallel SVD-LoRA tiers with abstention + active dense buffer reset."""
    base_snap = snapshot_layer_weights(model, layers)
    router = KeyBankTierRouter(layers=layers, abstention_threshold=route_threshold)
    router.enabled = False
    router.attach(model)

    def _init_cov():
        return {l: Float64CovarianceState(covs[l], ridge_lambda=ridge_lambda, beta=1.0, track_keys=False) for l in layers}

    cov_states = _init_cov()
    gauges = {l: SpectralGauge(covs[l]) for l in layers}

    checkpoints: list[dict] = []
    tier_events: list[dict] = []
    window_rc_mean: list[float] = []
    tier_entry_keys: list[torch.Tensor] = []
    tier_edit_ids: list[int] = []
    tier_baseline_rc: float | None = None
    previous_tier_kl: float | None = None
    edits_in_tier = 0
    sleep_cycle_idx = 0
    entry_l = layers[0]
    t0 = time.time()

    def _save_progress() -> dict:
        payload = {
            "condition": condition,
            "layers": layers,
            "n_edits_target": len(edit_facts),
            "kl_threshold": kl_threshold,
            "rc_threshold": rc_threshold,
            "min_edits_per_tier": min_edits_per_tier,
            "fixed_interval": fixed_interval,
            "tier_svd_rank": tier_svd_rank,
            "route_threshold": route_threshold,
            "keys_per_tier": keys_per_tier,
            "fill_tier_budget": fill_tier_budget,
            "n_frozen_tiers": len(router.tiers),
            "n_total_tiers": len(router.tiers) + 1,
            "tier_events": tier_events,
            "seed": seed,
            "base_metrics": base_metrics,
            "elapsed_sec": round(time.time() - t0, 1),
            "checkpoints": checkpoints,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        return payload

    try:
        pbar = tqdm(enumerate(edit_facts, start=1), total=len(edit_facts), desc=f"Part 3 [{condition}]")
        for step, fact in pbar:
            router.enabled = False
            info = train_wake_lora_step(
                model=model,
                tokenizer=tokenizer,
                fact=fact,
                layers=layers,
                device=device,
                cov_states=cov_states,
                spectral_gauges=gauges,
                steps=wake_steps,
                lr=wake_lr,
                sm_weight=sm_weight,
                online_update=True,
                edit_id=step,
                fact_seed=seed * 100_000 + step,
            )
            window_rc_mean.append(info.r_c_mean)
            if entry_l in info.keys:
                tier_entry_keys.append(info.keys[entry_l].clone())
                tier_edit_ids.append(step)
            edits_in_tier += 1

            if step % sleep_interval == 0 or step == len(edit_facts):
                rc_mean = statistics.mean(window_rc_mean) if window_rc_mean else 0.0
                if tier_baseline_rc is None:
                    tier_baseline_rc = max(rc_mean, 1e-12)
                rc_rel = rc_mean / tier_baseline_rc

                router.enabled = False
                run_sleep_sft(
                    model=model,
                    sft_chunks=c4_train_chunks,
                    layers=layers,
                    device=device,
                    steps=sleep_steps,
                    rank=sleep_rank,
                    lr=sleep_lr,
                    chunk_offset=sleep_cycle_idx * sleep_steps,
                    seed=seed * 1000 + sleep_cycle_idx,
                )
                sleep_cycle_idx += 1

                do_arc = (step % arc_every == 0) or (step == len(edit_facts))
                post_metrics = _eval_neurogenesis_state(
                    model=model,
                    tokenizer=tokenizer,
                    edit_facts=edit_facts,
                    step=step,
                    reg_facts=reg_facts,
                    wt2_val_chunks=wt2_val_chunks,
                    c4_val_chunks=c4_val_chunks,
                    kl_chunks=kl_chunks,
                    kl_base_lps=kl_base_lps,
                    arc_questions=arc_questions,
                    device=device,
                    router=router,
                    eval_arc=do_arc,
                )

                triggered_reason = None
                if step < len(edit_facts) and len(router.tiers) < max_frozen_tiers:
                    if fixed_interval is not None:
                        if edits_in_tier >= fixed_interval:
                            triggered_reason = f"fixed_schedule={fixed_interval}"
                    elif edits_in_tier >= min_edits_per_tier:
                        if freeze_warning is not None:
                            triggered_reason = freeze_warning(post_metrics["kl_vs_base"], previous_tier_kl)
                        elif post_metrics["kl_vs_base"] >= kl_threshold:
                            triggered_reason = f"kl={post_metrics['kl_vs_base']:.3f}>={kl_threshold}"
                        elif rc_rel >= rc_threshold:
                            triggered_reason = f"rc_rel={rc_rel:.2f}x>={rc_threshold}x"
                        if triggered_reason is None and fill_tier_budget:
                            remaining_after = max_frozen_tiers - len(router.tiers) - 1
                            latest = len(edit_facts) - sleep_interval - remaining_after * min_edits_per_tier
                            if step >= latest:
                                triggered_reason = "tier_budget_deadline"

                mem = _mem_stats()
                ckpt = {
                    "step": step,
                    "sleep_cycle": sleep_cycle_idx,
                    "n_frozen_tiers": len(router.tiers),
                    "edits_in_tier": edits_in_tier,
                    "wake_r_c_mean": round(rc_mean, 6),
                    "wake_r_c_rel": round(rc_rel, 4),
                    "triggered_neurogenesis": triggered_reason,
                    "post_sleep": post_metrics,
                    "memory": mem,
                    "elapsed_sec": round(time.time() - t0, 1),
                }
                if do_arc and checkpoint_audit is not None:
                    ckpt["functional_audit"] = checkpoint_audit(step, router)
                checkpoints.append(ckpt)
                previous_tier_kl = post_metrics["kl_vs_base"]

                if triggered_reason is not None:
                    deltas = compute_accumulated_deltas(model, base_snap)
                    tier_id = len(router.tiers)
                    if keys_per_tier is None:
                        key_indices = range(len(tier_entry_keys))
                    else:
                        key_indices = sorted(random.Random(seed + tier_id).sample(
                            range(len(tier_entry_keys)), keys_per_tier,
                        ))
                    tier = FrozenLoRATier.from_weight_deltas(
                        tier_id=tier_id,
                        deltas=deltas,
                        entry_keys=[tier_entry_keys[i] for i in key_indices],
                        rank=tier_svd_rank,
                        edit_ids=[tier_edit_ids[i] for i in key_indices],
                    )
                    router.add_tier(tier)
                    tier_events.append(
                        {
                            "step": step,
                            "tier_id": tier_id,
                            "n_edits_frozen": len(tier_edit_ids),
                            "n_keys": len(tier.edit_ids),
                            "reason": triggered_reason,
                            "svd_energy_retained": {str(k): round(v, 4) for k, v in tier.svd_energy_retained.items()},
                        }
                    )

                    # Reset active dense buffer & P_t back to base W_0, P_0
                    restore_layer_weights(model, base_snap)
                    for st in cov_states.values():
                        st.release()
                    del cov_states, deltas
                    _free()
                    cov_states = _init_cov()
                    tier_entry_keys.clear()
                    tier_edit_ids.clear()
                    tier_baseline_rc = None
                    previous_tier_kl = None
                    edits_in_tier = 0
                    print(
                        f"\n[Step {step}] Froze Tier {tier_id} ({tier_events[-1]['n_edits_frozen']} edits, "
                        f"SVD energy={list(tier_events[-1]['svd_energy_retained'].values())[0]:.3f}, {triggered_reason})"
                    )

                _save_progress()
                pbar.set_postfix(
                    tiers=len(router.tiers) + 1,
                    ppl=f"{post_metrics['wikitext_ppl']:.2f}",
                    kl=f"{post_metrics['kl_vs_base']:.3f}",
                    old50=f"{post_metrics['old50_acc']*100:.0f}%",
                    rss=f"{mem['rss_gb']:.1f}G",
                )
                window_rc_mean.clear()
                _free()

        return _save_progress()
    finally:
        router.detach()
        restore_layer_weights(model, base_snap)
        for st in cov_states.values():
            st.release()
        del cov_states, gauges, base_snap
        _free()


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 3: Capacity-Gated Neurogenesis (B = 4,000)")
    parser.add_argument("--model", type=str, default="unsloth/Llama-3.2-3B")
    parser.add_argument("--n-edits", type=int, default=4000)
    parser.add_argument("--sleep-interval", type=int, default=250)
    parser.add_argument("--sleep-steps", type=int, default=50)
    parser.add_argument("--sleep-rank", type=int, default=8)
    parser.add_argument("--sleep-lr", type=float, default=2e-4)
    parser.add_argument("--wake-steps", type=int, default=5)
    parser.add_argument("--wake-lr", type=float, default=5e-3)
    parser.add_argument("--sm-weight", type=float, default=0.05)
    parser.add_argument("--ridge-lambda", type=float, default=1e-1)
    parser.add_argument("--kl-threshold", type=float, default=0.22)
    parser.add_argument("--rc-threshold", type=float, default=1.22)
    parser.add_argument("--min-edits-per-tier", type=int, default=500)
    parser.add_argument("--tier-svd-rank", type=int, default=256)
    parser.add_argument("--route-threshold", type=float, default=0.85)
    parser.add_argument("--max-frozen-tiers", type=int, default=8)
    parser.add_argument("--arc-every", type=int, default=500)
    parser.add_argument("--n-arc", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["routed_neurogenesis", "layer_escalation", "fixed_schedule_routed"],
        choices=["routed_neurogenesis", "layer_escalation", "fixed_schedule_routed"],
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/llama3b"))
    parser.add_argument("--fallback-cov-dir", type=Path, default=Path("../wake-sleep-scaling/cache/llama3b"))
    parser.add_argument(
        "--sibling-split-dir",
        type=Path,
        default=Path("../platos-weight-space/cache/qwen7b_llama3b"),
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results/part3_neurogenesis"))
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device} | model: {args.model} | B={args.n_edits} | conditions={args.conditions}")

    model, tokenizer = load_model_and_tokenizer(args.model, device=device)

    escalation_bands = [
        list(range(6, 11)),   # Band 0: 6-10
        list(range(11, 16)),  # Band 1: 11-15
        list(range(16, 21)),  # Band 2: 16-20
        list(range(21, 26)),  # Band 3: 21-25
    ]
    needed_layers = set(range(6, 11))
    if "layer_escalation" in args.conditions:
        for b in escalation_bands:
            needed_layers.update(b)

    fallback_dir = args.fallback_cov_dir if args.fallback_cov_dir.exists() else None
    covs = compute_or_load_key_covariance(
        model=model,
        tokenizer=tokenizer,
        layers=sorted(needed_layers),
        device=device,
        cache_dir=args.cache_dir,
        fallback_cache_dir=fallback_dir,
    )

    all_cf = load_counterfact()
    sibling_dir = args.sibling_split_dir if args.sibling_split_dir.exists() else None
    reg_facts, edit_facts = load_regression_and_unseen_facts(
        all_cf=all_cf,
        n_edits=args.n_edits,
        n_reg=100,
        seed=args.seed,
        sibling_cache_dir=sibling_dir,
        cache_path=args.cache_dir / f"cf_splits_seed{args.seed}.json",
        model=model,
        tokenizer=tokenizer,
        device=device,
    )
    print(f"Loaded {len(edit_facts)} unseen edits and {len(reg_facts)} regression facts.")

    wt2_val_chunks = load_wikitext_chunks(tokenizer, split="validation", n_chunks=64, seq_len=128)
    n_c4_train = max(800, (args.n_edits // args.sleep_interval + 2) * args.sleep_steps)
    c4_train_chunks, c4_val_chunks = load_c4_chunks(
        tokenizer,
        n_train=n_c4_train,
        n_val=64,
        seq_len=128,
        cache_path=args.cache_dir / "c4_chunks.pt",
    )
    kl_chunks = wt2_val_chunks[:32]
    kl_base_lps = collect_base_logprobs(model, kl_chunks, device)
    arc_questions = load_arc_easy(n_questions=args.n_arc, seed=args.seed)

    base_metrics = {
        "wikitext_ppl": round(eval_ppl(model, wt2_val_chunks, device), 3),
        "c4_ppl": round(eval_ppl(model, c4_val_chunks, device), 3),
        "arc_easy": round(eval_arc_easy(model, tokenizer, arc_questions, device), 4),
    }
    print(f"Base metrics: {base_metrics}")

    for cond in args.conditions:
        out_path = args.results_dir / f"{cond}_B{args.n_edits}_seed{args.seed}.json"
        print(f"\n=== Running {cond} -> {out_path} ===")
        if cond == "layer_escalation":
            run_layer_escalation(
                bands=escalation_bands,
                model=model,
                tokenizer=tokenizer,
                edit_facts=edit_facts,
                reg_facts=reg_facts,
                covs=covs,
                wt2_val_chunks=wt2_val_chunks,
                c4_train_chunks=c4_train_chunks,
                c4_val_chunks=c4_val_chunks,
                kl_chunks=kl_chunks,
                kl_base_lps=kl_base_lps,
                arc_questions=arc_questions,
                device=device,
                sleep_interval=args.sleep_interval,
                sleep_steps=args.sleep_steps,
                sleep_rank=args.sleep_rank,
                sleep_lr=args.sleep_lr,
                wake_steps=args.wake_steps,
                wake_lr=args.wake_lr,
                sm_weight=args.sm_weight,
                ridge_lambda=args.ridge_lambda,
                kl_threshold=args.kl_threshold,
                rc_threshold=args.rc_threshold,
                min_edits_per_tier=args.min_edits_per_tier,
                seed=args.seed,
                out_path=out_path,
                base_metrics=base_metrics,
                arc_every=args.arc_every,
            )
        else:
            fixed_int = 500 if cond == "fixed_schedule_routed" else None
            run_routed_neurogenesis(
                condition=cond,
                layers=list(range(6, 11)),
                model=model,
                tokenizer=tokenizer,
                edit_facts=edit_facts,
                reg_facts=reg_facts,
                covs=covs,
                wt2_val_chunks=wt2_val_chunks,
                c4_train_chunks=c4_train_chunks,
                c4_val_chunks=c4_val_chunks,
                kl_chunks=kl_chunks,
                kl_base_lps=kl_base_lps,
                arc_questions=arc_questions,
                device=device,
                sleep_interval=args.sleep_interval,
                sleep_steps=args.sleep_steps,
                sleep_rank=args.sleep_rank,
                sleep_lr=args.sleep_lr,
                wake_steps=args.wake_steps,
                wake_lr=args.wake_lr,
                sm_weight=args.sm_weight,
                ridge_lambda=args.ridge_lambda,
                kl_threshold=args.kl_threshold,
                rc_threshold=args.rc_threshold,
                min_edits_per_tier=args.min_edits_per_tier,
                fixed_interval=fixed_int,
                max_frozen_tiers=args.max_frozen_tiers,
                tier_svd_rank=args.tier_svd_rank,
                route_threshold=args.route_threshold,
                seed=args.seed,
                out_path=out_path,
                base_metrics=base_metrics,
                arc_every=args.arc_every,
            )


if __name__ == "__main__":
    main()
