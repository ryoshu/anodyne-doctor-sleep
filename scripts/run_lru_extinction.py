"""Part 2: Active Forgetting — Rolling LRU Extinction (B = 4,000, Rolling Window K = 1,000).

Compares 3 conditions on `mlp.down_proj` (layers 6-10) with C4 Sleep every 250 edits:
  1. `no_eviction`      : Standard fixed-dense Wake-Sleep baseline (floor creeps)
  2. `lru_precond_only` : Batched coordinated float64 P_t downdating only (passive reclamation)
  3. `lru_active_trace` : Coordinated P_t downdating + damped rank-1 trace subtraction `-eta * dW_i`

Audits both active-window retention (latest K=1,000) and surgical extinction on evicted facts
(stale recall, base top-1 restoration, and KL(p_0 || p_t) on evicted prompts).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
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
    batched_lru_evict,
    restore_layer_weights,
    run_sleep_sft,
    snapshot_layer_weights,
    train_wake_lora_step,
)
from src.eval import (
    collect_base_logprobs,
    collect_prompt_base_states,
    eval_arc_easy,
    eval_evicted_extinction,
    eval_kl_vs_base,
    eval_ppl,
    score_fact_subset,
)
from src.memory import LRUQueue, Rank1TraceStore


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
def _eval_lru_state(
    model,
    tokenizer,
    edit_facts,
    step: int,
    window_k: int,
    reg_facts,
    wt2_val_chunks,
    c4_val_chunks,
    kl_chunks,
    kl_base_lps,
    arc_questions,
    evicted_first50_base,
    device: torch.device,
    eval_arc: bool,
    eval_full_window: bool,
) -> dict:
    """Evaluate active-window recall, evicted-fact surgical extinction, and general fluency."""
    win_start = max(0, step - window_k)
    active_facts = edit_facts[win_start:step]
    n_active = len(active_facts)

    oldest50 = active_facts[: min(50, n_active)]
    newest50 = active_facts[max(0, n_active - 50) :]
    mid_start = max(0, (n_active // 2) - 25)
    mid50 = active_facts[mid_start : mid_start + 50] if n_active >= 150 else []

    old_acc, _ = score_fact_subset(model, tokenizer, oldest50, device, eval_paraphrase=False)
    new_acc, _ = score_fact_subset(model, tokenizer, newest50, device, eval_paraphrase=False)
    mid_acc = (
        score_fact_subset(model, tokenizer, mid50, device, eval_paraphrase=False)[0]
        if mid50
        else None
    )

    full_win_acc: float | None = None
    if eval_full_window and n_active > 0:
        win_stats = score_fact_recall(model, tokenizer, active_facts, device, batch_size=32)
        full_win_acc = sum(1 for s in win_stats.values() if s.recalled) / n_active

    evicted_first50 = None
    if step > window_k:
        evicted_first50 = eval_evicted_extinction(
            model=model,
            tokenizer=tokenizer,
            evicted_facts=edit_facts[:50],
            base_states=evicted_first50_base,
            device=device,
        )

    reg_stats = score_fact_recall(model, tokenizer, reg_facts, device, batch_size=32)
    regs = sum(1 for s in reg_stats.values() if not s.recalled)

    wt2_ppl = eval_ppl(model, wt2_val_chunks, device)
    c4_ppl = eval_ppl(model, c4_val_chunks, device)
    kl_vs_base = eval_kl_vs_base(model, kl_chunks, kl_base_lps, device)
    arc = eval_arc_easy(model, tokenizer, arc_questions, device) if (eval_arc and arc_questions) else None

    return {
        "B": step,
        "active_window_start": win_start,
        "active_window_size": n_active,
        "active_oldest50_acc": round(old_acc, 4),
        "active_mid50_acc": round(mid_acc, 4) if mid_acc is not None else None,
        "active_newest50_acc": round(new_acc, 4),
        "active_window_full_acc": round(full_win_acc, 4) if full_win_acc is not None else None,
        "evicted_first50": evicted_first50,
        "regs": regs,
        "n_reg": len(reg_facts),
        "wikitext_ppl": round(wt2_ppl, 3),
        "c4_ppl": round(c4_ppl, 3),
        "kl_vs_base": kl_vs_base,
        "arc_easy": round(arc, 4) if arc is not None else None,
    }


def run_lru_condition(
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
    evicted_first50_base,
    device: torch.device,
    window_k: int,
    sleep_interval: int,
    sleep_steps: int,
    sleep_rank: int,
    sleep_lr: float,
    wake_steps: int,
    wake_lr: float,
    sm_weight: float,
    ridge_lambda: float,
    downdate_alpha: float,
    trace_eta: float,
    seed: int,
    out_path: Path,
    base_metrics: dict,
    arc_every: int = 500,
    full_window_every: int = 1000,
) -> dict:
    """Run one Part 2 condition with batched LRU eviction right before each C4 Sleep cycle."""
    do_evict = condition in ("lru_precond_only", "lru_active_trace")
    active_trace = condition == "lru_active_trace"

    base_snap = snapshot_layer_weights(model, layers)
    cov_states = {
        l: Float64CovarianceState(covs[l], ridge_lambda=ridge_lambda, beta=1.0, track_keys=do_evict)
        for l in layers
    }
    gauges = {l: SpectralGauge(covs[l]) for l in layers}
    trace_store = Rank1TraceStore() if active_trace else None
    lru = LRUQueue(capacity=window_k)

    checkpoints: list[dict] = []
    window_rc_mean: list[float] = []
    baseline_rc_mean: float | None = None
    t0 = time.time()
    sleep_cycle_idx = 0

    def _save_progress() -> dict:
        payload = {
            "condition": condition,
            "layers": layers,
            "window_k": window_k,
            "n_edits_target": len(edit_facts),
            "sleep_interval": sleep_interval,
            "sleep_steps": sleep_steps,
            "downdate_alpha": downdate_alpha,
            "trace_eta": trace_eta,
            "sm_weight": sm_weight,
            "ridge_lambda": ridge_lambda,
            "seed": seed,
            "base_metrics": base_metrics,
            "baseline_r_c_mean": baseline_rc_mean,
            "elapsed_sec": round(time.time() - t0, 1),
            "checkpoints": checkpoints,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        return payload

    try:
        pbar = tqdm(enumerate(edit_facts, start=1), total=len(edit_facts), desc=f"Part 2 [{condition}]")
        for step, fact in pbar:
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
                trace_store=trace_store,
                edit_id=step,
                fact_seed=seed * 100_000 + step,
            )
            lru.push(step)
            window_rc_mean.append(info.r_c_mean)

            if step % sleep_interval == 0 or step == len(edit_facts):
                rc_mean = statistics.mean(window_rc_mean) if window_rc_mean else 0.0
                if baseline_rc_mean is None:
                    baseline_rc_mean = max(rc_mean, 1e-12)
                rc_rel = rc_mean / baseline_rc_mean

                # Batched LRU eviction right before C4 Sleep
                evict_stats_dict = None
                if do_evict:
                    evict_ids = lru.pop_excess()
                    if evict_ids:
                        ev_stats = batched_lru_evict(
                            model=model,
                            cov_states=cov_states,
                            evict_ids=evict_ids,
                            layers=layers,
                            trace_store=trace_store,
                            downdate_alpha=downdate_alpha,
                            trace_eta=trace_eta,
                            active_trace=active_trace,
                        )
                        evict_stats_dict = {
                            "n_requested": ev_stats.n_requested,
                            "n_downdated_by_layer": {str(k): v for k, v in ev_stats.n_downdated_by_layer.items()},
                            "n_guard_skips_by_layer": {str(k): v for k, v in ev_stats.n_guard_skips_by_layer.items()},
                            "min_denom_by_layer": {
                                str(k): (round(v, 6) if v is not None else None)
                                for k, v in ev_stats.min_denom_by_layer.items()
                            },
                            "n_traces_unwritten": ev_stats.n_traces_unwritten,
                        }

                do_arc = (step % arc_every == 0) or (step == len(edit_facts))
                do_full_win = (step % full_window_every == 0) or (step == len(edit_facts))

                pre_sleep = _eval_lru_state(
                    model=model,
                    tokenizer=tokenizer,
                    edit_facts=edit_facts,
                    step=step,
                    window_k=window_k,
                    reg_facts=reg_facts,
                    wt2_val_chunks=wt2_val_chunks,
                    c4_val_chunks=c4_val_chunks,
                    kl_chunks=kl_chunks,
                    kl_base_lps=kl_base_lps,
                    arc_questions=arc_questions,
                    evicted_first50_base=evicted_first50_base,
                    device=device,
                    eval_arc=False,
                    eval_full_window=False,
                )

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

                post_sleep = _eval_lru_state(
                    model=model,
                    tokenizer=tokenizer,
                    edit_facts=edit_facts,
                    step=step,
                    window_k=window_k,
                    reg_facts=reg_facts,
                    wt2_val_chunks=wt2_val_chunks,
                    c4_val_chunks=c4_val_chunks,
                    kl_chunks=kl_chunks,
                    kl_base_lps=kl_base_lps,
                    arc_questions=arc_questions,
                    evicted_first50_base=evicted_first50_base,
                    device=device,
                    eval_arc=do_arc,
                    eval_full_window=do_full_win,
                )

                mem = _mem_stats()
                ckpt = {
                    "step": step,
                    "sleep_cycle": sleep_cycle_idx,
                    "wake_r_c_mean": round(rc_mean, 6),
                    "wake_r_c_rel": round(rc_rel, 4),
                    "eviction": evict_stats_dict,
                    "trace_store_mb": round(trace_store.memory_bytes() / (1024 ** 2), 2) if trace_store else 0.0,
                    "pre_sleep": pre_sleep,
                    "post_sleep": post_sleep,
                    "memory": mem,
                    "elapsed_sec": round(time.time() - t0, 1),
                }
                checkpoints.append(ckpt)
                _save_progress()

                stale_str = (
                    f"{post_sleep['evicted_first50']['stale_recall']*100:.0f}%"
                    if post_sleep["evicted_first50"] is not None
                    else "--"
                )
                pbar.set_postfix(
                    ppl=f"{pre_sleep['wikitext_ppl']:.2f}->{post_sleep['wikitext_ppl']:.2f}",
                    kl=f"{post_sleep['kl_vs_base']:.3f}",
                    stale=stale_str,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 2: Rolling LRU Extinction (K=1,000, B=4,000)")
    parser.add_argument("--model", type=str, default="unsloth/Llama-3.2-3B")
    parser.add_argument("--layers", nargs="+", type=int, default=[6, 7, 8, 9, 10])
    parser.add_argument("--n-edits", type=int, default=4000)
    parser.add_argument("--window-k", type=int, default=1000)
    parser.add_argument("--sleep-interval", type=int, default=250)
    parser.add_argument("--sleep-steps", type=int, default=50)
    parser.add_argument("--sleep-rank", type=int, default=8)
    parser.add_argument("--sleep-lr", type=float, default=2e-4)
    parser.add_argument("--wake-steps", type=int, default=5)
    parser.add_argument("--wake-lr", type=float, default=5e-3)
    parser.add_argument("--sm-weight", type=float, default=0.05)
    parser.add_argument("--ridge-lambda", type=float, default=1e-1)
    parser.add_argument("--downdate-alpha", type=float, default=1.0)
    parser.add_argument("--trace-eta", type=float, default=1.0)
    parser.add_argument("--arc-every", type=int, default=500)
    parser.add_argument("--full-window-every", type=int, default=1000)
    parser.add_argument("--n-arc", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["lru_precond_only", "lru_active_trace"],
        choices=["no_eviction", "lru_precond_only", "lru_active_trace"],
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/llama3b"))
    parser.add_argument("--fallback-cov-dir", type=Path, default=Path("../wake-sleep-scaling/cache/llama3b"))
    parser.add_argument(
        "--sibling-split-dir",
        type=Path,
        default=Path("../platos-weight-space/cache/qwen7b_llama3b"),
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results/part2_lru_extinction"))
    args = parser.parse_args()

    device = get_device()
    print(
        f"Using device: {device} | model: {args.model} | B={args.n_edits} | K={args.window_k} | "
        f"conditions={args.conditions}"
    )

    model, tokenizer = load_model_and_tokenizer(args.model, device=device)

    fallback_dir = args.fallback_cov_dir if args.fallback_cov_dir.exists() else None
    covs = compute_or_load_key_covariance(
        model=model,
        tokenizer=tokenizer,
        layers=args.layers,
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
    evicted_first50_base = collect_prompt_base_states(model, tokenizer, edit_facts[:50], device)

    base_metrics = {
        "wikitext_ppl": round(eval_ppl(model, wt2_val_chunks, device), 3),
        "c4_ppl": round(eval_ppl(model, c4_val_chunks, device), 3),
        "arc_easy": round(eval_arc_easy(model, tokenizer, arc_questions, device), 4),
    }
    print(f"Base metrics: {base_metrics}")

    for cond in args.conditions:
        out_path = args.results_dir / f"{cond}_K{args.window_k}_B{args.n_edits}_a{args.downdate_alpha}_eta{args.trace_eta}_seed{args.seed}.json"
        print(f"\n=== Running {cond} -> {out_path} ===")
        run_lru_condition(
            condition=cond,
            layers=args.layers,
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
            evicted_first50_base=evicted_first50_base,
            device=device,
            window_k=args.window_k,
            sleep_interval=args.sleep_interval,
            sleep_steps=args.sleep_steps,
            sleep_rank=args.sleep_rank,
            sleep_lr=args.sleep_lr,
            wake_steps=args.wake_steps,
            wake_lr=args.wake_lr,
            sm_weight=args.sm_weight,
            ridge_lambda=args.ridge_lambda,
            downdate_alpha=args.downdate_alpha,
            trace_eta=args.trace_eta,
            seed=args.seed,
            out_path=out_path,
            base_metrics=base_metrics,
            arc_every=args.arc_every,
            full_window_every=args.full_window_every,
        )


if __name__ == "__main__":
    main()
