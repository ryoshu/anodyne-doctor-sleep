"""Part 1: Empirical Saturation Laws & Multi-Cycle C4 Sleep (B = 4,000, L = 5 vs. L = 10).

Maps where fixed-dense Geometric Wake-Sleep saturates and tests whether incoming Wake
spectral ratio R_C (per-layer and mean) + post-Sleep KL(p_0 || p_t) serve as a reliable,
unlabeled saturation thermostat for Part 3 neurogenesis.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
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
)
from src.editors import (
    restore_layer_weights,
    run_sleep_sft,
    snapshot_layer_weights,
    train_wake_lora_step,
)
from src.eval import collect_base_logprobs, eval_arc_easy, eval_checkpoint, eval_ppl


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


def run_condition(
    name: str,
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
    seed: int,
    out_path: Path,
    base_metrics: dict,
    arc_every: int = 500,
    checkpoint_audit: Callable[[int], dict] | None = None,
) -> dict:
    """Run one saturation-law condition (`L=5` or `L=10`) with incremental JSON checkpointing."""
    base_snap = snapshot_layer_weights(model, layers)
    cov_states = {
        l: Float64CovarianceState(covs[l], ridge_lambda=ridge_lambda, beta=1.0, track_keys=False)
        for l in layers
    }
    gauges = {l: SpectralGauge(covs[l]) for l in layers}

    checkpoints: list[dict] = []
    window_rc_mean: list[float] = []
    window_rc_by_layer: dict[int, list[float]] = {l: [] for l in layers}
    baseline_rc_mean: float | None = None
    baseline_rc_by_layer: dict[int, float] | None = None

    t0 = time.time()
    sleep_cycle_idx = 0

    def _save_progress() -> dict:
        payload = {
            "condition": name,
            "layers": layers,
            "n_layers": len(layers),
            "n_edits_target": len(edit_facts),
            "sleep_interval": sleep_interval,
            "sleep_steps": sleep_steps,
            "sleep_rank": sleep_rank,
            "sleep_lr": sleep_lr,
            "wake_steps": wake_steps,
            "wake_lr": wake_lr,
            "sm_weight": sm_weight,
            "ridge_lambda": ridge_lambda,
            "seed": seed,
            "base_metrics": base_metrics,
            "baseline_r_c_mean": baseline_rc_mean,
            "baseline_r_c_by_layer": baseline_rc_by_layer,
            "elapsed_sec": round(time.time() - t0, 1),
            "checkpoints": checkpoints,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        return payload

    try:
        pbar = tqdm(enumerate(edit_facts, start=1), total=len(edit_facts), desc=f"Part 1 [{name}]")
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
                edit_id=step,
                fact_seed=seed * 100_000 + step,
            )
            window_rc_mean.append(info.r_c_mean)
            for l, val in info.r_c_by_layer.items():
                window_rc_by_layer[l].append(val)

            if step % sleep_interval == 0 or step == len(edit_facts):
                rc_mean = statistics.mean(window_rc_mean) if window_rc_mean else 0.0
                rc_per_layer = {
                    str(l): round(statistics.mean(vals), 6) if vals else 0.0
                    for l, vals in window_rc_by_layer.items()
                }
                if baseline_rc_mean is None:
                    baseline_rc_mean = max(rc_mean, 1e-12)
                    baseline_rc_by_layer = {k: max(v, 1e-12) for k, v in rc_per_layer.items()}

                rc_rel = rc_mean / baseline_rc_mean
                rc_rel_by_layer = {
                    k: round(v / baseline_rc_by_layer[k], 4) for k, v in rc_per_layer.items()
                }

                do_arc = (step % arc_every == 0) or (step == len(edit_facts))

                pre_metrics = eval_checkpoint(
                    model=model,
                    tokenizer=tokenizer,
                    edited_facts=edit_facts[:step],
                    reg_facts=reg_facts,
                    wt2_val_chunks=wt2_val_chunks,
                    c4_val_chunks=c4_val_chunks,
                    kl_chunks=kl_chunks,
                    kl_base_lps=kl_base_lps,
                    arc_questions=arc_questions,
                    device=device,
                    eval_arc=do_arc,
                    eval_paraphrase=False,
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

                post_metrics = eval_checkpoint(
                    model=model,
                    tokenizer=tokenizer,
                    edited_facts=edit_facts[:step],
                    reg_facts=reg_facts,
                    wt2_val_chunks=wt2_val_chunks,
                    c4_val_chunks=c4_val_chunks,
                    kl_chunks=kl_chunks,
                    kl_base_lps=kl_base_lps,
                    arc_questions=arc_questions,
                    device=device,
                    eval_arc=do_arc,
                    eval_paraphrase=False,
                )

                mem = _mem_stats()
                ckpt = {
                    "step": step,
                    "sleep_cycle": sleep_cycle_idx,
                    "wake_r_c_mean": round(rc_mean, 6),
                    "wake_r_c_rel": round(rc_rel, 4),
                    "wake_r_c_by_layer": rc_per_layer,
                    "wake_r_c_rel_by_layer": rc_rel_by_layer,
                    "pre_sleep": pre_metrics,
                    "post_sleep": post_metrics,
                    "memory": mem,
                    "elapsed_sec": round(time.time() - t0, 1),
                }
                if do_arc and checkpoint_audit is not None:
                    ckpt["functional_audit"] = checkpoint_audit(step)
                checkpoints.append(ckpt)
                _save_progress()

                pbar.set_postfix(
                    ppl=f"{pre_metrics['wikitext_ppl']:.2f}->{post_metrics['wikitext_ppl']:.2f}",
                    kl=f"{post_metrics['kl_vs_base']:.3f}",
                    rc_rel=f"{rc_rel:.2f}x",
                    rss=f"{mem['rss_gb']:.1f}G",
                )

                window_rc_mean.clear()
                for l in layers:
                    window_rc_by_layer[l].clear()
                _free()

        return _save_progress()
    finally:
        restore_layer_weights(model, base_snap)
        for st in cov_states.values():
            st.release()
        del cov_states, gauges, base_snap
        _free()


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 1: Empirical Saturation Laws & Multi-Cycle C4 Sleep")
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
    parser.add_argument("--arc-every", type=int, default=500)
    parser.add_argument("--n-arc", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conditions", nargs="+", default=["L5", "L10"], choices=["L5", "L10"])
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/llama3b"))
    parser.add_argument(
        "--fallback-cov-dir",
        type=Path,
        default=Path("../wake-sleep-scaling/cache/llama3b"),
    )
    parser.add_argument(
        "--sibling-split-dir",
        type=Path,
        default=Path("../platos-weight-space/cache/qwen7b_llama3b"),
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results/part1_capacity_law"))
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device} | model: {args.model} | B={args.n_edits} | conditions={args.conditions}")

    model, tokenizer = load_model_and_tokenizer(args.model, device=device)

    condition_layers = {
        "L5": list(range(6, 11)),   # layers 6-10
        "L10": list(range(4, 14)),  # layers 4-13
    }
    needed_layers = sorted({l for c in args.conditions for l in condition_layers[c]})

    fallback_dir = args.fallback_cov_dir if args.fallback_cov_dir.exists() else None
    covs = compute_or_load_key_covariance(
        model=model,
        tokenizer=tokenizer,
        layers=needed_layers,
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
        print(f"\n=== Running {cond} (layers {condition_layers[cond]}) -> {out_path} ===")
        run_condition(
            name=cond,
            layers=condition_layers[cond],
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
            seed=args.seed,
            out_path=out_path,
            base_metrics=base_metrics,
            arc_every=args.arc_every,
        )


if __name__ == "__main__":
    main()
