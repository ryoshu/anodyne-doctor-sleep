"""Part 5: Noisy Sleep and Synaptic Homeostasis without Stored Weight Traces.

Tests Tononi & Cirelli's Synaptic Homeostasis Hypothesis in the C_0 activation geometry:
instead of storing an explicit ~107 MB rank-1 trace bank (`lru_active_trace`), applies
structured perturbations or exponential downscaling during Sleep on `mlp.down_proj`:

  1. `isotropic_noise_sleep`      : W <- W + eps,  ||eps||_F = noise_scale * ||W||_F
  2. `tail_noise_sleep`           : W <- W + eps_tail (bottom-50% eigenspace of C_0, matched ||eps||_F)
  3. `tail_shrinkage_sleep`       : dW <- dW - gamma * (dW @ Pi_tail), where dW = W - W_0
  4. `tail_shrinkage_full_weight`: W  <- W  - gamma * (W  @ Pi_tail)

By default, all conditions keep per-edit keys for coordinated float64 P_t downdating
with a rolling window of K=1,000. The runner keeps tail bases and a base-weight
snapshot for diagnostics and reset. Only delta shrinkage uses that snapshot in
the perturbation itself.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_lru_extinction import _eval_lru_state, _free, _mem_stats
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
    eval_ppl,
)
from src.memory import LRUQueue


class TailProjector:
    """Orthogonal projector Pi_tail onto the bottom `tail_frac` eigenspace of covariance C_0."""

    def __init__(self, cov: torch.Tensor, tail_frac: float = 0.50) -> None:
        c32 = 0.5 * (cov.detach().float().cpu() + cov.detach().float().cpu().T)
        _, evecs = torch.linalg.eigh(c32)  # ascending eigenvalues
        k_tail = max(1, int(round(c32.shape[0] * tail_frac)))
        self.u_tail = evecs[:, :k_tail].contiguous()  # (d_in, k_tail)

    @torch.no_grad()
    def project(self, mat: torch.Tensor) -> torch.Tensor:
        """Compute `mat @ Pi_tail = (mat @ U_tail) @ U_tail^T` in float32 CPU."""
        m32 = mat.detach().float().cpu()
        return (m32 @ self.u_tail) @ self.u_tail.T


@torch.no_grad()
def apply_homeostasis_step(
    model,
    condition: str,
    layers: list[int],
    base_snap: dict[int, torch.Tensor],
    projectors: dict[int, TailProjector],
    noise_scale: float,
    shrink_gamma: float,
    step_seed: int,
) -> dict[str, float]:
    """Apply one Synaptic Homeostasis operation right before C4 Sleep; returns mean rel perturbation norm."""
    g = torch.Generator(device="cpu").manual_seed(step_seed)
    rel_pert_norms: list[float] = []

    for l in layers:
        w_param = model.model.layers[l].mlp.down_proj.weight
        w32 = w_param.detach().float().cpu()
        w_norm = max(float(w32.norm().item()), 1e-12)

        if condition == "isotropic_noise_sleep":
            z = torch.randn(w32.shape, generator=g, dtype=torch.float32)
            eps = z * ((noise_scale * w_norm) / max(float(z.norm().item()), 1e-12))
            w_param.add_(eps.to(device=w_param.device, dtype=w_param.dtype))
            rel_pert_norms.append(float(eps.norm().item()) / w_norm)

        elif condition == "tail_noise_sleep":
            z = torch.randn(w32.shape, generator=g, dtype=torch.float32)
            z_tail = projectors[l].project(z)
            eps = z_tail * ((noise_scale * w_norm) / max(float(z_tail.norm().item()), 1e-12))
            w_param.add_(eps.to(device=w_param.device, dtype=w_param.dtype))
            rel_pert_norms.append(float(eps.norm().item()) / w_norm)

        elif condition == "tail_shrinkage_sleep":
            dw = w32 - base_snap[l].float()
            shrink = shrink_gamma * projectors[l].project(dw)
            w_param.sub_(shrink.to(device=w_param.device, dtype=w_param.dtype))
            rel_pert_norms.append(float(shrink.norm().item()) / w_norm)

        elif condition == "tail_shrinkage_full_weight":
            shrink = shrink_gamma * projectors[l].project(w32)
            w_param.sub_(shrink.to(device=w_param.device, dtype=w_param.dtype))
            rel_pert_norms.append(float(shrink.norm().item()) / w_norm)

        elif condition == "uniform_shrinkage_sleep":
            dw = w32 - base_snap[l].float()
            target_norm = float((shrink_gamma * projectors[l].project(dw)).norm().item())
            dw_norm = max(float(dw.norm().item()), 1e-12)
            shrink = dw * min(target_norm / dw_norm, 1.0)
            w_param.sub_(shrink.to(device=w_param.device, dtype=w_param.dtype))
            rel_pert_norms.append(float(shrink.norm().item()) / w_norm)

        else:
            raise ValueError(f"Unknown homeostasis condition: {condition}")

    return {"mean_rel_pert_norm": round(statistics.mean(rel_pert_norms), 6)}


@torch.no_grad()
def _rel_delta_norm(model, base_snap: dict[int, torch.Tensor], layers: list[int]) -> float:
    ratios = []
    for l in layers:
        w_curr = model.model.layers[l].mlp.down_proj.weight.detach().float().cpu()
        w0 = base_snap[l].float()
        ratios.append(float((w_curr - w0).norm().item()) / max(float(w0.norm().item()), 1e-12))
    return round(statistics.mean(ratios), 5)


def run_homeostasis_condition(
    condition: str,
    layers: list[int],
    model,
    tokenizer,
    edit_facts,
    reg_facts,
    covs: dict[int, torch.Tensor],
    projectors: dict[int, TailProjector],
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
    noise_scale: float,
    shrink_gamma: float,
    use_precond_downdate: bool,
    seed: int,
    out_path: Path,
    base_metrics: dict,
    arc_every: int = 500,
    full_window_every: int = 500,
) -> dict:
    """Run one Synaptic Homeostasis condition with incremental JSON checkpointing."""
    base_snap = snapshot_layer_weights(model, layers)
    cov_states = {
        l: Float64CovarianceState(covs[l], ridge_lambda=ridge_lambda, beta=1.0, track_keys=use_precond_downdate)
        for l in layers
    }
    gauges = {l: SpectralGauge(covs[l]) for l in layers}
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
            "noise_scale": noise_scale,
            "shrink_gamma": shrink_gamma,
            "use_precond_downdate": use_precond_downdate,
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
        pbar = tqdm(enumerate(edit_facts, start=1), total=len(edit_facts), desc=f"Homeostasis [{condition}]")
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
                trace_store=None,  # Zero per-fact trace memory!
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

                # 1. Optional P_t downdate using tracked activation keys
                eviction = None
                if use_precond_downdate:
                    evict_ids = lru.pop_excess()
                    if evict_ids:
                        evict_stats = batched_lru_evict(
                            model=model,
                            cov_states=cov_states,
                            evict_ids=evict_ids,
                            layers=layers,
                            trace_store=None,
                            active_trace=False,
                        )
                        eviction = asdict(evict_stats)

                # 2. Apply Synaptic Homeostasis (noise or tail shrinkage) right before C4 Sleep
                homeo_stats = apply_homeostasis_step(
                    model=model,
                    condition=condition,
                    layers=layers,
                    base_snap=base_snap,
                    projectors=projectors,
                    noise_scale=noise_scale,
                    shrink_gamma=shrink_gamma,
                    step_seed=seed * 10_000 + sleep_cycle_idx,
                )

                # 3. C4 Sleep consolidation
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
                do_full_win = (step % full_window_every == 0) or (step == len(edit_facts))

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
                rel_dw = _rel_delta_norm(model, base_snap, layers)
                ckpt = {
                    "step": step,
                    "sleep_cycle": sleep_cycle_idx,
                    "wake_r_c_mean": round(rc_mean, 6),
                    "wake_r_c_rel": round(rc_rel, 4),
                    "rel_delta_w_norm": rel_dw,
                    "eviction": eviction,
                    "homeostasis": homeo_stats,
                    "post_sleep": post_sleep,
                    "memory": mem,
                    "elapsed_sec": round(time.time() - t0, 1),
                }
                checkpoints.append(ckpt)
                _save_progress()

                pbar.set_postfix(
                    ppl=f"{post_sleep['wikitext_ppl']:.2f}",
                    kl=f"{post_sleep['kl_vs_base']:.3f}",
                    dw=f"{rel_dw:.3f}",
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
    parser = argparse.ArgumentParser(description="Synaptic Homeostasis / Noisy Sleep Ablation")
    parser.add_argument("--model", type=str, default="unsloth/Llama-3.2-3B")
    parser.add_argument("--layers", nargs="+", type=int, default=[6, 7, 8, 9, 10])
    parser.add_argument("--n-edits", type=int, default=2500)
    parser.add_argument("--window-k", type=int, default=1000)
    parser.add_argument("--sleep-interval", type=int, default=250)
    parser.add_argument("--sleep-steps", type=int, default=50)
    parser.add_argument("--sleep-rank", type=int, default=8)
    parser.add_argument("--sleep-lr", type=float, default=2e-4)
    parser.add_argument("--wake-steps", type=int, default=5)
    parser.add_argument("--wake-lr", type=float, default=5e-3)
    parser.add_argument("--sm-weight", type=float, default=0.05)
    parser.add_argument("--ridge-lambda", type=float, default=1e-1)
    parser.add_argument("--tail-frac", type=float, default=0.50)
    parser.add_argument("--noise-scale", type=float, default=0.015)
    parser.add_argument("--shrink-gamma", type=float, default=0.20)
    parser.add_argument("--no-precond-downdate", action="store_true")
    parser.add_argument("--arc-every", type=int, default=500)
    parser.add_argument("--full-window-every", type=int, default=500)
    parser.add_argument("--n-arc", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    conditions = [
        "isotropic_noise_sleep",
        "tail_noise_sleep",
        "tail_shrinkage_sleep",
        "tail_shrinkage_full_weight",
        "uniform_shrinkage_sleep",
    ]
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=conditions,
        choices=[*conditions, "tail_shrinkage_memory_free"],
        metavar="CONDITION",
        help=f"Conditions to run (default: {' '.join(conditions)})",
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/llama3b"))
    parser.add_argument("--fallback-cov-dir", type=Path, default=Path("../wake-sleep-scaling/cache/llama3b"))
    parser.add_argument(
        "--sibling-split-dir",
        type=Path,
        default=Path("../platos-weight-space/cache/qwen7b_llama3b"),
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results/part5_homeostasis"))
    args = parser.parse_args()
    args.conditions = [
        "tail_shrinkage_full_weight" if condition == "tail_shrinkage_memory_free" else condition
        for condition in args.conditions
    ]

    device = get_device()
    use_dd = not args.no_precond_downdate
    print(
        f"Using device: {device} | model: {args.model} | B={args.n_edits} | K={args.window_k} | "
        f"precond_dd={use_dd} | conditions={args.conditions}"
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
    print(f"Building bottom-{int(args.tail_frac * 100)}% tail projectors for layers {args.layers}...")
    projectors = {l: TailProjector(covs[l], tail_frac=args.tail_frac) for l in args.layers}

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
        suffix = f"n{args.noise_scale}" if "noise" in cond else f"g{args.shrink_gamma}"
        out_path = args.results_dir / f"{cond}_{suffix}_B{args.n_edits}_seed{args.seed}.json"
        print(f"\n=== Running {cond} -> {out_path} ===")
        run_homeostasis_condition(
            condition=cond,
            layers=args.layers,
            model=model,
            tokenizer=tokenizer,
            edit_facts=edit_facts,
            reg_facts=reg_facts,
            covs=covs,
            projectors=projectors,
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
            noise_scale=args.noise_scale,
            shrink_gamma=args.shrink_gamma,
            use_precond_downdate=use_dd,
            seed=args.seed,
            out_path=out_path,
            base_metrics=base_metrics,
            arc_every=args.arc_every,
            full_window_every=args.full_window_every,
        )


if __name__ == "__main__":
    main()
