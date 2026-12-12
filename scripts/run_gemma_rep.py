"""Part 4: Cross-Architecture Replication & Damped Extinction on Gemma-2-2B.

Replicates Parts 2 & 3 on `unsloth/gemma-2-2b` (GeGLU MLP, steeper covariance spectrum):
  1. `no_eviction`        : Fixed-dense Wake-Sleep baseline (B = 2,500)
  2. `lru_active_a0.5`    : Active-trace LRU extinction (K = 1,000) with damped downdating alpha = 0.5
  3. `lru_active_a0.75`   : Active-trace LRU extinction (K = 1,000) with damped downdating alpha = 0.75
  4. `lru_active_a1.0`    : Active-trace LRU extinction (K = 1,000) with full downdating alpha = 1.0
  5. `routed_neurogenesis`: Capacity-gated routed SVD-LoRA tiers + abstention router
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow importing sibling experiment runners cleanly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_lru_extinction import run_lru_condition
from scripts.run_neurogenesis import run_routed_neurogenesis
from src.covariance import compute_or_load_key_covariance
from src.data import (
    get_device,
    load_arc_easy,
    load_c4_chunks,
    load_counterfact,
    load_model_and_tokenizer,
    load_regression_and_unseen_facts,
    load_wikitext_chunks,
)
from src.eval import (
    collect_base_logprobs,
    collect_prompt_base_states,
    eval_arc_easy,
    eval_ppl,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 4: Gemma-2-2B Damped Extinction & Neurogenesis Replication")
    parser.add_argument("--model", type=str, default="unsloth/gemma-2-2b")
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
    parser.add_argument("--trace-eta", type=float, default=1.0)
    parser.add_argument("--kl-threshold", type=float, default=0.22)
    parser.add_argument("--rc-threshold", type=float, default=1.22)
    parser.add_argument("--min-edits-per-tier", type=int, default=500)
    parser.add_argument("--tier-svd-rank", type=int, default=256)
    parser.add_argument("--route-threshold", type=float, default=0.85)
    parser.add_argument("--arc-every", type=int, default=500)
    parser.add_argument("--full-window-every", type=int, default=500)
    parser.add_argument("--n-arc", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=[
            "no_eviction",
            "lru_active_a0.5",
            "lru_active_a0.75",
            "lru_active_a1.0",
            "routed_neurogenesis",
        ],
        choices=[
            "no_eviction",
            "lru_active_a0.5",
            "lru_active_a0.75",
            "lru_active_a1.0",
            "routed_neurogenesis",
        ],
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/gemma2b"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/part4_gemma_rep"))
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device} | model: {args.model} | B={args.n_edits} | conditions={args.conditions}")

    model, tokenizer = load_model_and_tokenizer(args.model, device=device)

    covs = compute_or_load_key_covariance(
        model=model,
        tokenizer=tokenizer,
        layers=args.layers,
        device=device,
        cache_dir=args.cache_dir,
    )

    all_cf = load_counterfact()
    reg_facts, edit_facts = load_regression_and_unseen_facts(
        all_cf=all_cf,
        n_edits=args.n_edits,
        n_reg=100,
        seed=args.seed,
        sibling_cache_dir=None,
        cache_path=args.cache_dir / f"cf_splits_seed{args.seed}.json",
        model=model,
        tokenizer=tokenizer,
        device=device,
    )
    print(f"Loaded {len(edit_facts)} unseen edits and {len(reg_facts)} regression facts for Gemma-2-2B.")

    wt2_val_chunks = load_wikitext_chunks(tokenizer, split="validation", n_chunks=64, seq_len=128)
    n_c4_train = max(600, (args.n_edits // args.sleep_interval + 2) * args.sleep_steps)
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
    print(f"Gemma-2-2B Base metrics: {base_metrics}")

    alpha_map = {
        "lru_active_a0.5": 0.5,
        "lru_active_a0.75": 0.75,
        "lru_active_a1.0": 1.0,
    }

    for cond in args.conditions:
        out_path = args.results_dir / f"{cond}_B{args.n_edits}_seed{args.seed}.json"
        print(f"\n=== Running Gemma-2-2B {cond} -> {out_path} ===")
        if cond == "routed_neurogenesis":
            run_routed_neurogenesis(
                condition="routed_neurogenesis",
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
                fixed_interval=None,
                max_frozen_tiers=6,
                tier_svd_rank=args.tier_svd_rank,
                route_threshold=args.route_threshold,
                seed=args.seed,
                out_path=out_path,
                base_metrics=base_metrics,
                arc_every=args.arc_every,
            )
        else:
            lru_cond = "no_eviction" if cond == "no_eviction" else "lru_active_trace"
            alpha = alpha_map.get(cond, 1.0)
            run_lru_condition(
                condition=lru_cond,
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
                downdate_alpha=alpha,
                trace_eta=args.trace_eta,
                seed=args.seed,
                out_path=out_path,
                base_metrics=base_metrics,
                arc_every=args.arc_every,
                full_window_every=args.full_window_every,
            )


if __name__ == "__main__":
    main()
