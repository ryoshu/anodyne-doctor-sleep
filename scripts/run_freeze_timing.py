"""Part 7: Compare adaptive and fixed freezes with matched final adapter and key budgets."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from dataclasses import asdict
from pathlib import Path

from scipy.stats import spearmanr

from scripts.run_functional_impact import make_audit, paired_arc, prepare_experiment
from scripts.run_neurogenesis import run_routed_neurogenesis


def evaluate_warning_signals(base_arc, checkpoints):
    """Forecast newly lost base-correct answers over the next freeze-free interval."""
    observations = []
    for current, following in zip(checkpoints, checkpoints[1:]):
        if current["triggered_neurogenesis"]:
            continue
        now = current["functional_audit"]["deployed"]["arc"]
        later = following["functional_audit"]["deployed"]["arc"]
        observations.append({
            "step": current["step"],
            "gross_regressions": sum(
                base["correct"] and not item["correct"]
                for base, item in zip(base_arc["items"], now["items"], strict=True)
            ),
            "net_accuracy_loss": base_arc["accuracy"] - now["accuracy"],
            "clean_text_kl": current["post_sleep"]["kl_vs_base"],
            "newly_lost_next": sum(
                base["correct"] and before["correct"] and not after["correct"]
                for base, before, after in zip(base_arc["items"], now["items"], later["items"], strict=True)
            ),
        })
    targets = [row["newly_lost_next"] for row in observations]
    correlations = {}
    for signal in ("gross_regressions", "net_accuracy_loss", "clean_text_kl"):
        values = [row[signal] for row in observations]
        correlations[signal] = (
            float(spearmanr(values, targets).statistic)
            if len(values) >= 3 and len(set(values)) > 1 and len(set(targets)) > 1
            else None
        )
    return {"observations": observations, "spearman_rho": correlations}


def summarize_order(base_arc, fixed, adaptive, keys_per_tier):
    for result in (fixed, adaptive):
        counts = [event["n_keys"] for event in result["tier_events"]]
        if counts != [keys_per_tier] * 3:
            raise ValueError(f'{result["condition"]} missed the matched final budget: {counts}')
    comparisons = []
    for left, right in zip(fixed["checkpoints"], adaptive["checkpoints"], strict=True):
        if left["step"] != right["step"]:
            raise ValueError("Both schedules must evaluate the same edit counts")
        a, b = (c["functional_audit"]["deployed"] for c in (left, right))
        comparisons.append({
            "step": left["step"],
            "fixed_frozen_tiers": left["n_frozen_tiers"],
            "adaptive_frozen_tiers": right["n_frozen_tiers"],
            "fixed_accuracy": a["arc"]["accuracy"],
            "adaptive_accuracy": b["arc"]["accuracy"],
            "fixed_to_adaptive": paired_arc(a["arc"], b["arc"]),
            "base_to_fixed": paired_arc(base_arc, a["arc"]),
            "base_to_adaptive": paired_arc(base_arc, b["arc"]),
            "fixed_fact_recall": a["fact_recall"],
            "adaptive_fact_recall": b["fact_recall"],
        })
    return {
        "checkpoints": comparisons,
        "fixed_freezes": fixed["tier_events"],
        "adaptive_freezes": adaptive["tier_events"],
        "fixed_warning_signals": evaluate_warning_signals(base_arc, fixed["checkpoints"]),
        "adaptive_warning_signals": evaluate_warning_signals(base_arc, adaptive["checkpoints"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order-seeds", type=int, nargs="+")
    parser.add_argument("--results-dir", type=Path, default=Path("results/part7_freeze_timing"))
    parser.add_argument("--smoke", action="store_true", help="Run eight edits with one layer and a small ARC panel")
    args = parser.parse_args()
    seeds = args.order_seeds if args.order_seeds is not None else ([42] if args.smoke else [42, 43, 44])
    if len(set(seeds)) != len(seeds):
        parser.error("each edit-order seed must be unique")

    n_edits, min_edits, rank = (8, 2, 4) if args.smoke else (4000, 500, 256)
    training_seed = 42
    model_name = "unsloth/Llama-3.2-3B"
    run_dirs = {seed: args.results_dir / f"B{n_edits}_order{seed}" for seed in seeds}
    for run_dir in run_dirs.values():
        if run_dir.exists():
            parser.error(f"{run_dir} already exists; choose a different --results-dir to keep the existing run")

    print(f"Part 7 | {model_name} | {n_edits} edits per arm | orders {seeds}", flush=True)
    common, questions, base_arc = prepare_experiment(
        model_name, Path("cache/llama3b"), training_seed, n_edits, 4 if args.smoke else 200, args.smoke,
    )
    model, tokenizer, device = (common[key] for key in ("model", "tokenizer", "device"))
    original_order = common["edit_facts"]
    common.update(
        arc_every=common["sleep_interval"], kl_threshold=0.22, rc_threshold=1.22,
        min_edits_per_tier=min_edits, max_frozen_tiers=3, tier_svd_rank=rank,
        route_threshold=0.85, keys_per_tier=min_edits,
    )
    orders = "-".join(map(str, seeds))
    comparison_path = args.results_dir / f"comparison_B{n_edits}_orders{orders}.json"
    completed = []
    for order_seed, out_dir in run_dirs.items():
        edit_facts = original_order.copy()
        if order_seed != training_seed:
            random.Random(order_seed).shuffle(edit_facts)
        common.update(
            edit_facts=edit_facts,
            checkpoint_audit=make_audit(
                model, tokenizer, questions, edit_facts, device, n_fact_probes=2 if args.smoke else 50,
            ),
        )
        out_dir.mkdir(parents=True)
        print(f"Edit order {order_seed} | {out_dir}", flush=True)
        manifest = {
            "model": model_name,
            "model_revision": getattr(model.config, "_commit_hash", None),
            "device": str(device),
            "order_seed": order_seed,
            "training_seed": training_seed,
            "edit_case_ids": [fact.case_id for fact in edit_facts],
            "arc_questions": [asdict(question) for question in questions],
            "base_arc": base_arc,
            "keys_per_tier": min_edits,
            "tier_svd_rank": rank,
            "fixed_interval": n_edits // 4,
        }
        (out_dir / "experiment.json").write_text(json.dumps(manifest, indent=2))
        fixed = run_routed_neurogenesis(
            "fixed", fixed_interval=n_edits // 4, out_path=out_dir / "fixed.json", **common,
        )
        adaptive = run_routed_neurogenesis(
            "adaptive", fixed_interval=None, fill_tier_budget=True, out_path=out_dir / "adaptive.json", **common,
        )
        summary = summarize_order(base_arc, fixed, adaptive, min_edits)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        endpoint = summary["checkpoints"][-1]
        diff = endpoint["fixed_to_adaptive"]["right_minus_left_pp"]
        completed.append({
            "order_seed": order_seed,
            "fixed_accuracy": endpoint["fixed_accuracy"],
            "adaptive_accuracy": endpoint["adaptive_accuracy"],
            "adaptive_minus_fixed_pp": diff,
        })
        comparison_path.write_text(json.dumps({
            "order_seeds": seeds,
            "completed": completed,
            "mean_adaptive_minus_fixed_pp": statistics.mean(row["adaptive_minus_fixed_pp"] for row in completed),
        }, indent=2))
        print(f"Edit order {order_seed}: adaptive minus fixed {diff:+.1f} pp | {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
