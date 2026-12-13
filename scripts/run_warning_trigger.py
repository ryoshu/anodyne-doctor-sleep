"""Part 8: Test a calibrated freeze warning on held-out edit facts and ARC questions."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scripts.run_freeze_timing import evaluate_warning_signals
from scripts.run_functional_impact import make_audit, paired_arc, prepare_experiment
from scripts.run_neurogenesis import run_routed_neurogenesis
from src.data import load_counterfact


def warning_score(signal, current_kl, previous_kl):
    if signal == "projected_kl" and previous_kl is not None:
        return current_kl + max(0, current_kl - previous_kl)
    return current_kl


def fact_key(fact):
    return (fact.subject.casefold(), fact.relation_id, fact.target_true.casefold())


def held_out_exclusions(all_facts, development_ids):
    seen = {fact_key(fact) for fact in all_facts if fact.case_id in development_ids}
    excluded = set(development_ids)
    for fact in all_facts:
        key = fact_key(fact)
        if key in seen:
            excluded.add(fact.case_id)
        seen.add(key)
    return excluded


def forecast_intervals(base_arc, checkpoints, min_edits):
    targets = {
        row["step"]: row["newly_lost_next"]
        for row in evaluate_warning_signals(base_arc, checkpoints)["observations"]
    }
    previous_kl = None
    rows = []
    for checkpoint in checkpoints:
        kl = checkpoint["post_sleep"]["kl_vs_base"]
        step = checkpoint["step"]
        if step in targets and checkpoint["edits_in_tier"] >= min_edits:
            rows.append((step, kl, previous_kl, targets[step]))
        previous_kl = None if checkpoint["triggered_neurogenesis"] else kl
    return rows


def calibrate(development_dir):
    rows, excluded_ids, development_questions = [], set(), set()
    for order in (42, 43, 44):
        directory = development_dir / f"B4000_order{order}"
        manifest = json.loads((directory / "experiment.json").read_text())
        log = json.loads((directory / "fixed.json").read_text())
        if log["checkpoints"][-1]["step"] != 4000:
            raise ValueError(f"Incomplete development order {order}")
        excluded_ids.update(manifest["edit_case_ids"])
        development_questions.update(q["question"] for q in manifest["arc_questions"])
        rows.extend((order, *row) for row in forecast_intervals(manifest["base_arc"], log["checkpoints"], 500))

    target_cut = int(np.quantile([row[-1] for row in rows], 0.75, method="higher"))
    outcomes = np.array([row[-1] >= target_cut for row in rows])
    if outcomes.all() or not outcomes.any():
        raise ValueError("Development intervals must include both high-loss and lower-loss outcomes")
    candidates = []
    for signal in ("current_kl", "projected_kl"):
        scores = np.array([warning_score(signal, kl, previous) for _, _, kl, previous, _ in rows])
        # The two classes contribute equally even when high-loss intervals are rare.
        for threshold in sorted(set(scores), reverse=True):
            predictions = scores >= threshold
            balanced = (predictions[outcomes].mean() + (~predictions[~outcomes]).mean()) / 2
            candidates.append({
                "signal": signal, "threshold": float(threshold), "balanced_accuracy": float(balanced),
            })
    selected = max(candidates, key=lambda candidate: candidate["balanced_accuracy"])
    report = {
        "selected": selected,
        "candidate_scores": candidates,
        "high_loss_minimum": target_cut,
        "n_high_loss_intervals": int(outcomes.sum()),
        "n_intervals": len(rows),
        "development_intervals": rows,
    }
    return report, excluded_ids, development_questions


def evaluate_forecast(base_arc, checkpoints, min_edits, calibration):
    selected = calibration["selected"]
    counts = {"true_positive": 0, "false_positive": 0, "true_negative": 0, "false_negative": 0}
    for _, kl, previous, lost in forecast_intervals(base_arc, checkpoints, min_edits):
        predicted = warning_score(selected["signal"], kl, previous) >= selected["threshold"]
        high_loss = lost >= calibration["high_loss_minimum"]
        counts[f'{"true" if predicted == high_loss else "false"}_{"positive" if predicted else "negative"}'] += 1
    positives = counts["true_positive"] + counts["false_negative"]
    negatives = counts["true_negative"] + counts["false_positive"]
    balanced = None
    if positives and negatives:
        balanced = (counts["true_positive"] / positives + counts["true_negative"] / negatives) / 2
    return {**counts, "balanced_accuracy": balanced}


def summarize(base_arc, results, keys_per_tier):
    checkpoints = {}
    for name, result in results.items():
        if [event["n_keys"] for event in result["tier_events"]] != [keys_per_tier] * 3:
            raise ValueError(f"{name} missed the matched final routing budget")
        checkpoints[name] = {
            row["step"]: row["functional_audit"]["deployed"] for row in result["checkpoints"]
        }
    warning = checkpoints["warning"]
    for arm in checkpoints.values():
        if arm.keys() != warning.keys():
            raise ValueError("Every arm must audit the same checkpoints")
    metrics = {}
    for name, arm in checkpoints.items():
        endpoint = arm[max(arm)]
        accuracies = {step: audit["arc"]["accuracy"] for step, audit in arm.items()}
        worst_step = min(accuracies, key=accuracies.get)
        metrics[name] = {
            "worst_arc_accuracy": accuracies[worst_step],
            "worst_step": worst_step,
            "mean_arc_accuracy": float(np.mean(list(accuracies.values()))),
            "final_arc_accuracy": endpoint["arc"]["accuracy"],
            "final_fact_recall": endpoint["fact_recall"],
            "base_to_final": paired_arc(base_arc, endpoint["arc"]),
            "freezes": results[name]["tier_events"],
        }
    return {
        "arms": metrics,
        "warning_minus_baseline_worst_pp": {
            name: round(100 * (metrics["warning"]["worst_arc_accuracy"] - metrics[name]["worst_arc_accuracy"]), 3)
            for name in ("fixed", "original")
        },
        "checkpoints": [
            {"step": step, **{
                f"{name}_to_warning": paired_arc(checkpoints[name][step]["arc"], audit["arc"])
                for name in ("fixed", "original")
            }}
            for step, audit in warning.items()
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-dir", type=Path, default=Path("results/part7_freeze_timing"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/part8_warning_trigger"))
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    calibration, development_ids, development_questions = calibrate(args.development_dir)
    selected = calibration["selected"]
    print(f"Development rule: {selected}", flush=True)
    if args.calibrate_only:
        return

    n_edits, min_edits, rank = (8, 2, 4) if args.smoke else (4000, 500, 256)
    seed = 45
    model_name = "unsloth/Llama-3.2-3B"
    out_dir = args.results_dir / f"B{n_edits}_seed{seed}"
    if out_dir.exists():
        parser.error(f"{out_dir} already exists; choose a different --results-dir to keep the existing run")
    all_facts = load_counterfact()
    excluded_ids = held_out_exclusions(all_facts, development_ids)
    common, questions, base_arc = prepare_experiment(
        model_name, Path("cache/llama3b"), seed, n_edits, 4 if args.smoke else 200, args.smoke,
        arc_offset=200, exclude_edit_ids=excluded_ids, all_facts=all_facts,
    )
    model, tokenizer, device, facts = (common[key] for key in ("model", "tokenizer", "device", "edit_facts"))
    edit_ids = [fact.case_id for fact in facts]
    if excluded_ids.intersection(edit_ids) or len(set(edit_ids)) != n_edits or len({fact_key(f) for f in facts}) != n_edits:
        raise ValueError("Evaluation edits must be distinct and disjoint from development edits")
    if development_questions.intersection(question.question for question in questions):
        raise ValueError("Evaluation ARC questions must be disjoint from development questions")
    common.update(
        arc_every=common["sleep_interval"], kl_threshold=0.22, rc_threshold=1.22,
        min_edits_per_tier=min_edits, max_frozen_tiers=3, tier_svd_rank=rank,
        route_threshold=0.85, keys_per_tier=min_edits,
        checkpoint_audit=make_audit(model, tokenizer, questions, facts, device, 2 if args.smoke else 50),
    )

    def freeze_warning(kl, previous_kl):
        score = warning_score(selected["signal"], kl, previous_kl)
        if score >= selected["threshold"]:
            return f'warning:{selected["signal"]}={score:.5f}>={selected["threshold"]:.5f}'
        return None

    out_dir.mkdir(parents=True)
    manifest = {
        "model": model_name, "model_revision": getattr(model.config, "_commit_hash", None),
        "device": str(device), "seed": seed, "edit_case_ids": edit_ids,
        "development_edit_count": len(development_ids), "development_question_count": len(development_questions),
        "arc_questions": [asdict(question) for question in questions], "base_arc": base_arc,
        "calibration": calibration, "keys_per_tier": min_edits, "tier_svd_rank": rank,
    }
    (out_dir / "experiment.json").write_text(json.dumps(manifest, indent=2))
    print(f"Part 8 on {device} | {n_edits} held-out edits | {out_dir}", flush=True)
    results = {}
    for name in ("fixed", "original", "warning"):
        results[name] = run_routed_neurogenesis(
            name, fixed_interval=n_edits // 4 if name == "fixed" else None,
            fill_tier_budget=name != "fixed",
            freeze_warning=freeze_warning if name == "warning" else None,
            out_path=out_dir / f"{name}.json", **common,
        )
    summary = summarize(base_arc, results, min_edits)
    summary["held_out_forecast_on_fixed"] = evaluate_forecast(
        base_arc, results["fixed"]["checkpoints"], min_edits, calibration,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Results: {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
