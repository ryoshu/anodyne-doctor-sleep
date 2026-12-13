"""Part 6: Measure which held-out questions survive dense and routed factual edits."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from scipy.stats import binomtest

from scripts.run_capacity_law import run_condition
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
from src.eval import arc_question_prompt, collect_base_logprobs, eval_ppl, score_arc_question, score_fact_subset


MODEL_CACHE = {
    "unsloth/Llama-3.2-3B": "llama3b",
    "unsloth/gemma-2-2b": "gemma2b",
}


@torch.no_grad()
def audit_arc(model, tokenizer, questions, device, router=None) -> dict:
    """Score an ordered ARC panel, using one question-only route for every answer choice."""
    items = []
    route_from_question = router is not None and router.enabled and bool(router.tiers)
    for question in questions:
        tier_id = None
        if route_from_question:
            prompt_ids = tokenizer.encode(arc_question_prompt(question), add_special_tokens=True)
            model(input_ids=torch.tensor([prompt_ids], device=device, dtype=torch.long), use_cache=False)
            with router.reuse_last_route() as (tier_id,):
                prediction, scores = score_arc_question(model, tokenizer, question, device)
        else:
            prediction, scores = score_arc_question(model, tokenizer, question, device)

        gold = scores[question.answer_idx]
        distractors = [
            score for idx, score in enumerate(scores) if idx != question.answer_idx and score is not None
        ]
        items.append({
            "prediction": prediction,
            "correct": prediction == question.answer_idx,
            "gold_margin": round(gold - max(distractors), 6) if gold is not None and distractors else None,
            "tier_id": tier_id,
        })
    return {
        "accuracy": sum(item["correct"] for item in items) / len(items),
        "routed_questions": sum(item["tier_id"] is not None for item in items),
        "items": items,
    }


def paired_arc(before: dict, after: dict) -> dict:
    """Summarize accuracy and discordant outcomes for the same ordered questions."""
    left_correct = [item["correct"] for item in before["items"]]
    right_correct = [item["correct"] for item in after["items"]]
    changed = list(zip(left_correct, right_correct, strict=True))
    lost = sum(left and not right for left, right in changed)
    gained = sum(right and not left for left, right in changed)
    return {
        "n_questions": len(changed),
        "correct_both": sum(left and right for left, right in changed),
        "wrong_both": sum(not left and not right for left, right in changed),
        "left_only_correct": lost,
        "right_only_correct": gained,
        "right_minus_left_pp": round(100 * (gained - lost) / len(changed), 3),
        "mcnemar_exact_p": binomtest(gained, lost + gained).pvalue if lost + gained else 1.0,
    }


def make_audit(model, tokenizer, questions, edit_facts, device, n_fact_probes):
    def score_snapshot(step, router=None):
        slices = {
            "first": edit_facts[: min(n_fact_probes, step)],
            "latest": edit_facts[max(n_fact_probes, step - n_fact_probes) : step],
        }
        facts = {}
        for name, cohort in slices.items():
            if cohort:
                canonical, paraphrase = score_fact_subset(model, tokenizer, cohort, device)
                facts[name] = {
                    "case_ids": [f.case_id for f in cohort],
                    "canonical": canonical,
                    "paraphrase": paraphrase,
                }
        return {"arc": audit_arc(model, tokenizer, questions, device, router), "fact_recall": facts}

    def audit(step, router=None):
        if router is None or not router.tiers:
            return {"deployed": score_snapshot(step)}

        was_enabled = router.enabled
        try:
            router.enabled = True
            deployed = score_snapshot(step, router)
            router.enabled = False
            active_only = score_snapshot(step)
        finally:
            router.enabled = was_enabled
        return {"deployed": deployed, "active_only": active_only}

    return audit


def summarize(base_arc: dict, dense: dict, routed: dict) -> list[dict]:
    dense_audits = {c["step"]: c["functional_audit"] for c in dense["checkpoints"] if "functional_audit" in c}
    routed_audits = {c["step"]: c["functional_audit"] for c in routed["checkpoints"] if "functional_audit" in c}
    if dense_audits.keys() != routed_audits.keys():
        raise ValueError("Dense and routed arms must audit the same checkpoints")

    summary = []
    for step, dense_audit in dense_audits.items():
        dense_state = dense_audit["deployed"]
        routed_state = routed_audits[step]["deployed"]
        dense_arc, routed_arc = dense_state["arc"], routed_state["arc"]
        checkpoint = {
            "step": step,
            "dense_arc_accuracy": dense_arc["accuracy"],
            "routed_arc_accuracy": routed_arc["accuracy"],
            "routed_questions": routed_arc["routed_questions"],
            "base_to_dense": paired_arc(base_arc, dense_arc),
            "base_to_routed": paired_arc(base_arc, routed_arc),
            "dense_to_routed": paired_arc(dense_arc, routed_arc),
            "dense_fact_recall": dense_state["fact_recall"],
            "routed_fact_recall": routed_state["fact_recall"],
        }
        if "active_only" in routed_audits[step]:
            active_only = routed_audits[step]["active_only"]
            checkpoint["active_only_to_routed"] = paired_arc(active_only["arc"], routed_arc)
            checkpoint["active_only_fact_recall"] = active_only["fact_recall"]
        summary.append(checkpoint)
    return summary


def prepare_experiment(
    model_name, cache_dir, seed, n_edits, n_arc, smoke, *, arc_offset=0, exclude_edit_ids=None, all_facts=None,
):
    device = get_device()
    model_key = MODEL_CACHE[model_name]
    model, tokenizer = load_model_and_tokenizer(model_name, device)
    layers = [6] if smoke else list(range(6, 11))
    covs = compute_or_load_key_covariance(model, tokenizer, layers, device, cache_dir)
    sibling_splits = Path("../platos-weight-space/cache/qwen7b_llama3b") if model_key == "llama3b" else None
    split_name = f"cf_splits_seed{seed}" + ("_held_out" if exclude_edit_ids else "")
    reg_facts, edit_facts = load_regression_and_unseen_facts(
        load_counterfact() if all_facts is None else all_facts, n_edits, n_reg=8 if smoke else 100, seed=seed,
        sibling_cache_dir=sibling_splits, cache_path=cache_dir / f"{split_name}.json",
        model=model, tokenizer=tokenizer, device=device, exclude_edit_ids=exclude_edit_ids,
    )
    if len(edit_facts) != n_edits:
        raise ValueError(f"Requested {n_edits} edits but loaded {len(edit_facts)}")

    sleep_interval, sleep_steps = (2, 1) if smoke else (250, 50)
    val_chunks = 2 if smoke else 64
    n_c4_train = (n_edits // sleep_interval + 2) * sleep_steps
    if not smoke:
        n_c4_train = max(800 if model_key == "llama3b" else 600, n_c4_train)
    c4_train, c4_val = load_c4_chunks(
        tokenizer, n_train=n_c4_train, n_val=64, seq_len=128, cache_path=cache_dir / "c4_chunks.pt",
    )
    wt2_val = load_wikitext_chunks(tokenizer, split="validation", n_chunks=val_chunks, seq_len=128)
    c4_val = c4_val[:val_chunks]
    kl_chunks = wt2_val[:32]
    kl_base_lps = collect_base_logprobs(model, kl_chunks, device)
    questions = load_arc_easy(n_questions=arc_offset + n_arc, seed=42)[arc_offset:]
    if len(questions) != n_arc:
        raise ValueError(f"Requested {n_arc} ARC items but loaded {len(questions)}")
    base_arc = audit_arc(model, tokenizer, questions, device)
    base_metrics = {
        "arc_easy": base_arc["accuracy"],
        "wikitext_ppl": eval_ppl(model, wt2_val, device),
        "c4_ppl": eval_ppl(model, c4_val, device),
    }

    common = dict(
        layers=layers, model=model, tokenizer=tokenizer, edit_facts=edit_facts, reg_facts=reg_facts,
        covs=covs, wt2_val_chunks=wt2_val, c4_train_chunks=c4_train, c4_val_chunks=c4_val,
        kl_chunks=kl_chunks, kl_base_lps=kl_base_lps, arc_questions=(), device=device,
        sleep_interval=sleep_interval, sleep_steps=sleep_steps, sleep_rank=8, sleep_lr=2e-4,
        wake_steps=1 if smoke else 5, wake_lr=5e-3, sm_weight=0.05, ridge_lambda=0.1,
        seed=seed, base_metrics=base_metrics, arc_every=2 if smoke else 500,
    )
    return common, questions, base_arc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_CACHE, default="unsloth/Llama-3.2-3B")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the shared edit stream and training")
    parser.add_argument("--n-edits", type=int)
    parser.add_argument("--n-arc", type=int, help="Number of items in the fixed ARC-Easy test panel")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--results-dir", type=Path, default=Path("results/part6_functional_impact"))
    parser.add_argument("--smoke", action="store_true", help="Use one layer and an early freeze to exercise both arms")
    args = parser.parse_args()

    n_edits = args.n_edits if args.n_edits is not None else (4 if args.smoke else 4000)
    n_arc = args.n_arc if args.n_arc is not None else (8 if args.smoke else 200)
    if n_edits < (3 if args.smoke else 1) or n_arc < 1:
        parser.error("require at least one ARC item and one edit (three edits for --smoke)")

    model_key = MODEL_CACHE[args.model]
    cache_dir = args.cache_dir or Path("cache") / model_key
    run_name = f"{model_key}_B{n_edits}_seed{args.seed}" + ("_smoke" if args.smoke else "")
    out_dir = args.results_dir / run_name
    if out_dir.exists():
        parser.error(f"{out_dir} already exists; choose a different --results-dir to keep the existing run")

    print(f"Part 6 | {args.model} | {n_edits} edits | {out_dir}", flush=True)
    common, questions, base_arc = prepare_experiment(
        args.model, cache_dir, args.seed, n_edits, n_arc, args.smoke,
    )
    model, tokenizer, device = (common[key] for key in ("model", "tokenizer", "device"))
    edit_facts = common["edit_facts"]
    common["checkpoint_audit"] = make_audit(
        model, tokenizer, questions, edit_facts, device, n_fact_probes=2 if args.smoke else 50,
    )
    out_dir.mkdir(parents=True)
    manifest = {
        "model": args.model,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "device": str(device),
        "seed": args.seed,
        "smoke": args.smoke,
        "edit_case_ids": [fact.case_id for fact in edit_facts],
        "arc_questions": [asdict(question) for question in questions],
        "base_arc": base_arc,
    }
    (out_dir / "experiment.json").write_text(json.dumps(manifest, indent=2))
    dense = run_condition("dense", out_path=out_dir / "dense.json", **common)
    routed = run_routed_neurogenesis(
        "routed", out_path=out_dir / "routed.json", kl_threshold=0.22, rc_threshold=1.22,
        min_edits_per_tier=2 if args.smoke else 500, fixed_interval=2 if args.smoke else None,
        max_frozen_tiers=8, tier_svd_rank=4 if args.smoke else 256, route_threshold=0.85, **common,
    )
    summary = summarize(base_arc, dense, routed)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for checkpoint in summary:
        pair = checkpoint["dense_to_routed"]
        print(
            f"B={checkpoint['step']}: routed minus dense {pair['right_minus_left_pp']:+.1f} pp "
            f"({pair['right_only_correct']} routed-only, {pair['left_only_correct']} dense-only correct)"
        )
    print(f"Results: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
