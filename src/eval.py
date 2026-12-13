"""Evaluation metrics: recall, WT2/C4 PPL, KL vs. base, surgical extinction, and ARC-Easy."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

from src.data import (
    ArcQuestion,
    FactExample,
    first_target_token_id,
    score_fact_recall,
    strip_distractor_prefix,
)


@torch.no_grad()
def eval_prompt_recall(
    model,
    tokenizer,
    prompt: str,
    target_true: str,
    device: torch.device,
) -> tuple[bool, int, float, int]:
    """Evaluate greedy next-token recall; returns (is_top1, rank, prob, top_token_id)."""
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
    logits = model(**enc, use_cache=False).logits[0, -1, :].float()
    probs = torch.softmax(logits, dim=-1)
    tid = first_target_token_id(tokenizer, target_true)
    top_id = int(torch.argmax(logits).item())
    rank = int((logits > logits[tid]).sum().item()) + 1
    prob = float(probs[tid].item())
    return (top_id == tid), rank, prob, top_id


@torch.no_grad()
def eval_ppl(
    model,
    chunks: Sequence[torch.Tensor],
    device: torch.device,
) -> float:
    """Compute validation perplexity over tokenized text chunks (WikiText-2 or C4)."""
    nll_sum = 0.0
    tok_sum = 0
    for ids in chunks:
        inp = ids.to(device)
        out = model(input_ids=inp, labels=inp, use_cache=False)
        n_tok = int(inp.shape[1]) - 1
        nll_sum += float(out.loss.item()) * n_tok
        tok_sum += n_tok
    return math.exp(min(nll_sum / max(tok_sum, 1), 20.0))


# Alias for backward compatibility with wake-sleep-scaling
eval_wikitext_ppl = eval_ppl


@torch.no_grad()
def collect_base_logprobs(
    model,
    chunks: Sequence[torch.Tensor],
    device: torch.device,
) -> list[torch.Tensor]:
    """Collect base-model next-token log-probabilities on held-out clean chunks (CPU float16)."""
    base_lps: list[torch.Tensor] = []
    for ids in chunks:
        inp = ids.to(device)
        logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
        base_lps.append(F.log_softmax(logits, dim=-1).to(torch.float16).cpu())
    return base_lps


@torch.no_grad()
def eval_kl_vs_base(
    model,
    chunks: Sequence[torch.Tensor],
    base_lps: Sequence[torch.Tensor],
    device: torch.device,
) -> float:
    """Compute mean token-level KL(p_base || p_curr) on held-out clean-text chunks."""
    kl_sum = 0.0
    tok_sum = 0
    for ids, blp_cpu in zip(chunks, base_lps):
        inp = ids.to(device)
        logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
        curr_lp = F.log_softmax(logits, dim=-1)
        base_lp = blp_cpu.to(device=device, dtype=torch.float32)
        base_p = base_lp.exp()
        kl_tok = (base_p * (base_lp - curr_lp)).sum(dim=-1)
        kl_sum += float(kl_tok.sum().item())
        tok_sum += int(kl_tok.numel())
    return round(kl_sum / max(tok_sum, 1), 5)


@dataclass
class PromptBaseState:
    case_id: int
    base_top_id: int
    base_logprobs: torch.Tensor  # (vocab,) float16 CPU


@torch.no_grad()
def collect_prompt_base_states(
    model,
    tokenizer,
    facts: Sequence[FactExample],
    device: torch.device,
) -> dict[int, PromptBaseState]:
    """Snapshot base-model next-token distribution & top-1 prediction for evicted-fact auditing."""
    states: dict[int, PromptBaseState] = {}
    for f in facts:
        enc = tokenizer(f.prompt, return_tensors="pt", add_special_tokens=True).to(device)
        logits = model(**enc, use_cache=False).logits[0, -1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        top_id = int(torch.argmax(logits).item())
        states[f.case_id] = PromptBaseState(
            case_id=f.case_id,
            base_top_id=top_id,
            base_logprobs=lp.to(torch.float16).cpu(),
        )
    return states


@torch.no_grad()
def eval_evicted_extinction(
    model,
    tokenizer,
    evicted_facts: Sequence[FactExample],
    base_states: dict[int, PromptBaseState],
    device: torch.device,
) -> dict[str, float]:
    """Audit surgical extinction on evicted facts: stale recall, base-top1 restoration, and KL(p_0 || p_t).

    Low stale recall + high base_top1_restore + low evicted_kl_vs_base proves clean surgical
    unlearning rather than collateral degradation.
    """
    if not evicted_facts:
        return {
            "stale_recall": 0.0,
            "base_top1_restore": 0.0,
            "evicted_kl_vs_base": 0.0,
        }

    stale_hits = 0
    restore_hits = 0
    kl_sum = 0.0
    n_kl = 0

    for f in evicted_facts:
        enc = tokenizer(f.prompt, return_tensors="pt", add_special_tokens=True).to(device)
        logits = model(**enc, use_cache=False).logits[0, -1, :].float()
        curr_lp = F.log_softmax(logits, dim=-1)
        top_id = int(torch.argmax(logits).item())
        tid = first_target_token_id(tokenizer, f.target_true)
        stale_hits += int(top_id == tid)

        bs = base_states.get(f.case_id)
        if bs is not None:
            restore_hits += int(top_id == bs.base_top_id)
            base_lp = bs.base_logprobs.to(device=device, dtype=torch.float32)
            base_p = base_lp.exp()
            kl = float((base_p * (base_lp - curr_lp)).sum().item())
            kl_sum += kl
            n_kl += 1

    n = len(evicted_facts)
    return {
        "stale_recall": round(stale_hits / n, 4),
        "base_top1_restore": round(restore_hits / max(n_kl, 1), 4),
        "evicted_kl_vs_base": round(kl_sum / max(n_kl, 1), 5),
    }


def arc_question_prompt(question: ArcQuestion) -> str:
    return f"Question: {question.question}\nAnswer:"


@torch.no_grad()
def score_arc_question(
    model,
    tokenizer,
    question: ArcQuestion,
    device: torch.device,
) -> tuple[int, list[float | None]]:
    """Return the winning choice and mean answer-token log likelihoods."""
    prefix = arc_question_prompt(question)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=True)
    best_score = -1e9
    best_idx = 0
    scores: list[float | None] = []
    for idx, choice in enumerate(question.choices):
        full_ids = tokenizer.encode(f"{prefix} {choice}", add_special_tokens=True)
        if len(full_ids) <= len(prefix_ids):
            scores.append(None)
            continue
        inp = torch.tensor([full_ids], device=device, dtype=torch.long)
        logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
        targets = inp[0, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        start = max(len(prefix_ids) - 1, 0)
        choice_lp = log_probs[start:].gather(1, targets[start:].unsqueeze(1)).squeeze(1)
        score = float(choice_lp.mean().item())
        scores.append(score)
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx, scores


def eval_arc_easy(
    model,
    tokenizer,
    questions: Sequence[ArcQuestion],
    device: torch.device,
) -> float:
    """Length-normalized log-likelihood multiple-choice accuracy on ARC-Easy."""
    correct = sum(score_arc_question(model, tokenizer, q, device)[0] == q.answer_idx for q in questions)
    return correct / len(questions) if questions else 0.0


@torch.no_grad()
def score_fact_subset(
    model,
    tokenizer,
    facts: Sequence[FactExample],
    device: torch.device,
    eval_paraphrase: bool = True,
) -> tuple[float, float]:
    """Compute canonical recall and optional distractor-stripped paraphrase recall on a fact slice."""
    if not facts:
        return 0.0, 0.0
    can_hits = 0
    para_sum = 0.0
    for f in facts:
        ok, _, _, _ = eval_prompt_recall(model, tokenizer, f.prompt, f.target_true, device)
        can_hits += int(ok)
        if eval_paraphrase:
            raw_ps = f.paraphrase_prompts[1:] if len(f.paraphrase_prompts) > 1 else f.paraphrase_prompts
            clean_ps = [strip_distractor_prefix(p, f.subject) for p in raw_ps]
            if clean_ps:
                p_hits = sum(int(eval_prompt_recall(model, tokenizer, p, f.target_true, device)[0]) for p in clean_ps)
                para_sum += p_hits / len(clean_ps)
    n = len(facts)
    return can_hits / n, (para_sum / n if eval_paraphrase else 0.0)


@torch.no_grad()
def eval_checkpoint(
    model,
    tokenizer,
    edited_facts: Sequence[FactExample],
    reg_facts: Sequence[FactExample],
    wt2_val_chunks: Sequence[torch.Tensor],
    c4_val_chunks: Sequence[torch.Tensor],
    kl_chunks: Sequence[torch.Tensor],
    kl_base_lps: Sequence[torch.Tensor],
    arc_questions: Sequence[ArcQuestion],
    device: torch.device,
    eval_arc: bool = True,
    eval_paraphrase: bool = True,
) -> dict:
    """Comprehensive checkpoint evaluation: Old50, Mid50, New50, Reg, WT2/C4 PPL, KL, ARC-Easy."""
    b = len(edited_facts)
    old_slice = edited_facts[: min(50, b)]
    new_slice = edited_facts[max(0, b - 50) :]

    old_acc, old_para = score_fact_subset(model, tokenizer, old_slice, device, eval_paraphrase=eval_paraphrase)
    if b <= 50:
        new_acc, new_para = old_acc, old_para
    else:
        new_acc, new_para = score_fact_subset(model, tokenizer, new_slice, device, eval_paraphrase=eval_paraphrase)

    mid_acc: float | None = None
    mid_para: float | None = None
    if b >= 1025:
        mid_start = max(0, (b // 2) - 25)
        mid_slice = edited_facts[mid_start : mid_start + 50]
        mid_acc, mid_para = score_fact_subset(model, tokenizer, mid_slice, device, eval_paraphrase=eval_paraphrase)

    reg_stats = score_fact_recall(model, tokenizer, reg_facts, device, batch_size=32)
    regs = sum(1 for s in reg_stats.values() if not s.recalled)

    wt2_ppl = eval_ppl(model, wt2_val_chunks, device)
    c4_ppl = eval_ppl(model, c4_val_chunks, device)
    kl_vs_base = eval_kl_vs_base(model, kl_chunks, kl_base_lps, device)
    arc = eval_arc_easy(model, tokenizer, arc_questions, device) if (eval_arc and arc_questions) else None

    return {
        "B": b,
        "old50_acc": round(old_acc, 4),
        "old50_para": round(old_para, 4),
        "mid50_acc": round(mid_acc, 4) if mid_acc is not None else None,
        "mid50_para": round(mid_para, 4) if mid_para is not None else None,
        "new50_acc": round(new_acc, 4),
        "new50_para": round(new_para, 4),
        "regs": regs,
        "n_reg": len(reg_facts),
        "wikitext_ppl": round(wt2_ppl, 3),
        "c4_ppl": round(c4_ppl, 3),
        "kl_vs_base": kl_vs_base,
        "arc_easy": round(arc, 4) if arc is not None else None,
    }
