"""Dataset loading, model helpers, CounterFact splits, WikiText-2, C4, and ARC-Easy."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class FactExample:
    case_id: int
    subject: str
    prompt: str
    target_true: str
    relation_id: str
    paraphrase_prompts: list[str]
    neighborhood_prompts: list[str]


@dataclass
class RecallStat:
    case_id: int
    recalled: bool
    target_rank: int
    target_prob: float
    predicted_token: str


@dataclass
class ArcQuestion:
    question: str
    choices: list[str]
    answer_idx: int


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model_and_tokenizer(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


def first_target_token_id(tokenizer, target_str: str) -> int:
    """Return the first token ID of `target_str` with a leading space."""
    text = target_str if target_str.startswith(" ") else f" {target_str}"
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        ids = tokenizer.encode(target_str, add_special_tokens=False)
    return int(ids[0])


def find_last_subject_token_idx(tokenizer, prompt: str, subject: str) -> int:
    """Return the token index of the last token belonging to `subject` in `prompt`."""
    char_start = prompt.find(subject)
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=True)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]

    if char_start == -1:
        return len(input_ids) - 1

    char_end = char_start + len(subject)
    last_idx = None
    for idx, (s, e) in enumerate(offsets):
        if e == 0 and s == 0:
            continue
        if s < char_end and e > char_start:
            last_idx = idx

    return last_idx if last_idx is not None else len(input_ids) - 1


def strip_distractor_prefix(prompt: str, subject: str) -> str:
    """Strip CounterFact's random prepended distractor sentence before `subject`."""
    idx = prompt.find(subject)
    if idx <= 0:
        return prompt.strip()
    prefix = prompt[:idx]
    cut = -1
    for sep in (". ", "! ", "? ", "\n"):
        pos = prefix.rfind(sep)
        if pos != -1:
            cut = max(cut, pos + len(sep))
    return prompt[cut:].strip() if cut != -1 else prompt.strip()


def load_counterfact(
    dataset_name: str = "azhx/counterfact",
    split: str = "train",
    max_examples: int | None = None,
) -> list[FactExample]:
    """Load CounterFact examples with paraphrases and neighborhood prompts."""
    ds = load_dataset(dataset_name, split=split)
    examples: list[FactExample] = []

    for i, row in enumerate(ds):
        if max_examples is not None and len(examples) >= max_examples:
            break

        if "requested_rewrite" in row and isinstance(row["requested_rewrite"], dict):
            rw = row["requested_rewrite"]
            subject = rw["subject"].strip()
            prompt_template = rw["prompt"]
            prompt = prompt_template.format(subject) if "{}" in prompt_template else prompt_template
            target_true = (
                rw["target_true"]["str"].strip()
                if isinstance(rw["target_true"], dict)
                else str(rw["target_true"]).strip()
            )
            relation_id = rw.get("relation_id", "")
        else:
            subject = str(row["subject"]).strip()
            prompt = str(row["prompt"])
            target_true = str(row["target_true"]).strip()
            relation_id = str(row.get("relation_id", ""))

        if subject not in prompt:
            continue

        paraphrases = [p for p in row.get("paraphrase_prompts", []) if isinstance(p, str) and p.strip()]
        neighborhood = [p for p in row.get("neighborhood_prompts", []) if isinstance(p, str) and p.strip()]

        examples.append(
            FactExample(
                case_id=int(row.get("case_id", i)),
                subject=subject,
                prompt=prompt,
                target_true=target_true,
                relation_id=relation_id,
                paraphrase_prompts=paraphrases,
                neighborhood_prompts=neighborhood,
            )
        )

    return examples


@torch.no_grad()
def score_fact_recall(
    model,
    tokenizer,
    facts: Iterable[FactExample],
    device: torch.device,
    batch_size: int = 32,
    desc: str = "Scoring recall",
    show_progress: bool = False,
) -> dict[int, RecallStat]:
    """Evaluate greedy next-token recall and rank of `target_true` for each fact."""
    facts_list = list(facts)
    stats: dict[int, RecallStat] = {}

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    try:
        iterator = range(0, len(facts_list), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc=desc)
        for start in iterator:
            batch = facts_list[start : start + batch_size]
            prompts = [f.prompt for f in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            probs = torch.softmax(logits, dim=-1)

            for idx, fact in enumerate(batch):
                tid = first_target_token_id(tokenizer, fact.target_true)
                row_logits = logits[idx]
                top_id = int(torch.argmax(row_logits).item())
                target_logit = row_logits[tid]
                rank = int((row_logits > target_logit).sum().item()) + 1
                prob = float(probs[idx, tid].item())
                stats[fact.case_id] = RecallStat(
                    case_id=fact.case_id,
                    recalled=(top_id == tid),
                    target_rank=rank,
                    target_prob=prob,
                    predicted_token=tokenizer.decode([top_id]),
                )
    finally:
        tokenizer.padding_side = orig_padding_side

    return stats


def load_regression_and_unseen_facts(
    all_cf: list[FactExample],
    n_edits: int,
    n_reg: int = 100,
    seed: int = 42,
    sibling_cache_dir: Path | None = None,
    cache_path: Path | None = None,
    model=None,
    tokenizer=None,
    device: torch.device | None = None,
    exclude_edit_ids: set[int] | None = None,
) -> tuple[list[FactExample], list[FactExample]]:
    """Load disjoint regression facts and unseen CounterFact edit pool.

    Reuses sibling cache when sufficient unseen facts exist; otherwise scores CounterFact
    recall on the provided model and optionally caches the scored stats to `cache_path`.
    """
    excluded = exclude_edit_ids or set()
    if sibling_cache_dir is not None:
        splits_path = sibling_cache_dir / "splits.json"
        recall_path = sibling_cache_dir / "recipient_recall.json"
        if splits_path.exists() and recall_path.exists():
            splits_raw = json.loads(splits_path.read_text())
            reg_facts = [FactExample(**x) for x in splits_raw["regression"]][:n_reg]
            exclude_ids = {f.case_id for f in reg_facts}

            raw_recall = json.loads(recall_path.read_text())
            stats = {int(k): RecallStat(**v) for k, v in raw_recall.items()}
            pool = [
                f
                for f in all_cf
                if f.case_id not in exclude_ids
                and f.case_id not in excluded
                and f.case_id in stats
                and not stats[f.case_id].recalled
                and len(f.paraphrase_prompts) >= 2
            ]
            if len(pool) >= n_edits:
                random.Random(seed).shuffle(pool)
                return reg_facts, pool[:n_edits]

    if cache_path is not None and cache_path.exists():
        raw = json.loads(cache_path.read_text())
        reg_facts = [FactExample(**x) for x in raw["regression"]][:n_reg]
        pool = [FactExample(**x) for x in raw["unseen"] if x["case_id"] not in excluded]
        if len(pool) >= n_edits:
            random.Random(seed).shuffle(pool)
            return reg_facts, pool[:n_edits]

    if model is None or tokenizer is None or device is None:
        raise ValueError(
            "Insufficient cached unseen facts; provide (model, tokenizer, device) to score CounterFact recall."
        )

    rng = random.Random(seed)
    shuffled = [f for f in all_cf if f.case_id not in excluded]
    rng.shuffle(shuffled)
    subset = shuffled[: min(len(shuffled), max(n_edits * 3 + n_reg * 4, 8000))]
    stats = score_fact_recall(model, tokenizer, subset, device, batch_size=32, show_progress=True)
    known = [f for f in subset if stats[f.case_id].recalled]
    unseen = [f for f in subset if not stats[f.case_id].recalled and len(f.paraphrase_prompts) >= 2]
    reg_facts = known[:n_reg]
    exclude_ids = {f.case_id for f in reg_facts}
    pool = [f for f in unseen if f.case_id not in exclude_ids]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "regression": [f.__dict__ for f in reg_facts],
                    "unseen": [f.__dict__ for f in pool],
                }
            )
        )

    return reg_facts, pool[:n_edits]


def load_wikitext_chunks(
    tokenizer,
    split: str = "train",
    n_chunks: int = 128,
    seq_len: int = 128,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
) -> list[torch.Tensor]:
    """Load non-empty WikiText-2 text chunks tokenized to at most `seq_len` tokens."""
    ds = load_dataset(dataset_name, dataset_config, split=split)
    chunks: list[torch.Tensor] = []
    for row in ds:
        text = row["text"].strip()
        if len(text) < 80:
            continue
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"]
        if ids.shape[1] >= 16:
            chunks.append(ids)
            if len(chunks) >= n_chunks:
                break
    return chunks


def load_c4_chunks(
    tokenizer,
    n_train: int = 800,
    n_val: int = 64,
    seq_len: int = 128,
    cache_path: Path | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Stream held-out C4 English web-text chunks for C4 Sleep and OOD PPL (with optional disk cache)."""
    if cache_path is not None and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if len(cached["train"]) >= n_train and len(cached["val"]) >= n_val:
            return cached["train"][:n_train], cached["val"][:n_val]

    ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    all_chunks: list[torch.Tensor] = []
    need = n_train + n_val
    for row in ds:
        text = row["text"].strip()
        if len(text) < 120:
            continue
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"]
        if ids.shape[1] >= 32:
            all_chunks.append(ids)
            if len(all_chunks) >= need:
                break

    train_chunks = all_chunks[:n_train]
    val_chunks = all_chunks[n_train : n_train + n_val]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"train": train_chunks, "val": val_chunks}, cache_path)

    return train_chunks, val_chunks


def load_arc_easy(n_questions: int = 200, seed: int = 42) -> list[ArcQuestion]:
    """Load `n_questions` multiple-choice items from ARC-Easy test split."""
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    items: list[ArcQuestion] = []
    for row in ds:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        ans_key = row["answerKey"]
        if ans_key not in labels:
            continue
        items.append(
            ArcQuestion(
                question=row["question"],
                choices=list(texts),
                answer_idx=labels.index(ans_key),
            )
        )
    random.Random(seed).shuffle(items)
    return items[:n_questions]
