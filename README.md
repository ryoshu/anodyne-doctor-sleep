# Doctor Sleep

**Active Forgetting, Fluency Healing, and Capacity-Gated Neurogenesis in Continual LLMs**

Follow-up to *Plato's Weight Space* (`10.5281/zenodo.25071816`), *Subspace Auditing*, and *Geometric Wake–Sleep*. All experiments run locally on Apple M5 Pro (48 GB unified memory, PyTorch MPS, `< 11 GB` peak RAM, zero memory leak).

---

## Headline Results

### Part 1: Empirical Saturation Laws (`Llama-3.2-3B`, `B = 4,000`, C4 Sleep every 250 edits)

Base model: WT2 PPL `11.27`, C4 PPL `12.02`, ARC-Easy `71.0%`.

| `B` | `L=5` (`6–10`) WT2 | `L=10` (`4–13`) WT2 | `L=5` KL | `L=10` KL | `L=5` $R_C/R_{C,0}$ | `L=10` $R_C/R_{C,0}$ | `L=5` ARC | `L=10` ARC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 12.83 | 14.14 | 0.120 | 0.206 | 1.06× | 1.05× | 71.0% | 64.0% |
| 1000 | 13.86 | 19.45 | 0.216 | 0.529 | 1.18× | 1.17× | 67.0% | 64.5% |
| 2000 | 17.70 | 29.81 | 0.448 | 1.019 | 1.46× | 1.41× | 62.5% | 48.5% |
| 3000 | 24.05 | 59.56 | 0.805 | 1.806 | 1.81× | 1.77× | 51.0% | 37.0% |
| 4000 | **34.14** | **140.94** | **1.193** | **2.637** | **2.28×** | **2.22×** | **46.0%** | **41.0%** |

- **Key finding:** Widening simultaneous edits (`L=5 → L=10`) *worsens* collapse (`34.14 → 140.94` WT2) because all `B` rank-1 updates hit every layer simultaneously (`R_C/R_{C,0}` saturates at the same rate) while residual-stream distortion compounds across 2× as many layers.

---

### Part 2: Active Forgetting — Rolling LRU Extinction (`Llama-3.2-3B`, `K = 1,000`, `B = 4,000`)

| Condition | WT2 PPL (`B=4k`) | Slope (`1.25k→4k`) | KL (`B=4k`) | $R_C/R_{C,0}$ | ARC (`B=3.5k / 4k`) | Active Window Recall (`B=3k / 4k`) | Evicted Stale (`B=1.25k`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_eviction` | 34.14 | `+1.79 / 250` | 1.193 | 2.28× | 45.5% / 46.0% | — | 76% |
| `lru_precond_only` | 25.63 | `+1.02 / 250` | 0.848 | 1.27× | 53.5% / 50.5% | 93.6% / 96.0% | 72% |
| **`lru_active_trace`** | **12.87** | **`+0.001 / 250`** | **0.154** | **1.25×** | **65.5% / 60.5%** | **84.9% / 80.3%** | **22%** (`EvKL 2.15`) |

- **Key finding:** Unlocking $P_t$ alone (`lru_precond_only`) pins $R_C$ flat (`1.27×`) yet fluency still creeps (`25.63` WT2). Active rank-1 trace subtraction (`lru_active_trace`) completely flattens the post-Sleep fluency floor at `12.85 ± 0.10` for 3,000 straight edits with 0 guard skips across 15,000 float64 SM downdates (`107.4 MB` trace store).

---

### Part 3: Capacity-Gated Neurogenesis (`Llama-3.2-3B`, `B = 4,000`, Unbounded Retention)

| Condition | Tiers | Trigger Steps | WT2 PPL | C4 PPL | KL vs. Base | ARC-Easy | Regs | Gen. Abstain | Mean Era Recall (`0/1k/2k/3k/New`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| Fixed-Dense `L=5` | 1 | — | 34.14 | 33.04 | 1.193 | 46.0% | — | — | `62% / — / 84% / — / 98%` |
| `layer_escalation` | 4 | `1250, 1750, 2250` | 30.84 | 31.35 | 1.058 | 59.5% | 32/100 | N/A | `60% / 64% / 84% / 96% / 100%` |
| `fixed_schedule_routed` | 8 | every `500` | 12.36 | 14.11 | 0.084 | 70.0% | 36/100 | 98.1% | `76% / 68% / 78% / 68% / 96%` (77.2%) |
| **`routed_neurogenesis`** | **4** | **`1250, 2500, 3750`** | **11.78** | **14.22** | **0.065** | **69.0%** | **20/100** | **97.7%** | **`68% / 90% / 86% / 82% / 94%` (84.0%)** |

---

### Part 4: Cross-Architecture Replication (`Gemma-2-2B`, GeGLU, `B = 2,500`, `K = 1,000`)

Base model: WT2 PPL `13.76`, C4 PPL `17.40`, ARC-Easy `81.5%`. Zero-shot transfer of the exact Llama-3.2-3B thermostat (`KL ≥ 0.22` / `R_C_rel ≥ 1.22×`).

| Condition | WT2 PPL | C4 PPL | KL vs. Base | ARC-Easy | Active / Era Recall | Notes |
|---|---:|---:|---:|---:|---|---|
| `no_eviction` | 21.93 | 23.52 | 0.550 | 66.5% | Win `94.4%` | `-15.0 pts` ARC collapse |
| `lru_active_a0.5` | 17.49 | 20.25 | 0.347 | 71.5% | Win `84.1%` | `min_denom = 0.500`, 0 skips |
| `lru_active_a0.75` | 17.09 | 20.16 | 0.309 | 72.5% | Win `87.1%` | `min_denom = 0.250`, 0 skips |
| `lru_active_a1.0` | 17.03 | 20.07 | 0.298 | 74.0% | Win `86.6%` | `min_denom = 0.00023`, 0 skips |
| **`routed_neurogenesis`** | **15.38** | **18.84** | **0.141** | **82.0%** | `72% / 80% / 100%` | **3 tiers** (`1000, 2000`), `98.1%` abstain |

---

## Setup & Reproduction

```bash
uv sync --extra dev
uv run pytest -v

# Part 1: Empirical Saturation Laws
uv run python scripts/run_capacity_law.py --conditions L5 L10 --n-edits 4000

# Part 2: Rolling LRU Extinction
uv run python scripts/run_lru_extinction.py --conditions lru_precond_only lru_active_trace --n-edits 4000 --window-k 1000

# Part 3: Capacity-Gated Neurogenesis
uv run python scripts/run_neurogenesis.py --conditions routed_neurogenesis layer_escalation fixed_schedule_routed --n-edits 4000

# Part 4: Gemma-2-2B Cross-Architecture Replication
uv run python scripts/run_gemma_rep.py --n-edits 2500 --window-k 1000

# Part 6: Functional Impact of Factual Editing
uv run python -m scripts.run_functional_impact

# Generate Figures 1-4 (PNG + PDF)
uv run python scripts/make_figures.py
```

### Part 6 experiment

Part 6 asks whether storing old edits in routed adapters preserves answers to held-out questions better than continuing to merge edits into dense weights. Both arms start from the same Llama-3.2-3B checkpoint and share 4,000 CounterFact edits, layers 6–10, and the C4 Sleep batches. The unedited model and both arms answer the same 200 ARC-Easy questions. Evaluate every 500 edits after Sleep and before any freeze scheduled at that checkpoint. The primary comparison is routed minus dense accuracy at 4,000 edits. Also count which questions each arm preserves or loses relative to the unedited model and check canonical and paraphrase recall for the first and latest 50 edits.

For ARC-Easy, the router selects a tier from the question prompt and uses that decision across all answer choices. Once a tier exists, a second pass disables the frozen adapters on the same routed checkpoint. This measures the effect of enabling the adapters at inference while holding the current dense buffer fixed. The primary arm comparison measures the combined effect of freezing, resetting the active buffer, and conditional access to earlier edits.

Each run writes `experiment.json` with the question panel and edit order, `dense.json` and `routed.json` with per-question predictions, gold-answer margins, and tier IDs, and `summary.json` with paired counts and exact McNemar tests. Use the final checkpoint for the primary comparison. The intermediate tests describe the trajectory within one stream. Use `--seed` to replicate the edit stream and training while keeping the same ARC questions, `--model unsloth/gemma-2-2b` for a second model, or `--smoke` for a four-edit pipeline check with a forced freeze.

### Part 7 experiment

```bash
uv run python -m scripts.run_freeze_timing
```

Compare fixed freezes at edits 1,000, 2,000, and 3,000 with the Part 3 KL and spectral trigger. The adaptive arm enforces a 500-edit minimum between freezes and uses deadlines to reserve enough edits for all three freezes and the final active buffer. Each arm finishes with three rank-256 frozen adapters and 500 deterministically sampled routing keys per adapter. Each adapter is still fit to its entire block. The two schedules may use different amounts of the budget before the endpoint.

The default run uses three orders of the same 4,000 facts. Within each pair, the training seeds, C4 batches, and 200 ARC-Easy questions are shared. The primary comparison is paired ARC accuracy at 4,000 edits, reported for each order and averaged across orders. Report first- and last-cohort paraphrase recall alongside accuracy. The order replicates reuse the facts and questions.

As an exploratory analysis, compare the current count of originally correct ARC answers lost, net ARC accuracy loss, and clean-text KL as predictors of how many originally correct answers change from correct to wrong over the next 250 edits. Exclude intervals that start with an adapter freeze. Report Spearman correlations per arm and per order. ARC scores are used for evaluation only.

Each completed order writes a paired `summary.json`, and the run-level `comparison_*.json` updates as each order finishes. Use `--smoke` to verify the pipeline with eight edits or `--order-seeds` to run selected orders.

### Part 8 experiment

```bash
uv run python -m scripts.run_warning_trigger
````

Fit a warning on eligible, freeze-free intervals from the three fixed Part 7 runs. Predict a high-loss interval, defined by the development upper quartile of newly wrong answers among questions the base model answered correctly. Select a threshold by balanced accuracy from two unlabeled scores, current clean-text KL and current KL plus its positive change since the previous checkpoint in the same buffer.

Lock the selected rule before running on 4,000 new CounterFact case IDs and the next 200 questions in the seeded ARC-Easy panel. Compare the warning with fixed timing and the original adaptive trigger. All arms share the same stream, C4 batches, and final budget of three rank-256 adapters and 500 keys per adapter. The primary outcome is the lowest of the 16 post-Sleep ARC-Easy checkpoints. Report checkpoint-average and final accuracy, edited-fact recall, and the held-out forecasting performance measured on eligible fixed-arm intervals. The controller uses only clean-text KL; ARC labels are used in development and evaluation.

Use `--calibrate-only` to inspect the selected rule and `--smoke` for an eight-edit run. Results go to `results/part8_warning_trigger`.

All three arms completed 4,000 edits. The calibrated warning froze at KL 0.12819 and scored **63.0% at its worst checkpoint, 68.8% on average, and 64.5% at the endpoint**. The original adaptive trigger scored **63.0%, 66.8%, and 71.5%**, respectively. The warning retained more of both sampled edit cohorts on paraphrases, and its forecast achieved **50% balanced accuracy** over eight eligible held-out intervals. [Part 8 results](RESULTS.md#part-8-held-out-test-of-an-early-freeze-warning)
