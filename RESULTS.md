# Doctor Sleep — Experimental Results & Write-Up

**Active Forgetting, Fluency Healing, and Capacity-Gated Neurogenesis in Continual LLMs**  
**Hardware:** Local Apple M5 Pro (48 GB unified memory, PyTorch MPS, `< 11 GB` peak RAM, zero memory leak across ~11.5 hours of continual editing)  
**Models:** `unsloth/Llama-3.2-3B` (SwiGLU, Parts 1–3) and `unsloth/gemma-2-2b` (GeGLU, Part 4)  
**Core Setup:** Online `float64` Sherman–Morrison $C^{-1}$-LoRA (**Wake**, rank-1 on `mlp.down_proj`, 5 steps/edit) alternated with unlabeled 50-step rank-8 **C4 Sleep** every 250 edits.

---

## Executive Summary

Fixed-weight continual learning faces a hard geometric ceiling: an MLP's low-variance activation tail has finite capacity $O(d_{\text{in}})$. Once saturated, online preconditioners inevitably push new edits into medium-variance directions, causing irreversible post-Sleep perplexity creep and general-capability collapse.

Across four experiments spanning up to `B = 4,000` sequential CounterFact edits, we establish four main results:
1. **Widening the active edit band (`L=5 → L=10`) does *not* increase capacity—it accelerates collapse** (`WT2 34.14 → 140.94`), because every edit still writes into all active layers simultaneously while compounding residual-stream distortion.
2. **Active Forgetting (`lru_active_trace`) enables flat, indefinite bounded-capacity operation**, pinning post-Sleep WT2 PPL at **`12.87`** (`+0.001 PPL / 250 edits` from `B = 1,250 → 4,000`) with zero downdate guard skips—whereas unlocking $P_t$ alone (`lru_precond_only`) still creeps (`25.63`).
3. **Capacity-Gated Routed Neurogenesis (`routed_neurogenesis`) enables unbounded retention with minimal growth**: triggered by an unlabeled intrinsic thermostat (`KL ≥ 0.22` or `R_C / R_{C,0} ≥ 1.22×`), it spawns just **4 tiers** over `B = 4,000`, holding **`WT2 = 11.78`** (base `11.27`), **`KL = 0.065`**, **`ARC-Easy = 69.0%`**, **`84.0%`** mean multi-era recall, and **`97.7%`** general-text abstention—decisively outperforming both disjoint layer escalation (`WT2 30.84`) and naive fixed-schedule expansion (`8` tiers).
4. **Zero-shot cross-architecture transfer holds on `Gemma-2-2B` (GeGLU):** the exact same thermostat spawns **3 tiers** over `B = 2,500`, keeping **`WT2 = 15.38`** (vs. `21.93` fixed-dense) and **`ARC-Easy = 82.0%`** (`+0.5 pts` above base), while damped LRU downdating (`α = 0.75`) matches full downdating with a **1,000× larger numerical stability margin**.

---

## Part 1: Empirical Saturation Laws & The Unlabeled Thermostat

**Question:** Where does fixed-dense Geometric Wake–Sleep saturate, does doubling edited layers (`L=5 → L=10`) double capacity, and do incoming Wake $R_C / R_{C,0}$ and post-Sleep `KL(p_0 || p_t)` predict saturation without labels?

![Part 1 Saturation Laws](figures/fig1_saturation_laws.png)

### Quantitative Trajectory (`Llama-3.2-3B`, Base: WT2 `11.27`, C4 `12.02`, ARC-Easy `71.0%`)

| `B` | `L=5` (`6–10`) WT2 | `L=10` (`4–13`) WT2 | `L=5` KL | `L=10` KL | `L=5` $R_C/R_{C,0}$ | `L=10` $R_C/R_{C,0}$ | `L=5` Old50 | `L=10` Old50 | `L=5` ARC | `L=10` ARC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 11.97 | 12.38 | 0.052 | 0.081 | 1.00× | 1.00× | 90% | 80% | — | — |
| 500 | 12.83 | 14.14 | 0.120 | 0.206 | 1.06× | 1.05× | 74% | 64% | 71.0% | 64.0% |
| 1000 | 13.86 | 19.45 | 0.216 | 0.529 | 1.18× | 1.17× | 76% | 66% | 67.0% | 64.5% |
| 2000 | 17.70 | 29.81 | 0.448 | 1.019 | 1.46× | 1.41× | 78% | 58% | 62.5% | 48.5% |
| 3000 | 24.05 | 59.56 | 0.805 | 1.806 | 1.81× | 1.77× | 70% | 46% | 51.0% | 37.0% |
| 4000 | **34.14** | **140.94** | **1.193** | **2.637** | **2.28×** | **2.22×** | **62%** | **50%** | **46.0%** | **41.0%** |

### Write-Up & Interpretation
Contrary to the naive intuition that editing twice as many layers (`L=5 → L=10`) should halve floor creep, simultaneous `L=10` editing **catastrophically accelerates collapse** (`140.94` vs. `34.14` WT2 PPL at `B = 4,000`). The spectral gauge explains why: because every Wake edit writes a rank-1 key update into *all* active layers simultaneously, per-layer subspace saturation $R_C / R_{C,0}$ rises at virtually the **exact same rate** in `L=5` (`2.28×`) and `L=10` (`2.22×`), while residual-stream distortion compounds across twice as many layers (`KL` is ~2.2× higher right from `B = 1,000`).

This directly motivates the two Doctor Sleep mechanisms: breaking the dense ceiling requires either **reclaiming capacity via Active Forgetting** (Part 2) or **partitioning edits sequentially into isolated tiers** (Part 3). Moreover, `L=5` exhibits a clean saturation knee at `B = 1,000–1,250` (`KL ≈ 0.22`, `R_C / R_{C,0} ≈ 1.22×`), providing an unlabeled intrinsic thermostat for Part 3.

*Logs:* [L5_B4000_seed42.json](results/part1_capacity_law/L5_B4000_seed42.json), [L10_B4000_seed42.json](results/part1_capacity_law/L10_B4000_seed42.json)

---

## Part 2: Active Forgetting — Rolling LRU Extinction

**Question:** Under a rolling capacity window `K = 1,000` over `B = 4,000` edits, does unlocking $P_t$ via `float64` Sherman–Morrison downdating alone (`lru_precond_only`) allow Sleep + Wake to passively reclaim capacity, or must the model actively subtract stored rank-1 weight traces (`lru_active_trace`)?

![Part 2 LRU Extinction](figures/fig2_lru_extinction.png)

### Quantitative Comparison (`Llama-3.2-3B`, `L=5`, `K = 1,000`, `B = 4,000`)

| Condition | WT2 PPL (`B=4k`) | Post-Sleep Slope (`1.25k→4k`) | KL (`B=4k`) | $R_C/R_{C,0}$ (`B=4k`) | ARC (`B=3.5k / 4k`) | Active Window Recall (`B=3k / 4k`) | Evicted First-50 at `B=1.25k` |
|---|---:|---:|---:|---:|---:|---:|---|
| `no_eviction` | 34.14 | `+1.79 / 250` | 1.193 | 2.28× | 45.5% / 46.0% | — | Stale `76%` |
| `lru_precond_only` | 25.63 | `+1.02 / 250` | 0.848 | 1.27× | 53.5% / 50.5% | 93.6% / 96.0% | Stale `72%`, `EvKL 15.43` |
| **`lru_active_trace`** | **12.87** | **`+0.001 / 250`** | **0.154** | **1.25×** | **65.5% / 60.5%** | **84.9% / 80.3%** | **Stale `22%`, Restore `36%`, `EvKL 2.15`** |

### Write-Up & Interpretation
Part 2 yields a decisive mechanistic separation between **preconditioner reclamation** and **weight-space reclamation**:
- **`lru_precond_only`** successfully prevents preconditioner saturation—pinning $R_C / R_{C,0}$ flat at `1.25–1.27×` from `B = 1,250 → 4,000`—yet post-Sleep WT2 PPL **still creeps to `25.63`** (`KL → 0.848`, `ARC → 50.5%`) because the stale rank-1 deltas remain physically accumulated in `mlp.down_proj.weight`.
- **`lru_active_trace`** (batched coordinated `float64` downdating + explicit subtraction of stored `fp16` rank-1 traces right before each C4 Sleep cycle, costing only `107.4 MB` for `K = 1,000` facts) **completely flattens the post-Sleep fluency floor**: WT2 stays at **`12.85 ± 0.10`** (`+0.001 PPL / 250 edits`, beating the `≤ +0.10` kill-test gate by two orders of magnitude) and KL stays pinned at **`0.12–0.15`** for 3,000 straight edits with **0 guard skips** across 15,000 float64 downdates.
- Immediately upon evicting facts `1–50` at `B = 1,250`, stale recall drops from `76% → 22%`, base top-1 agreement jumps from `4% → 36%`, and evicted-prompt KL drops from `15.43 → 2.15`, proving surgical extinction rather than collateral degradation.

*Logs:* [lru_precond_only](results/part2_lru_extinction/lru_precond_only_K1000_B4000_a1.0_eta1.0_seed42.json), [lru_active_trace](results/part2_lru_extinction/lru_active_trace_K1000_B4000_a1.0_eta1.0_seed42.json)

---

## Part 3: Capacity-Gated Neurogenesis (Unbounded Retention)

**Question:** When forgetting is unacceptable (all `B = 4,000` facts must be retained), can the unlabeled Part 1 thermostat (`ΔKL ≥ 0.22` or `R_C / R_{C,0} ≥ 1.22×`) trigger minimal on-demand parameter growth—and how does zero-overhead disjoint **layer-band escalation** compare against **key-bank routed SVD-LoRA tiers**?

![Part 3 Neurogenesis](figures/fig3_neurogenesis.png)

### Quantitative Comparison (`Llama-3.2-3B`, `B = 4,000`)

| Condition | Tiers | Trigger Steps | WT2 PPL | C4 PPL | KL vs. Base | ARC-Easy | Regs | Gen. Abstain | Multi-Era Recall (`0 / 1k / 2k / 3k / New`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| Fixed-Dense `L=5` | 1 | — | 34.14 | 33.04 | 1.193 | 46.0% | — | — | `62% / — / 84% / — / 98%` |
| `layer_escalation` | 4 | `1250, 1750, 2250` | 30.84 | 31.35 | 1.058 | 59.5% | 32/100 | N/A | `60% / 64% / 84% / 96% / 100%` |
| `fixed_schedule_routed` | 8 | every `500` | 12.36 | 14.11 | 0.084 | 70.0% | 36/100 | 98.1% | `76% / 68% / 78% / 68% / 96%` (mean `77.2%`) |
| **`routed_neurogenesis`** | **4** | **`1250, 2500, 3750`** | **11.78** | **14.22** | **0.065** | **69.0%** | **20/100** | **97.7%** | **`68% / 90% / 86% / 82% / 94%` (mean `84.0%`)** |

### Write-Up & Interpretation
The architectural fork resolves cleanly in favor of **`routed_neurogenesis`**:
- **`layer_escalation`** (`6–10 → 11–15 → 16–20 → 21–25`) improves ARC-Easy over fixed-dense `L=5` (`59.5%` vs. `46.0%`), but deeper MLP bands (`11–15` and `16–20`) saturate in just 500 edits each because factual-editing leverage is localized to early-mid layers, leaving final WT2 PPL at `30.84`.
- **`routed_neurogenesis`** freezes each saturated `6–10` delta as a rank-256 SVD LoRA tier keyed by its L2-normalized entry-layer activations, resets the active dense buffer & $P_t \leftarrow P_0$, and routes in a single forward pass with an abstention threshold (`τ = 0.85`).
- Because **97.7%** of general WT2/C4 text abstains (never firing frozen tiers), `routed_neurogenesis` finishes `B = 4,000` at **`WT2 = 11.78`** (`+0.51` over base), **`KL = 0.065`** (18× lower than fixed-dense), and **`ARC-Easy = 69.0%`** (within 2 pts of base)—while spawning **half as many tiers** (`4` vs. `8`) as `fixed_schedule_routed` and beating it on WT2, KL, regressions (`20` vs. `36`), and mean multi-era recall (`84.0%` vs. `77.2%`), at a total MPS overhead of just **`+0.29 GB`**.

*Logs:* [routed_neurogenesis](results/part3_neurogenesis/routed_neurogenesis_B4000_seed42.json), [layer_escalation](results/part3_neurogenesis/layer_escalation_B4000_seed42.json), [fixed_schedule_routed](results/part3_neurogenesis/fixed_schedule_routed_B4000_seed42.json)

---

## Part 4: Cross-Architecture Replication on `Gemma-2-2B` (GeGLU)

**Question:** Do active-trace LRU extinction (with damped downdating $\alpha \in \{0.5, 0.75, 1.0\}$ for Gemma's steeper GeGLU spectrum) and capacity-gated routed neurogenesis replicate zero-shot on `unsloth/gemma-2-2b` (`B = 2,500`, `K = 1,000`)?

![Part 4 Gemma-2-2B Replication](figures/fig4_gemma_replication.png)

### Quantitative Comparison (`Gemma-2-2B`, Base: WT2 `13.76`, C4 `17.40`, ARC-Easy `81.5%`)

| Condition | WT2 PPL | C4 PPL | KL vs. Base | ARC-Easy | Active / Era Recall | Stability / Tiers |
|---|---:|---:|---:|---:|---|---|
| `no_eviction` | 21.93 | 23.52 | 0.550 | 66.5% | Win `94.4%` | `-15.0 pts` ARC drop |
| `lru_active_a0.5` | 17.49 | 20.25 | 0.347 | 71.5% | Win `84.1%` | `min_denom = 0.500`, 0 skips |
| `lru_active_a0.75` | 17.09 | 20.16 | 0.309 | 72.5% | Win `87.1%` | `min_denom = 0.250`, 0 skips |
| `lru_active_a1.0` | 17.03 | 20.07 | 0.298 | 74.0% | Win `86.6%` | `min_denom = 0.00023`, 0 skips |
| **`routed_neurogenesis`** | **15.38** | **18.84** | **0.141** | **82.0%** | `Old50 72% / Mid50 80% / New50 100%` | **3 tiers** (`1000, 2000`), `98.1%` abstain |

### Write-Up & Interpretation
Both Doctor Sleep mechanisms replicate cleanly on Gemma-2-2B's GeGLU architecture:
- **Zero-shot thermostat transfer:** Without retuning a single hyperparameter (`KL ≥ 0.22` / `R_C_rel ≥ 1.22×`, `τ = 0.85`), `routed_neurogenesis` triggers at `1,000` and `2,000` (`3` tiers total, `+0.18 GB` MPS), cuts KL by **3.9×** (`0.550 → 0.141`), holds WT2 at `15.38` (vs. `21.93`), achieves **`98.1%`** general-text abstention, and preserves **`ARC-Easy = 82.0%`** (`+0.5 pts` above base vs. `66.5%` under no eviction).
- **Damped downdating trade-off:** All three $\alpha$ values achieve zero guard skips and substantially outperform `no_eviction`, with **`α = 0.75`** hitting the optimal operating point—matching `α = 1.0` fluency (`17.09` vs. `17.03` WT2) and achieving the highest active-window recall (`87.1%`) while keeping the Sherman–Morrison denominator **1,000× further from singularity** (`min_denom = 0.250` vs. `0.00023`).

*Logs:* [no_eviction](results/part4_gemma_rep/no_eviction_B2500_seed42.json), [lru_active_a0.5](results/part4_gemma_rep/lru_active_a0.5_B2500_seed42.json), [lru_active_a0.75](results/part4_gemma_rep/lru_active_a0.75_B2500_seed42.json), [lru_active_a1.0](results/part4_gemma_rep/lru_active_a1.0_B2500_seed42.json), [routed_neurogenesis](results/part4_gemma_rep/routed_neurogenesis_B2500_seed42.json)

---

## Part 5 (Extension): Noisy Sleep & Synaptic Homeostasis — Memory-Free Active Forgetting

**Question:** Can we eliminate Part 2's `107.4 MB` per-fact rank-1 trace bank entirely—achieving $O(1)$ / zero-memory active forgetting—by injecting structured noise or exponential downscaling into the bottom-50% low-variance tail of $C_0$ during Sleep (Tononi & Cirelli's *Synaptic Homeostasis Hypothesis*)?

![Part 5 Synaptic Homeostasis](figures/fig5_homeostasis.png)

### Quantitative Comparison (`Llama-3.2-3B`, `L=5`, `K = 1,000`, `B = 2,500`)

| Condition | Trace Memory | WT2 PPL | C4 PPL | KL vs. Base | ARC-Easy | Active Window (`K=1k`) | Old50 / New50 | $\|\Delta W\|_F / \|W_0\|_F$ |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `lru_precond_only` (Part 2) | 0 MB | 19.37 | 21.25 | 0.532 | 61.0% | — | `82% / 100%` | — |
| `lru_active_trace` (Part 2) | 107.4 MB | 12.88 | 14.76 | 0.142 | 65.0% | — | `62% / 96%` | — |
| `isotropic_noise_sleep` | 0 MB | 18.38 | 21.09 | 0.507 | 63.5% | 94.3% | `88% / 98%` | 1.119 (grows) |
| `tail_noise_sleep` | 0 MB | 19.25 | 21.18 | 0.553 | 62.5% | 93.6% | `84% / 100%` | 1.125 (grows) |
| **`tail_shrinkage_full_weight`** ($W \leftarrow W - 0.20 W \Pi_{\text{tail}}$) | **0 MB (no $W_0$)** | **13.25** | **15.16** | **0.197** | **66.0%** | **89.4%** | **`78% / 98%`** | **0.804 (saturates)** |
| **`tail_shrinkage_sleep`** ($\Delta W \leftarrow \Delta W - 0.20 \Delta W \Pi_{\text{tail}}$) | **$O(1)$ (0 traces)** | **12.23** | **13.69** | **0.082** | **70.0%** | **84.9%** | **`70% / 98%`** | **0.514 (fixed point!)** |
| **`uniform_shrinkage_sleep`** (norm-matched $\Delta W$ decay) | **$O(1)$ (0 traces)** | **12.12** | **13.39** | **0.096** | **71.5%** | **89.1%** | **`74% / 100%`** | **0.479 (fixed point!)** |

### Write-Up & Interpretation
The geometric prediction separates **noise** from **contractive downscaling**—and the norm-matched control isolates **magnitude** from **spectral targeting**:
- **Pure noise fails to flatten the floor:** Both `isotropic_noise_sleep` (`WT2 18.38`) and `tail_noise_sleep` (`WT2 19.25`) diverge in relative delta norm (`0.344 → 1.125`) and match `lru_precond_only` (`19.37`) because zero-mean noise increases $\mathbb{E}[\|\Delta W\|_F^2]$ rather than contracting it.
- **Norm-matched uniform shrinkage matches or beats tail shrinkage on $\Delta W$:** At the exact same per-layer removed Frobenius norm (`10.05%` vs. `9.90%` final pre-merge perturbation), `uniform_shrinkage_sleep` achieves **`WT2 = 12.12`**, **`C4 = 13.39`**, **`KL = 0.096`**, **`ARC-Easy = 71.5%`**, and **`89.1%`** active-window recall (vs. `12.23`, `13.69`, `0.082`, `70.0%`, `84.9%` for `tail_shrinkage_sleep`). Because $C^{-1}$-preconditioned Wake edits already live predominantly in the low-variance tail, uniform delta contraction toward $W_0$ captures the fluency benefit without an explicit tail projector $\Pi_{\text{tail}}$.
- **Neither contraction rule solves selective expiry:** Both leave `56–60%` stale recall (`EvKL 15.60–15.89`, `4%` base top-1 restoration) vs. `44%` (`EvKL 8.40`, `14%` restoration) for stored-trace subtraction.
- **Strictly zero-memory homeostasis (`tail_shrinkage_full_weight`):** Even shrinking the live weights $W$ directly in the bottom-50% tail of $C_0$—without storing *either* $W_0$ or any per-fact traces—achieves **`WT2 = 13.25`**, **`ARC-Easy = 66.0%`**, and **`89.4%`** active-window recall.

*Logs:* [isotropic_noise](results/part5_homeostasis/isotropic_noise_sleep_n0.015_B2500_seed42.json), [tail_noise](results/part5_homeostasis/tail_noise_sleep_n0.015_B2500_seed42.json), [tail_shrinkage_sleep](results/part5_homeostasis/tail_shrinkage_sleep_g0.2_B2500_seed42.json), [uniform_shrinkage_sleep](results/part5_homeostasis/uniform_shrinkage_sleep_g0.2_B2500_seed42.json), [tail_shrinkage_full_weight](results/part5_homeostasis/tail_shrinkage_full_weight_g0.2_B2500_seed42.json)

## Part 8: Held-out test of an early freeze warning

All three arms completed 4,000 Llama-3.2-3B edits using facts disjoint from Part 7 and a separate panel of 200 ARC-Easy questions. The unedited model scored 72.0%. Each arm finished with three rank-256 adapters and 500 routing keys per adapter. The primary outcome was the lowest of 16 post-Sleep checkpoints.

| Schedule | Freeze steps | Lowest ARC-Easy | Mean ARC-Easy | Final ARC-Easy | Oldest / latest 50 paraphrase recall |
|---|---|---:|---:|---:|---:|
| Fixed | 1,000 / 2,000 / 3,000 | 62.0% | 67.9% | 62.0% | 64% / 92% |
| Original adaptive | 1,250 / 2,500 / 3,750 | **63.0%** | 66.8% | **71.5%** | 52% / 86% |
| Calibrated KL warning | 750 / 1,500 / 2,250 | **63.0%** | **68.8%** | 64.5% | **70% / 96%** |

Calibration selected current clean-text KL at a threshold of 0.12819, with 77.8% balanced accuracy across 24 development intervals. A high-loss interval meant at least nine previously correct answers becoming wrong at the next checkpoint. On the held-out fixed arm the warning got four of eight forecasts right, with two in each confusion-matrix cell and 50% balanced accuracy.

The warning raised the minimum by one percentage point over fixed timing and tied the original trigger. All three arms scored 63.0% at edit 750, before the first warning freeze. The warning used its final freeze at edit 2,250, leaving 1,750 edits in the active buffer. Its final clean-text KL was 0.369 versus 0.052 for the original trigger, which froze last at edit 3,750. This run shows a trade-off between average accuracy, final accuracy, and sampled recall. It evaluates one new edit stream and one 200-question panel.

The completed local run is under `results/part8_warning_trigger/retry/B4000_seed45`. Use its `summary.json` and three arm logs for the checkpoint and question-level data.
