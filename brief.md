# Research Brief: Doctor Sleep — Active Forgetting, Fluency Healing, and Capacity-Gated Neurogenesis in Continual LLMs

**Working Title:** *Doctor Sleep: Active Forgetting, Fluency Healing, and Capacity-Gated Neurogenesis in Continual LLMs*  
**Date:** December 2026  
**Hardware:** Local Apple M5 Pro (48 GB unified memory, PyTorch MPS, `< 20 GB` peak RAM)  
**Lineage:** Follow-up to *Plato's Weight Space* (`10.5281/zenodo.25071816`), *Subspace Auditing* (`../subspace-auditing`), and *Geometric Wake–Sleep* (`../wake-sleep-scaling`).

---

## 1. Motivation & The Open Discovery from `wake-sleep-scaling`

In `wake-sleep-scaling`, alternating online `float64` Sherman–Morrison $C^{-1}$-LoRA edits (**Wake**) with periodic 50-step unlabeled SFT (**Sleep**) dramatically delayed collapse out to `B = 2,000` (`62.31 → 14.76` WT2 PPL on 3-seed `Llama-3.2-3B`; `137.63 → 16.62` on `Gemma-2-2B`) via perpendicular functional compensation ($\Delta W_s^\perp \approx 100\%$ of recovery, $\Delta W_s^\parallel = 0\%$).

However, two quantitative findings exposed the **finite geometric ceiling** of a fixed dense subspace:
1. **Post-Sleep Floor Creep:** Even under 8 Sleep cycles (`wake_sleep_250`, 5 layers `6–10`), the post-Sleep perplexity floor still creeps upward at **`~+0.55–0.60 PPL` per 250 edits** after `B ≈ 750` (and `ARC-Easy` drifts `~-0.9 pts / 250 edits`).
2. **Corpus-Dependent Recovery:** A single 50-step **C4 Sleep** pass outperformed WikiText-2 Sleep on every general metric (`WT2 13.44` vs. `15.36`, `KL 0.165` vs. `0.419`, `ARC-Easy 70.0%` vs. `66.0%`).

A fixed dense MLP's low-variance tail has finite capacity $O(d_{\text{in}})$. Once that tail saturates, `P_t` inevitably begins pushing Wake edits into medium-variance directions, causing irreversible floor creep. **True indefinite continual learning therefore requires two missing biological mechanisms—both grounded in the same activation second-moment geometry:**
1. **Active Forgetting (LRU Extinction):** Peacefully putting stale/unaccessed memory traces to sleep to reclaim subspace capacity for **bounded-capacity indefinite operation**.
2. **Capacity-Gated Neurogenesis:** Using the **intrinsic post-Sleep floor** (unlabeled KL/PPL drift + incoming Wake spectral ratio $R_C$) as a geometric thermostat that allocates new weights *only* when the dense low-variance tail actually saturates—enabling **unbounded lifelong retention** without arbitrary per-task adapter bloat.

---

## 2. Prior Art & Differentiation

- **Biologically Inspired LLM Sleep (*Language Models Need Sleep*, Behrouz, Mirrokni, et al., Google Research; WSCL):** Allocates new sparse experts/MoE parameters on a fixed or task-boundary schedule using synthetic dreaming. *Difference:* **Doctor Sleep** uses **zero synthetic dreaming**, runs **fixed-weight Geometric Wake–Sleep** until an **unlabeled geometric saturation signal** proves capacity is exhausted, and contrasts **fixed-capacity active forgetting (LRU)** against **on-demand neurogenesis**.
- **Lifelong Editing & Unlearning (`RLSEdit`, `AlphaEdit`, `VR-WhitenLoRA`, `UnKE`):** Focus on pushing fixed-weight edit counts higher or one-shot unlearning, without combining **rolling active extinction** with **intrinsic floor-triggered parameter expansion**.

---

## 3. Core Hypotheses & 4-Part Experimental Plan

### Part 1: Empirical Saturation Laws & Multi-Cycle C4 Sleep (`B = 4,000`)
- **Goal:** Map where dense Geometric Wake–Sleep actually saturates and verify whether **incoming Wake spectral ratio $R_C$** + **post-Sleep KL vs. base** serve as a reliable, unlabeled saturation thermostat.
- **Setup:** `unsloth/Llama-3.2-3B`, C4 Sleep (50 steps every 250 edits), comparing:
  - `L = 5` layers (`6–10`) vs. `L = 10` layers (`4–13`) out to `B = 4,000`.
- **Measurements every 250 edits (pre- and post-Sleep):** `Old50`, `Mid50`, `New50`, `WT2 PPL`, `OOD C4 PPL`, `KL(p_t || p_0)`, `ARC-Easy`, and mean incoming Wake $R_C$.
- **Hypothesis:** Doubling `L` (`5 → 10`) roughly halves per-250-edit floor creep and delays the nonlinear saturation knee; rising Wake $R_C$ predicts the onset of floor creep *before* fluency degrades.

---

### Part 2: Active Forgetting — LRU Extinction (`B = 4,000`, Rolling Window `K = 1,000`)
- **Core Scientific Question:** *Does unlocking the preconditioner $P_t$ alone let Sleep + new Wake edits passively reclaim capacity, or must the model actively subtract stored rank-1 weight traces?*
- **Setup:** Stream `B = 4,000` CounterFact edits with a rolling LRU capacity of `K = 1,000` (once `t > 1,000`, evict fact `t - 1,000` via entry-layer coordinated `float64` downdating + C4 Sleep every 250 edits).
- **Compare 3 conditions:**
  1. `no_eviction` (standard `wake_sleep_250` baseline—floor creeps).
  2. `lru_precond_only` (entry-layer coordinated `float64` $P_t$ downdate only—passive reclamation by Sleep/Wake).
  3. `lru_active_trace` (coordinated $P_t$ downdate **+** explicit damped subtraction $-\eta \Delta W_i$ of the compact stored rank-1 trace `(a_i, b_i)`—`~32 KB/fact` across 5 layers—applied at eviction or during Sleep).
- **Kill-Test Gate:**
  - Post-Sleep WT2 PPL slope from `B = 1,000 → 4,000` flattens to **`≤ +0.10 PPL / 250 edits`** (staying `< 13.5` vs. base `~10.4`).
  - Active window (`latest 1,000`) recall **`≥ 85%`**; `ARC-Easy` stays flat within `≤ 3 pts` of `B = 1,000`.
  - Evicted facts (`1–50` at `B = 4,000`) cleanly extinguish (`< 20%` stale recall under `lru_active_trace`).

---

### Part 3: Capacity-Gated Neurogenesis (`B = 4,000`, Unbounded Retention)
- **Core Scientific Question:** *When active forgetting is unacceptable (all facts must be retained indefinitely), can the post-Sleep floor trigger minimal on-demand parameter growth?*
- **Intrinsic Trigger:** Trigger neurogenesis whenever post-Sleep `KL(p_t || p_0) > θ_KL` (or post-Sleep `ΔPPL > θ_PPL`, or Wake $R_C > \theta_R$).
- **Architectural Design Fork (Compare Both Explicitly!):**
  1. **Zero-Overhead Disjoint Layer-Band Escalation (`layer_escalation`):** Freeze layers `6–10` when saturated, activate the next untouched MLP band (`11–15`, then `16–20`), with fresh $P_0$ per band—*zero routing overhead, zero extra inference FLOPs*.
  2. **Key-Routed Parallel Expert Tiers (`routed_neurogenesis`):** When layers `6–10` saturate, snapshot/freeze the accumulated delta $\Delta W_{\text{tier } m}$ as a low-rank SVD-compressed expert keyed by its entry-layer centroid cluster, reset the active dense buffer & $P_t \leftarrow P_0$, and route at inference via lightweight entry-layer cosine gating.
- **Baselines:** Fixed-dense `wake_sleep_250` (no growth) and naive fixed-schedule expansion (every 500 edits).
- **Kill-Test Gate:**
  - At `B = 4,000`, retains **`≥ 80%`** across **all** eras (`Old50`, `Mid`, `New50`), keeps WT2 PPL **`< 14.0`** and `ARC-Easy` within `5 pts` of base, while spawning **`≤ 3–4` tiers** total.

---

### Part 4: Cross-Architecture Replication & Damped Extinction (`Gemma-2-2B`)
- Replicate Parts 2 & 3 on `unsloth/gemma-2-2b` (`B = 2,000–3,000`).
- Because Gemma's steeper GeGLU spectrum (`2,383×` vs. `1,205×` $C$-weighted ratio) caused slight over-downdating at full `-w` in `wake-sleep-scaling`, sweep **damped downdating** (`-alpha * w`, $\alpha \in \{0.5, 0.75, 1.0\}$) to verify clean extinction and neurogenesis across architectures.

---

## 4. Planned Repository Structure

Reuse `covariance.py`, `editors.py`, and `eval.py` foundations (and cached covariances) from `../wake-sleep-scaling`:

```text
doctor-sleep/
├── brief.md                     # This research brief
├── README.md                    # Headline results & quickstart
├── pyproject.toml               # uv environment (PyTorch MPS, transformers, datasets, scipy, matplotlib)
├── src/
│   ├── covariance.py            # float64 P_inv, entry-layer coordinated downdate (with damping alpha), R_C gauge
│   ├── memory.py                # Compact rank-1 trace store, LRU eviction queue, tier manager / router
│   ├── editors.py               # Wake editor + C4 Sleep runner + layer-band & routed neurogenesis
│   └── eval.py                  # Active/evicted recall, WT2 & C4 PPL, KL vs base, ARC-Easy
├── scripts/
│   ├── run_capacity_law.py      # Part 1: B = 4,000 saturation law (L = 5 vs 10) + C4 Sleep
│   ├── run_lru_extinction.py    # Part 2: Passive vs. active-trace LRU extinction (K = 1,000, B = 4,000)
│   ├── run_neurogenesis.py      # Part 3: Floor-triggered layer escalation vs. routed expert tiers
│   ├── run_gemma_rep.py         # Part 4: Gemma-2-2B damped extinction + neurogenesis replication
│   └── make_figures.py          # Saturation laws, flat LRU curves, neurogenesis trigger plots
├── tests/
│   └── test_core.py             # Unit tests for damped float64 downdate, rank-1 trace subtraction, router
├── results/
└── figures/
```
