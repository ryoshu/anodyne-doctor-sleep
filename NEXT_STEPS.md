# Next Steps — Doctor Sleep

## 1. Noisy Sleep / Synaptic Homeostasis (Memory-Free Active Forgetting)
- **Intuition:** Instead of storing an explicit `rank1_bank` of `(b_i, a_i)` traces (~107 MB / 1,000 facts) to subtract at eviction, test what happens when **Sleep injects structured noise (or gentle shrinkage)** into the weights—directly paralleling Tononi & Cirelli's *Synaptic Homeostasis Hypothesis*.
- **Geometric Prediction:**
  - *Isotropic noise* ($\epsilon \sim \mathcal{N}(0, \sigma^2 I)$) hits the high-variance top eigenspace of $C$ and should degrade fluency faster than it erases stale facts.
  - *Tail-projected noise / decay* ($\epsilon P_0$, or orthogonal to top-$C$) leaves general language fluency intact while gradually dissolving old/unrehearsed Wake traces into the noise floor—potentially achieving **zero-memory passive forgetting** (or scrubbing residual Sleep echoes when targeted along downdated keys $k_{\text{evicted}}$).
- **Quick Ablation Plan:** Compare `isotropic_noise_sleep`, `tail_noise_sleep` ($\epsilon P_0$), and `tail_shrinkage_sleep` against `lru_precond_only` and `lru_active_trace` on `Llama-3.2-3B` (`K = 1,000`, `B = 2,000–4,000`).

---

## 2. Core Paper Experiments (Remaining)
- **Finish Part 2 (`lru_active_trace`):** Analyze final `B = 4,000` results and check whether the `~44%` stale-recall plateau on evicted `1–50` is driven by high-frequency CounterFact targets shared with the active window.
- **Run Part 3 (`scripts/run_neurogenesis.py`):** Compare `routed_neurogenesis` (SVD LoRA tiers + entry-layer max-cosine key-bank router with abstention), `layer_escalation` (`6–10 → 11–15 → 16–20 → 21–25`), and `fixed_schedule_routed` (every 500 edits) out to `B = 4,000`.
- **Run Part 4 (`Gemma-2-2B` replication):** Replicate Parts 2 & 3 on `unsloth/gemma-2-2b` with damped downdating ($\alpha \in \{0.5, 0.75, 1.0\}$).
- **Figures & Write-up (`scripts/make_figures.py`):** Saturation laws (`L5` vs. `L10`), flat LRU curves + surgical extinction, and capacity-gated neurogenesis triggers.
