# Next Steps — Doctor Sleep

Parts 1–4 reached their target edit counts. Geometric Wake–Sleep showed that periodic recovery can repair fluency and coordinated downdating can resolve conflicting edits. Doctor Sleep extends that work to edit expiry without a replacement fact. At 4,000 edits, downdating alone held the Wake spectral ratio near 1.27× while WikiText-2 perplexity reached 25.63. Adding weight-trace subtraction held perplexity near 12.87, while first-cohort stale recall rebounded from 22% at first eviction to 44% at 4,000 and active-window recall finished at 80.3%. The run passed the fluency gate and missed the original extinction and active-window retention gates. [Geometric Wake–Sleep preprint](https://github.com/ryoshu/anodyne-wake-sleep-scaling/blob/540e06c55c7a90515b67922ebec1b8572c1cd09e/paper/main.tex), [Results](RESULTS.md), [Original gates](brief.md)

## 1. Part 5 completed (Noisy Sleep & Synaptic Homeostasis)

All four arms ran to `B = 2,500`, `K = 1,000` on Llama-3.2-3B (same edit order, C4 Sleep settings, and coordinated `float64` downdating as Part 2). Every arm downdated all `7,500` requested `(edit, layer)` keys (`1,500 × 5`) with **0 guard skips** (`min_denom = 0.00040–0.00043`), ran in `38.6–40.3 min` (`2h 43m` total), and held peak memory flat (`max_mps = 7.23 GB`, `max_rss = 7.54–8.49 GB`).

| Arm at `B = 2,500` (`B = 2,000` full win) | WT2 PPL | KL(base ‖ edited) | ARC-Easy | Evicted first-50 (`1.25k → 2.5k`) | Base restore (`1.25k → 2.5k`) | Evicted KL (`1.25k → 2.5k`) | Oldest active 50 | Full win (`2k / 2.5k`) | $\|\Delta W\|_F / \|W_0\|_F$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lru_precond_only` (Part 2) | 19.37 | 0.532 | 61.0% | `72% → 64%` | `4% → 2%` | `15.43 → 16.55` | 82% | `93.4% / —` | — |
| `lru_active_trace` (Part 2, 107 MB) | 12.88 | 0.142 | 65.0% | `22% → 44%` | `36% → 14%` | `2.15 → 8.40` | 62% | `84.5% / —` | — |
| `isotropic_noise_sleep` | 18.38 | 0.507 | 63.5% | `78% → 68%` | `0% → 0%` | `17.09 → 17.78` | 88% | `93.6% / 94.3%` | 1.119 |
| `tail_noise_sleep` | 19.25 | 0.553 | 62.5% | `80% → 62%` | `0% → 2%` | `17.07 → 18.01` | 84% | `94.2% / 93.6%` | 1.125 |
| `tail_shrinkage_sleep` ($\Delta W$) | **12.23** | **0.082** | **70.0%** | `80% → 56%` | `2% → 4%` | `14.19 → 15.89` | 70% | `93.9% / 84.9%` | **0.514** |
| `tail_shrinkage_full_weight` ($W$) | 13.25 | 0.197 | 66.0% | `78% → 58%` | `4% → 6%` | `14.40 → 14.86` | 78% | `92.7% / 89.4%` | 0.804 |

**Takeaway:** Noise injection (isotropic or tail-projected) fails to bound weight norm (`0.344 → 1.125`) or flatten perplexity (`18.38–19.25`). By contrast, **tail shrinkage** contracts $\|\Delta W\|_F / \|W_0\|_F$ to a fixed point (`0.514` for $\Delta W$, `0.804` for full $W$), matching or beating `lru_active_trace` on fluency (`WT2 12.23`, `KL 0.082`), `ARC-Easy` (`70.0%`), and active-window recall (`84.9–89.4%`) without a per-fact trace bank. However, tail shrinkage does **not** selectively extinguish expired facts on schedule: first-cohort stale recall stayed `78–80%` at `B = 1,250` (`EvKL 14.19–14.40`) and decayed only gradually to `56–58%` by `B = 2,500`, whereas `lru_active_trace` dropped immediately to `22%` (`EvKL 2.15`, `36%` base restoration). Tail shrinkage solves **fluency homeostasis**, not targeted unlearning. [Isotropic log](results/part5_homeostasis/isotropic_noise_sleep_n0.015_B2500_seed42.json), [Tail-noise log](results/part5_homeostasis/tail_noise_sleep_n0.015_B2500_seed42.json), [Tail-shrinkage ΔW log](results/part5_homeostasis/tail_shrinkage_sleep_g0.2_B2500_seed42.json), [Tail-shrinkage W log](results/part5_homeostasis/tail_shrinkage_full_weight_g0.2_B2500_seed42.json), [Figure 5](figures/fig5_homeostasis.png), [Runner](scripts/run_homeostasis_sleep.py)

## 2. Test selective forgetting

1. Track multiple eviction cohorts by time since eviction. Evaluate before eviction, after trace subtraction or shrinkage, after C4 Sleep, and after subsequent Wake edits. Stratify by target overlap with the active window and measure canonical recall, held-out paraphrases, and full-answer generation.
2. Replay a small set of matched streams with the audited facts omitted. Compare their output distributions with the evicted runs to test whether residual recall reflects the original edit or subsequent updates.
3. If tail shrinkage improves the trade-off, compare it with uniform delta shrinkage at the same removed Frobenius norm and the same C4 Sleep budget. If stale and active recall decline together, test tail shrinkage constrained to preserve the retained activation keys.

## 3. Test what makes a freeze useful

Part 7 found that the relative performance of fixed and adaptive timing varied across three orders of the same facts. In Part 8, the calibrated warning used all three freezes by edit 2,250 and left 1,750 edits in the final active buffer. It tied the original trigger on worst-checkpoint ARC-Easy, improved recall on the sampled paraphrases, and finished seven points lower on ARC-Easy. Its forecast reached 50% balanced accuracy on the eight eligible intervals in the held-out fixed arm. [Part 8 results](RESULTS.md#part-8-held-out-test-of-an-early-freeze-warning)

To test the role of budget allocation, compare the warning with a policy that reserves a late freeze, holding adapter rank and key count fixed. Use additional disjoint streams and evaluation questions. Report the lowest and average checkpoint accuracy, endpoint accuracy, recall by cohort, and the number of eligible forecasting intervals. Track the spectral ratio separately from KL, since the original trigger used it for two of the three Part 8 freezes.

## 4. Research to cite

- **Dense editing and stability.** Cite ROME and MEMIT for the editing lineage, Gupta et al. for sequential collapse, and AlphaEdit, RLSEdit, and GEdit for geometry and long-stream comparisons. [ROME](https://arxiv.org/abs/2202.05262), [MEMIT](https://arxiv.org/abs/2210.07229), [Gradual and Catastrophic Forgetting](https://aclanthology.org/2024.findings-acl.902/), [AlphaEdit](https://arxiv.org/abs/2410.02355), [RLSEdit](https://ijcai.org/proceedings/2026/265), [GEdit](https://arxiv.org/abs/2611.06185)
- **Expiry and evaluation.** Task Arithmetic is precedent for subtracting learned weight changes. Rational Belief Revision and RippleEdits motivate contradiction and entailment tests. TOFU motivates an omitted-data comparison. [Task Arithmetic](https://arxiv.org/abs/2212.04089), [Rational Belief Revision](https://arxiv.org/abs/2406.19354), [RippleEdits](https://aclanthology.org/2024.tacl-1.16/), [TOFU](https://arxiv.org/abs/2401.06121)
- **Routing, growth, and Sleep.** WISE and GRACE are comparisons for routed edit memory. WikiBigEdit supplies real-world edit streams and practical baselines. Behrouz et al. provides related work on sleep-based consolidation and growth. Tononi and Cirelli motivate the shrinkage ablation. [WISE](https://arxiv.org/abs/2405.14768), [GRACE](https://arxiv.org/abs/2211.11031), [WikiBigEdit](https://proceedings.mlr.press/v267/thede25a.html), [Language Models Need Sleep](https://arxiv.org/abs/2606.03979), [Synaptic Homeostasis](https://pubmed.ncbi.nlm.nih.gov/24411729/)
