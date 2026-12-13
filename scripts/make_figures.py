"""Generate publication-quality figures for Doctor Sleep Parts 1-4."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def make_fig1_saturation_laws() -> None:
    d5 = _load(RESULTS_DIR / "part1_capacity_law/L5_B4000_seed42.json")
    d10 = _load(RESULTS_DIR / "part1_capacity_law/L10_B4000_seed42.json")
    if d5 is None or d10 is None:
        print("Skipping Fig 1 (Part 1 JSONs missing).")
        return

    steps = [c["step"] for c in d5["checkpoints"]]
    wt5 = [c["post_sleep"]["wikitext_ppl"] for c in d5["checkpoints"]]
    wt10 = [c["post_sleep"]["wikitext_ppl"] for c in d10["checkpoints"]]
    kl5 = [c["post_sleep"]["kl_vs_base"] for c in d5["checkpoints"]]
    kl10 = [c["post_sleep"]["kl_vs_base"] for c in d10["checkpoints"]]
    rc5 = [c["wake_r_c_rel"] for c in d5["checkpoints"]]
    rc10 = [c["wake_r_c_rel"] for c in d10["checkpoints"]]

    arc_steps = [c["step"] for c in d5["checkpoints"] if c["post_sleep"]["arc_easy"] is not None]
    arc5 = [c["post_sleep"]["arc_easy"] * 100 for c in d5["checkpoints"] if c["post_sleep"]["arc_easy"] is not None]
    arc10 = [c["post_sleep"]["arc_easy"] * 100 for c in d10["checkpoints"] if c["post_sleep"]["arc_easy"] is not None]
    old5 = [c["post_sleep"]["old50_acc"] * 100 for c in d5["checkpoints"]]
    old10 = [c["post_sleep"]["old50_acc"] * 100 for c in d10["checkpoints"]]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel A: Post-Sleep WT2 PPL
    ax = axes[0]
    ax.plot(steps, wt5, "o-", color="#1f77b4", lw=2, ms=4.5, label="L=5 (layers 6–10)")
    ax.plot(steps, wt10, "s-", color="#d62728", lw=2, ms=4.5, label="L=10 (layers 4–13)")
    ax.axhline(d5["base_metrics"]["wikitext_ppl"], ls="--", color="gray", lw=1.2, label="Base (11.27)")
    ax.set_title("A. Post-Sleep Perplexity Saturation")
    ax.set_xlabel("Cumulative Edits (B)")
    ax.set_ylabel("WikiText-2 PPL (post-Sleep)")
    ax.legend(frameon=False)

    # Panel B: Unlabeled Thermostat (KL & R_C_rel)
    ax = axes[1]
    l1 = ax.plot(steps, kl5, "o-", color="#1f77b4", lw=2, ms=4, label="L=5 Post-KL")
    l2 = ax.plot(steps, kl10, "s-", color="#d62728", lw=2, ms=4, label="L=10 Post-KL")
    ax.axhline(0.22, ls=":", color="#1f77b4", lw=1.2, alpha=0.8)
    ax.set_xlabel("Cumulative Edits (B)")
    ax.set_ylabel("Post-Sleep KL(p₀ || pₜ) [nats]", color="#1f77b4")
    ax.set_title("B. Intrinsic Saturation Thermostat")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(steps, rc5, "^--", color="#2ca02c", lw=1.6, ms=4, label="L=5 R_C / R_C,0")
    l4 = ax2.plot(steps, rc10, "v--", color="#ff7f0e", lw=1.6, ms=4, label="L=10 R_C / R_C,0")
    ax2.set_ylabel("Incoming Wake R_C / R_C,0", color="#2ca02c")
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], frameon=False, loc="upper left")

    # Panel C: ARC-Easy & Old50
    ax = axes[2]
    ax.plot(arc_steps, arc5, "o-", color="#1f77b4", lw=2, ms=5, label="L=5 ARC-Easy")
    ax.plot(arc_steps, arc10, "s-", color="#d62728", lw=2, ms=5, label="L=10 ARC-Easy")
    ax.plot(steps, old5, "o--", color="#1f77b4", lw=1.4, ms=3.5, alpha=0.65, label="L=5 Old50")
    ax.plot(steps, old10, "s--", color="#d62728", lw=1.4, ms=3.5, alpha=0.65, label="L=10 Old50")
    ax.axhline(d5["base_metrics"]["arc_easy"] * 100, ls=":", color="gray", lw=1.2, label="Base ARC (71%)")
    ax.set_title("C. General Capability & Retention")
    ax.set_xlabel("Cumulative Edits (B)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(30, 100)
    ax.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_saturation_laws.png")
    fig.savefig(FIGURES_DIR / "fig1_saturation_laws.pdf")
    plt.close(fig)
    print("Saved fig1_saturation_laws.{png,pdf}")


def make_fig2_lru_extinction() -> None:
    d0 = _load(RESULTS_DIR / "part1_capacity_law/L5_B4000_seed42.json")
    dp = _load(RESULTS_DIR / "part2_lru_extinction/lru_precond_only_K1000_B4000_a1.0_eta1.0_seed42.json")
    da = _load(RESULTS_DIR / "part2_lru_extinction/lru_active_trace_K1000_B4000_a1.0_eta1.0_seed42.json")
    if d0 is None or dp is None or da is None:
        print("Skipping Fig 2 (Part 2 JSONs missing).")
        return

    steps = [c["step"] for c in da["checkpoints"]]
    wt0 = [c["post_sleep"]["wikitext_ppl"] for c in d0["checkpoints"]]
    wtp = [c["post_sleep"]["wikitext_ppl"] for c in dp["checkpoints"]]
    wta = [c["post_sleep"]["wikitext_ppl"] for c in da["checkpoints"]]
    kl0 = [c["post_sleep"]["kl_vs_base"] for c in d0["checkpoints"]]
    klp = [c["post_sleep"]["kl_vs_base"] for c in dp["checkpoints"]]
    kla = [c["post_sleep"]["kl_vs_base"] for c in da["checkpoints"]]
    rc0 = [c["wake_r_c_rel"] for c in d0["checkpoints"]]
    rcp = [c["wake_r_c_rel"] for c in dp["checkpoints"]]
    rca = [c["wake_r_c_rel"] for c in da["checkpoints"]]

    arc_s = [c["step"] for c in da["checkpoints"] if c["post_sleep"]["arc_easy"] is not None]
    arc0 = [c["post_sleep"]["arc_easy"] * 100 for c in d0["checkpoints"] if c["post_sleep"]["arc_easy"] is not None]
    arcp = [c["post_sleep"]["arc_easy"] * 100 for c in dp["checkpoints"] if c["post_sleep"]["arc_easy"] is not None]
    arca = [c["post_sleep"]["arc_easy"] * 100 for c in da["checkpoints"] if c["post_sleep"]["arc_easy"] is not None]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel A: Flat Post-Sleep WT2 PPL
    ax = axes[0]
    ax.plot(steps, wt0, "s--", color="#d62728", lw=1.8, ms=4, label="No Eviction (34.14)")
    ax.plot(steps, wtp, "^-", color="#ff7f0e", lw=2, ms=4.5, label="FIFO Downdate-Only (25.63)")
    ax.plot(steps, wta, "o-", color="#2ca02c", lw=2.4, ms=5, label="FIFO Trace-Subtraction (12.87)")
    ax.axvline(1000, ls=":", color="gray", lw=1.2, label="Window K=1,000")
    ax.axhline(d0["base_metrics"]["wikitext_ppl"], ls="--", color="gray", lw=1.0, alpha=0.6)
    ax.set_title("A. Post-Sleep Perplexity (K = 1,000)")
    ax.set_xlabel("Cumulative Edits (B)")
    ax.set_ylabel("WikiText-2 PPL (post-Sleep)")
    ax.legend(frameon=False)

    # Panel B: KL vs R_C decoupling
    ax = axes[1]
    ax.plot(steps, kl0, "s--", color="#d62728", lw=1.8, ms=4, label="No Eviction KL")
    ax.plot(steps, klp, "^-", color="#ff7f0e", lw=2, ms=4.5, label="FIFO Downdate-Only KL")
    ax.plot(steps, kla, "o-", color="#2ca02c", lw=2.4, ms=5, label="FIFO Trace-Subtraction KL")
    ax.axvline(1000, ls=":", color="gray", lw=1.2)
    ax.set_title("B. Distributional Drift KL(p₀ || pₜ)")
    ax.set_xlabel("Cumulative Edits (B)")
    ax.set_ylabel("Post-Sleep KL [nats]")
    ax.legend(frameon=False, loc="upper left")

    # Panel C: ARC-Easy & R_C_rel
    ax = axes[2]
    ax.plot(arc_s, arc0, "s--", color="#d62728", lw=1.8, ms=4.5, label="No Eviction ARC")
    ax.plot(arc_s, arcp, "^-", color="#ff7f0e", lw=2, ms=5, label="FIFO Downdate-Only ARC")
    ax.plot(arc_s, arca, "o-", color="#2ca02c", lw=2.4, ms=5.5, label="FIFO Trace-Subtraction ARC")
    ax.axhline(d0["base_metrics"]["arc_easy"] * 100, ls=":", color="gray", lw=1.2, label="Base ARC (71%)")
    ax.set_title("C. General Capability (ARC-Easy)")
    ax.set_xlabel("Cumulative Edits (B)")
    ax.set_ylabel("ARC-Easy Accuracy (%)")
    ax.set_ylim(40, 76)
    ax.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_lru_extinction.png")
    fig.savefig(FIGURES_DIR / "fig2_lru_extinction.pdf")
    plt.close(fig)
    print("Saved fig2_lru_extinction.{png,pdf}")


def make_fig3_neurogenesis() -> None:
    d0 = _load(RESULTS_DIR / "part1_capacity_law/L5_B4000_seed42.json")
    dr = _load(RESULTS_DIR / "part3_neurogenesis/routed_neurogenesis_B4000_seed42.json")
    de = _load(RESULTS_DIR / "part3_neurogenesis/layer_escalation_B4000_seed42.json")
    df = _load(RESULTS_DIR / "part3_neurogenesis/fixed_schedule_routed_B4000_seed42.json")
    if d0 is None or dr is None or de is None:
        print("Skipping Fig 3 (Part 3 JSONs missing).")
        return

    steps = [c["step"] for c in dr["checkpoints"]]
    wt0 = [c["post_sleep"]["wikitext_ppl"] for c in d0["checkpoints"]]
    wtr = [c["post_sleep"]["wikitext_ppl"] for c in dr["checkpoints"]]
    wte = [c["post_sleep"]["wikitext_ppl"] for c in de["checkpoints"]]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel A: WT2 PPL vs B with trigger markers
    ax = axes[0]
    ax.plot(steps, wt0, "s--", color="#d62728", lw=1.8, ms=4, label="Fixed-Dense L5 (no growth)")
    ax.plot(steps, wte, "^-", color="#ff7f0e", lw=2, ms=4.5, label=f"Layer Escalation ({de['n_tiers_used']} bands)")
    ax.plot(steps, wtr, "o-", color="#1f77b4", lw=2.4, ms=5, label=f"Routed Neurogenesis ({dr['n_total_tiers']} tiers)")
    if df is not None:
        wtf = [c["post_sleep"]["wikitext_ppl"] for c in df["checkpoints"]]
        ax.plot(steps, wtf, "d:", color="#9467bd", lw=1.8, ms=4, label=f"Fixed-500 Routed ({df['n_total_tiers']} tiers)")
    for ev in dr.get("tier_events", []):
        ax.axvline(ev["step"], ls=":", color="#1f77b4", alpha=0.45, lw=1.2)
    ax.set_title("A. Post-Sleep Perplexity Under Neurogenesis")
    ax.set_xlabel("Cumulative Edits (B)")
    ax.set_ylabel("WikiText-2 PPL (post-Sleep)")
    ax.legend(frameon=False)

    # Panel B: Era retention at B=4,000
    ax = axes[1]
    eras = ["era_0_50", "era_1000_1050", "era_2000_2050", "era_3000_3050"]
    labels = ["0–50", "1k–1.05k", "2k–2.05k", "3k–3.05k", "New50"]
    x = np.arange(len(labels))
    w = 0.25

    def _era_vals(d):
        last = d["checkpoints"][-1]["post_sleep"]
        ea = last.get("era_accs", {})
        return [ea.get(k, 0.0) * 100 for k in eras] + [last["new50_acc"] * 100]

    vr = _era_vals(dr)
    ve = _era_vals(de)
    ax.bar(x - w, ve, w, color="#ff7f0e", label="Layer Escalation")
    ax.bar(x, vr, w, color="#1f77b4", label="Routed Neurogenesis")
    if df is not None:
        vf = _era_vals(df)
        ax.bar(x + w, vf, w, color="#9467bd", label="Fixed-500 Routed")
    ax.axhline(80, ls="--", color="gray", lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Canonical Recall (%)")
    ax.set_title("B. Multi-Era Retention at B = 4,000")
    ax.legend(frameon=False, loc="lower left")

    # Panel C: ARC-Easy trajectory
    ax = axes[2]
    arc_s = [c["step"] for c in dr["checkpoints"] if c["post_sleep"]["arc_easy"] is not None]
    ax.plot(arc_s, [c["post_sleep"]["arc_easy"] * 100 for c in d0["checkpoints"] if c["post_sleep"]["arc_easy"] is not None], "s--", color="#d62728", lw=1.8, label="Fixed-Dense L5")
    ax.plot(arc_s, [c["post_sleep"]["arc_easy"] * 100 for c in de["checkpoints"] if c["post_sleep"]["arc_easy"] is not None], "^-", color="#ff7f0e", lw=2, label="Layer Escalation")
    ax.plot(arc_s, [c["post_sleep"]["arc_easy"] * 100 for c in dr["checkpoints"] if c["post_sleep"]["arc_easy"] is not None], "o-", color="#1f77b4", lw=2.4, label="Routed Neurogenesis")
    if df is not None:
        ax.plot(arc_s, [c["post_sleep"]["arc_easy"] * 100 for c in df["checkpoints"] if c["post_sleep"]["arc_easy"] is not None], "d:", color="#9467bd", lw=1.8, label="Fixed-500 Routed")
    ax.axhline(d0["base_metrics"]["arc_easy"] * 100, ls=":", color="gray", lw=1.2, label="Base ARC (71%)")
    ax.set_title("C. General Capability (ARC-Easy)")
    ax.set_xlabel("Cumulative Edits (B)")
    ax.set_ylabel("ARC-Easy Accuracy (%)")
    ax.set_ylim(40, 76)
    ax.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_neurogenesis.png")
    fig.savefig(FIGURES_DIR / "fig3_neurogenesis.pdf")
    plt.close(fig)
    print("Saved fig3_neurogenesis.{png,pdf}")


def make_fig4_gemma_replication() -> None:
    d_base = _load(RESULTS_DIR / "part4_gemma_rep/no_eviction_B2500_seed42.json")
    d_a05 = _load(RESULTS_DIR / "part4_gemma_rep/lru_active_a0.5_B2500_seed42.json")
    d_a075 = _load(RESULTS_DIR / "part4_gemma_rep/lru_active_a0.75_B2500_seed42.json")
    d_a10 = _load(RESULTS_DIR / "part4_gemma_rep/lru_active_a1.0_B2500_seed42.json")
    d_rt = _load(RESULTS_DIR / "part4_gemma_rep/routed_neurogenesis_B2500_seed42.json")
    if d_base is None:
        print("Skipping Fig 4 (Part 4 JSONs missing).")
        return

    series = [
        ("No Eviction", d_base, "#d62728", "s--"),
        ("FIFO α=0.50", d_a05, "#2ca02c", "o-"),
        ("FIFO α=0.75", d_a075, "#17becf", "^-"),
        ("FIFO α=1.00", d_a10, "#ff7f0e", "v-"),
        ("Routed Neurogenesis", d_rt, "#1f77b4", "D-"),
    ]
    series = [(lbl, d, c, m) for lbl, d, c, m in series if d is not None]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    for lbl, d, c, m in series:
        steps = [ck["step"] for ck in d["checkpoints"]]
        wt = [ck["post_sleep"]["wikitext_ppl"] for ck in d["checkpoints"]]
        kl = [ck["post_sleep"]["kl_vs_base"] for ck in d["checkpoints"]]
        arc_s = [ck["step"] for ck in d["checkpoints"] if ck["post_sleep"]["arc_easy"] is not None]
        arc = [ck["post_sleep"]["arc_easy"] * 100 for ck in d["checkpoints"] if ck["post_sleep"]["arc_easy"] is not None]
        axes[0].plot(steps, wt, m, color=c, lw=2, ms=4.5, label=lbl)
        axes[1].plot(steps, kl, m, color=c, lw=2, ms=4.5, label=lbl)
        axes[2].plot(arc_s, arc, m, color=c, lw=2, ms=4.5, label=lbl)

    axes[0].axhline(d_base["base_metrics"]["wikitext_ppl"], ls=":", color="gray", lw=1.1)
    axes[0].set_title("A. Gemma-2-2B Post-Sleep WT2 PPL")
    axes[0].set_xlabel("Cumulative Edits (B)")
    axes[0].set_ylabel("WikiText-2 PPL")
    axes[0].legend(frameon=False)

    axes[1].set_title("B. Gemma-2-2B Distributional Drift KL")
    axes[1].set_xlabel("Cumulative Edits (B)")
    axes[1].set_ylabel("Post-Sleep KL [nats]")
    axes[1].legend(frameon=False)

    axes[2].axhline(d_base["base_metrics"]["arc_easy"] * 100, ls=":", color="gray", lw=1.1)
    axes[2].set_title("C. Gemma-2-2B ARC-Easy")
    axes[2].set_xlabel("Cumulative Edits (B)")
    axes[2].set_ylabel("ARC-Easy Accuracy (%)")
    axes[2].legend(frameon=False, loc="lower left")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_gemma_replication.png")
    fig.savefig(FIGURES_DIR / "fig4_gemma_replication.pdf")
    plt.close(fig)
    print("Saved fig4_gemma_replication.{png,pdf}")


def make_fig5_homeostasis() -> None:
    dp = _load(RESULTS_DIR / "part2_lru_extinction/lru_precond_only_K1000_B4000_a1.0_eta1.0_seed42.json")
    da = _load(RESULTS_DIR / "part2_lru_extinction/lru_active_trace_K1000_B4000_a1.0_eta1.0_seed42.json")
    d_iso = _load(RESULTS_DIR / "part5_homeostasis/isotropic_noise_sleep_n0.015_B2500_seed42.json")
    d_tn = _load(RESULTS_DIR / "part5_homeostasis/tail_noise_sleep_n0.015_B2500_seed42.json")
    d_sdw = _load(RESULTS_DIR / "part5_homeostasis/tail_shrinkage_sleep_g0.2_B2500_seed42.json")
    d_sw = _load(RESULTS_DIR / "part5_homeostasis/tail_shrinkage_full_weight_g0.2_B2500_seed42.json")
    d_uni = _load(RESULTS_DIR / "part5_homeostasis/uniform_shrinkage_sleep_g0.2_B2500_seed42.json")
    if d_sdw is None or d_tn is None:
        print("Skipping Fig 5 (Part 5 JSONs missing).")
        return

    steps = [c["step"] for c in d_sdw["checkpoints"]]
    n = len(steps)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel A: Post-Sleep WT2 PPL
    ax = axes[0]
    if dp is not None:
        ax.plot(steps, [c["post_sleep"]["wikitext_ppl"] for c in dp["checkpoints"][:n]], "s--", color="#7f7f7f", lw=1.6, ms=4, label="FIFO Downdate-Only (19.37)")
    if da is not None:
        ax.plot(steps, [c["post_sleep"]["wikitext_ppl"] for c in da["checkpoints"][:n]], "o--", color="#1f77b4", lw=1.8, ms=4.5, label="FIFO Trace-Sub [107 MB] (12.88)")
    if d_iso is not None:
        ax.plot(steps, [c["post_sleep"]["wikitext_ppl"] for c in d_iso["checkpoints"]], "x:", color="#d62728", lw=1.6, ms=5, label="Isotropic Noise (18.38)")
    ax.plot(steps, [c["post_sleep"]["wikitext_ppl"] for c in d_tn["checkpoints"]], "^:", color="#ff7f0e", lw=1.8, ms=4.5, label="Tail Noise (19.25)")
    if d_uni is not None:
        u_last = d_uni["checkpoints"][-1]["post_sleep"]["wikitext_ppl"]
        ax.plot(steps, [c["post_sleep"]["wikitext_ppl"] for c in d_uni["checkpoints"]], "v-", color="#17becf", lw=2.0, ms=4.5, label=f"Uniform ΔW Shrinkage ({u_last:.2f})")
    if d_sw is not None:
        ax.plot(steps, [c["post_sleep"]["wikitext_ppl"] for c in d_sw["checkpoints"]], "d-", color="#9467bd", lw=2.0, ms=4.5, label="Full-Weight Tail Shrink (13.25)")
    ax.plot(steps, [c["post_sleep"]["wikitext_ppl"] for c in d_sdw["checkpoints"]], "o-", color="#2ca02c", lw=2.4, ms=5, label="Delta Tail Shrinkage (12.23)")
    ax.axhline(d_sdw["base_metrics"]["wikitext_ppl"], ls=":", color="gray", lw=1.0)
    ax.set_title("A. Post-Sleep Perplexity (Zero-Trace Homeostasis)")
    ax.set_xlabel("Cumulative Edits (B)")
    ax.set_ylabel("WikiText-2 PPL (post-Sleep)")
    ax.legend(frameon=False, fontsize=7.5)

    # Panel B: Relative ||Delta W||_F / ||W_0||_F convergence
    ax = axes[1]
    if d_iso is not None:
        ax.plot(steps, [c["rel_delta_w_norm"] for c in d_iso["checkpoints"]], "x:", color="#d62728", lw=1.8, ms=5, label="Isotropic Noise")
    ax.plot(steps, [c["rel_delta_w_norm"] for c in d_tn["checkpoints"]], "^:", color="#ff7f0e", lw=2.0, ms=4.5, label="Tail Noise (diverges)")
    if d_uni is not None:
        ax.plot(steps, [c["rel_delta_w_norm"] for c in d_uni["checkpoints"]], "v-", color="#17becf", lw=2.0, ms=4.5, label="Uniform ΔW Shrinkage")
    if d_sw is not None:
        ax.plot(steps, [c["rel_delta_w_norm"] for c in d_sw["checkpoints"]], "d-", color="#9467bd", lw=2.0, ms=4.5, label="Full-Weight Tail Shrink")
    ax.plot(steps, [c["rel_delta_w_norm"] for c in d_sdw["checkpoints"]], "o-", color="#2ca02c", lw=2.4, ms=5, label="Delta Tail Shrinkage (0.514)")
    ax.set_title("B. Weight-Norm Contraction ||ΔW||_F / ||W₀||_F")
    ax.set_xlabel("Cumulative Edits (B)")
    ax.set_ylabel("Relative Frobenius Norm")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)

    # Panel C: ARC-Easy trajectory
    ax = axes[2]
    arc_s = [c["step"] for c in d_sdw["checkpoints"] if c["post_sleep"]["arc_easy"] is not None]
    if dp is not None:
        ax.plot(arc_s, [c["post_sleep"]["arc_easy"] * 100 for c in dp["checkpoints"][:n] if c["post_sleep"]["arc_easy"] is not None], "s--", color="#7f7f7f", lw=1.6, label="FIFO Downdate-Only")
    if da is not None:
        ax.plot(arc_s, [c["post_sleep"]["arc_easy"] * 100 for c in da["checkpoints"][:n] if c["post_sleep"]["arc_easy"] is not None], "o--", color="#1f77b4", lw=1.8, label="FIFO Trace-Sub")
    ax.plot(arc_s, [c["post_sleep"]["arc_easy"] * 100 for c in d_tn["checkpoints"] if c["post_sleep"]["arc_easy"] is not None], "^:", color="#ff7f0e", lw=1.8, label="Tail Noise")
    if d_uni is not None:
        ax.plot(arc_s, [c["post_sleep"]["arc_easy"] * 100 for c in d_uni["checkpoints"] if c["post_sleep"]["arc_easy"] is not None], "v-", color="#17becf", lw=2.0, label="Uniform ΔW Shrinkage")
    if d_sw is not None:
        ax.plot(arc_s, [c["post_sleep"]["arc_easy"] * 100 for c in d_sw["checkpoints"] if c["post_sleep"]["arc_easy"] is not None], "d-", color="#9467bd", lw=2.0, label="Full-Weight Tail Shrink")
    ax.plot(arc_s, [c["post_sleep"]["arc_easy"] * 100 for c in d_sdw["checkpoints"] if c["post_sleep"]["arc_easy"] is not None], "o-", color="#2ca02c", lw=2.4, label="Delta Tail Shrinkage (70.0%)")
    ax.axhline(d_sdw["base_metrics"]["arc_easy"] * 100, ls=":", color="gray", lw=1.2, label="Base ARC (71%)")
    ax.set_title("C. General Capability (ARC-Easy)")
    ax.set_xlabel("Cumulative Edits (B)")
    ax.set_ylabel("ARC-Easy Accuracy (%)")
    ax.set_ylim(55, 75)
    ax.legend(frameon=False, loc="lower left", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_homeostasis.png")
    fig.savefig(FIGURES_DIR / "fig5_homeostasis.pdf")
    plt.close(fig)
    print("Saved fig5_homeostasis.{png,pdf}")


def main() -> None:
    make_fig1_saturation_laws()
    make_fig2_lru_extinction()
    make_fig3_neurogenesis()
    make_fig4_gemma_replication()
    make_fig5_homeostasis()


if __name__ == "__main__":
    main()
