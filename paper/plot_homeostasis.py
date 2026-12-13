"""Render the paper's Part 5 comparison from the completed checkpoint logs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PAPER_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PAPER_DIR.parent / "results"
CHECKPOINTS = list(range(250, 2501, 250))

CONDITIONS = [
    ("Downdate only", "part2_lru_extinction/lru_precond_only_K1000_B4000_a1.0_eta1.0_seed42.json",
     "#666666", "--", "s"),
    ("Stored-trace subtraction", "part2_lru_extinction/lru_active_trace_K1000_B4000_a1.0_eta1.0_seed42.json",
     "#1f62a1", "--", "o"),
    ("Isotropic noise", "part5_homeostasis/isotropic_noise_sleep_n0.015_B2500_seed42.json",
     "#a43737", ":", "x"),
    ("Tail-projected noise", "part5_homeostasis/tail_noise_sleep_n0.015_B2500_seed42.json",
     "#b15c10", ":", "^"),
    ("Uniform delta shrinkage", "part5_homeostasis/uniform_shrinkage_sleep_g0.2_B2500_seed42.json",
     "#148899", "-", "v"),
    ("Full-weight tail shrinkage", "part5_homeostasis/tail_shrinkage_full_weight_g0.2_B2500_seed42.json",
     "#7c4a95", "-", "D"),
    ("Delta tail shrinkage", "part5_homeostasis/tail_shrinkage_sleep_g0.2_B2500_seed42.json",
     "#216d50", "-", "o"),
]


def main() -> None:
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    fig, (fluency_ax, recall_ax) = plt.subplots(1, 2, figsize=(8.5, 3.45))
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.30, top=0.86, wspace=0.32)
    for label, filename, color, linestyle, marker in CONDITIONS:
        path = RESULTS_DIR / filename
        log = json.loads(path.read_text())
        rows = {
            checkpoint["step"]: checkpoint["post_sleep"] for checkpoint in log["checkpoints"]
        }
        metrics = [rows[step] for step in CHECKPOINTS]
        stale = [m["evicted_first50"] for m in metrics]
        style = dict(color=color, linestyle=linestyle, marker=marker, markersize=4, linewidth=1.5)
        fluency_ax.plot(CHECKPOINTS, [m["wikitext_ppl"] for m in metrics], label=label, **style)
        recall_ax.plot(
            [step for step, record in zip(CHECKPOINTS, stale) if record is not None],
            [100 * record["stale_recall"] for record in stale if record is not None],
            **style,
        )

    fluency_ax.set_title("(a) Post-Sleep fluency", loc="left", fontweight="bold")
    fluency_ax.set_ylabel("WikiText-2 perplexity")
    recall_ax.set_title("(b) First expired cohort", loc="left", fontweight="bold")
    recall_ax.set_ylabel("Stale recall (%)")
    recall_ax.set_ylim(0, 100)
    for ax in (fluency_ax, recall_ax):
        ax.set_xlabel("Cumulative edits")
        ax.axvline(1250, color="#858585", linewidth=0.9, zorder=0)
        ax.grid(axis="y", color="#dedede", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    fluency_ax.set_xticks([250, 750, 1250, 1750, 2250])
    recall_ax.set_xticks([1250, 1500, 1750, 2000, 2250, 2500])
    handles, labels = fluency_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncols=3, frameon=False, fontsize=9)
    fig.savefig(PAPER_DIR / "homeostasis.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
