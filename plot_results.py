
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures").mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.figsize": (7, 3.5),
    "pdf.fonttype": 42
})

# 1. Hyperopt search results

df = pd.read_csv(
    "results/hyperopt/"
    "autoaugment_paresnet18_e50_seed0_startup10_v1/"
    "trials.csv"
)

plt.figure()

plt.plot(
    df["trial"], df["final_pgd"],
    marker="o", markersize=3,
    label="Final PGD"
)

plt.plot(
    df["trial"], df["best_pgd"],
    linestyle="--",
    label="Best PGD"
)

plt.axhline(
    df.iloc[0]["final_pgd"],
    linestyle=":",
    label="Untuned baseline"
)

plt.axvline(
    10.5,
    linestyle="--",
    alpha=0.5,
    label="End of startup phase"
)

plt.xlabel("Hyperopt Trial")
plt.ylabel("Validation PGD Accuracy (%)")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("figures/hyperopt_search.pdf")
plt.close()


# 2. PGD training curves

files = {
    "Untuned AutoAugment":
        "results/autoaugment_baseline_200.metrics.jsonl",
    "Trial 8":
        "results/autoaugment_trial8_200.metrics.jsonl",
    "Trial 29":
        "results/autoaugment_trial29_200.metrics.jsonl",
    "Trial 6":
        "results/autoaugment_trial6_200.metrics.jsonl"
}

plt.figure(figsize=(7, 4))

for name, path in files.items():
    metrics = pd.read_json(path, lines=True)

    plt.plot(
        range(1, len(metrics) + 1),
        metrics["pgd"],
        label=name
    )

plt.axvline(100, linestyle="--", alpha=0.4)
plt.axvline(150, linestyle="--", alpha=0.4)

plt.xlabel("Training Epoch")
plt.ylabel("Validation PGD Accuracy (%)")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("figures/pgd_training_curves.pdf")
plt.close()


# Full training results

methods = [
    "IDBH-strong",
    "Untuned AA",
    "Trial 8",
    "Trial 29",
    "Trial 6"
]

aa = [50.38, 48.75, 48.50, 48.39, 48.77]

best_pgd = [55.15, 56.68, 55.78, 56.10, 57.20]

final_pgd = [53.95, 54.52, 53.70, 50.28, 56.28]


# 3. AutoAttack comparison

plt.figure()

bars = plt.bar(methods, aa)

plt.bar_label(bars, fmt="%.2f", padding=3)

plt.ylabel("AutoAttack Accuracy (%)")
plt.ylim(0, 55)
plt.tight_layout()
plt.savefig("figures/autoattack_comparison.pdf")
plt.close()


# 4. Robust overfitting comparison

gaps = [
    best - final
    for best, final in zip(best_pgd, final_pgd)
]

plt.figure()

bars = plt.bar(methods, gaps)

plt.bar_label(bars, fmt="%.2f", padding=3)

plt.ylabel("PGD Overfitting Gap (pp)")
plt.ylim(0, 7)
plt.tight_layout()
plt.savefig("figures/robust_overfitting.pdf")
plt.close()


# 5. Best vs. final PGD comparison

x = np.arange(len(methods))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 4))

bars1 = ax.bar(
    x - width / 2,
    best_pgd,
    width,
    label="Best PGD"
)

bars2 = ax.bar(
    x + width / 2,
    final_pgd,
    width,
    label="Final PGD"
)

# Add numerical labels above each bar
ax.bar_label(bars1, fmt="%.2f", padding=3, fontsize=9)
ax.bar_label(bars2, fmt="%.2f", padding=3, fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(methods)
ax.set_ylabel("PGD Accuracy (%)")
ax.set_ylim(0, 65)

# Move legend above the chart
ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=2,
    frameon=False
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig("figures/best_final_pgd.pdf", bbox_inches="tight")
plt.close()


# 6. Complete Hyperopt LaTeX table

params = df["params"].apply(json.loads).apply(pd.Series)

table = pd.concat(
    [
        df[["trial"]],
        params[["app_mag", "app_prob", "geo_mag", "geo_prob"]],
        df[["final_acc", "final_pgd", "best_pgd"]]
    ],
    axis=1
)

table.to_latex(
    "figures/hyperopt_trials.tex",
    index=False,
    longtable=True,
    float_format="%.4f",
    escape=True,
    caption="Complete 40-trial Hyperopt search results.",
    label="tab:hyperopt_trials"
)

print("All figures and tables saved to figures/")
