"""Generate the two data-driven figures for PAPER_IBERAMIA.tex:
  figures/phase_diagram.pdf   -- gradient-vs-exact counterfactual-size gap (Table 2)
  figures/transfer_heatmaps.pdf -- per-dataset transfer matrices (Table 3)
Numbers are the final 200x5 results (identical to the LaTeX tables).
Run:  python -m Counterfactual_HDC.make_iberamia_figures
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)

# ---- Phase diagram (Table 2): gradient |S| - exact |S| ----
classifiers = ["LogReg\n(linear)", "MLP\n(ReLU)", "HDC\n(sign)", "GIN\n(msg-pass)"]
per_ds = {"BBBP": [0.00, 0.01, 0.23, 3.40],
          "BACE": [0.00, 0.00, 0.52, 1.38],
          "ClinTox": [0.00, 0.06, 0.14, 2.58]}
mean_gap = [0.00, 0.02, 0.30, 2.45]
colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3"]

fig, ax = plt.subplots(figsize=(5.2, 3.4))
x = np.arange(len(classifiers))
bars = ax.bar(x, mean_gap, color=colors, width=0.6, zorder=2)
# overlay per-dataset points
for ds, vals in per_ds.items():
    ax.scatter(x, vals, s=22, color="black", alpha=0.55, zorder=3)
for xi, m in zip(x, mean_gap):
    ax.text(xi, m + 0.07, f"{m:.2f}", ha="center", va="bottom", fontsize=10,
            fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(classifiers, fontsize=9)
ax.set_ylabel(r"gradient $|S|$ $-$ exact $|S|$")
ax.set_title("Exact-vs-approximate counterfactual gap", fontsize=10)
ax.set_ylim(0, 3.7)
ax.grid(axis="y", alpha=0.3, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "phase_diagram.pdf"))
print("wrote phase_diagram.pdf")

# ---- Transfer heatmaps (Table 3) ----
labels = ["HDC", "LR", "MLP", "GIN"]
mats = {
    "BBBP": [[1.00, 0.11, 0.08, 0.42],
             [0.29, 1.00, 0.25, 0.52],
             [0.23, 0.26, 1.00, 0.54],
             [0.03, 0.01, 0.00, 1.00]],
    "BACE": [[1.00, 0.27, 0.23, 0.25],
             [0.03, 1.00, 0.12, 0.26],
             [0.12, 0.50, 1.00, 0.24],
             [0.01, 0.01, 0.01, 1.00]],
    "ClinTox": [[1.00, 0.01, 0.00, 0.71],
                [0.79, 1.00, 0.05, 0.97],
                [0.84, 0.26, 1.00, 0.99],
                [0.10, 0.00, 0.00, 1.00]],
}
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
for ax, (ds, M) in zip(axes, mats.items()):
    M = np.array(M)
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks(range(4)); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("target");
    if ds == "BBBP":
        ax.set_ylabel("source")
    ax.set_title(ds, fontsize=10)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] < 0.6 else "black")
fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02,
             label="P(target flips | source counterfactual)")
fig.suptitle("Counterfactual transfer between classifier families", fontsize=11)
fig.savefig(os.path.join(FIG, "transfer_heatmaps.pdf"), bbox_inches="tight")
print("wrote transfer_heatmaps.pdf")
