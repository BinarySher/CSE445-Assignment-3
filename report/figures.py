"""Figures for both PDFs, drawn from the saved results. Run: python report/figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
LABEL = {"decision_tree": "Decision tree", "logistic_regression": "Logistic regression",
         "random_forest": "Random forest", "svc": "SVM (RBF)", "deep_classifier": "Deep net"}


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def q_learning():
    r = load("problem1/outputs/results.json")
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    for key, color, name in (("steps_fixed", ORANGE, "constant ε = 0.1"),
                             ("steps", BLUE, "decaying ε (main run)")):
        y = np.convolve(r[key], np.ones(20) / 20, mode="valid")
        ax.plot(np.arange(20, len(y) + 20), y, color=color, lw=2, label=name)
    ax.axhline(2, color=MUTED, lw=1, ls="--")
    ax.text(500, 1.93, "shortest path = 2 steps", ha="right", va="top", color=MUTED, fontsize=8)
    ax.set(xlabel="Episode", ylabel="Steps per episode\n(20-episode mean)", ylim=(1.5, None))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False)
    fig.savefig(FIG / "q_learning_curve.png")


def architecture():
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.set(xlim=(0, 100), ylim=(0, 58))
    ax.axis("off")

    def box(x, y, w, h, title, body="", fill="#ffffff", edge=MUTED):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=fill, ec=edge, lw=1.2))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", weight="bold", fontsize=8.5)
        if body:
            ax.text(x + w / 2, y + (h - 4.2) / 2, body, ha="center", va="center", fontsize=7.3,
                    linespacing=1.35)

    def arrow(a, b, text="", at=None, ha="center"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=INK, lw=1.2,
                                     shrinkA=0, shrinkB=0))
        if text:
            ax.text(*at, text, ha=ha, va="center", fontsize=7.3, color=INK)

    ax.add_patch(FancyBboxPatch((0.5, 0.5), 99, 49, boxstyle="round,pad=0,rounding_size=1.5",
                                fc="#f7f9fc", ec="#b9c4d2", lw=1, ls="--"))
    ax.text(98, 2.8, "WSL2 (Ubuntu 22.04)", fontsize=7.5, color=MUTED, ha="right", va="center")
    light = "#e3eefb"
    box(36, 52, 28, 5.5, "User request")
    box(36, 35, 28, 10, "Prompt state", "system prompt + history\n+ latest controller note", light, BLUE)
    box(3, 35, 22, 10, "Ollama :11434", "llama3.2:3b, Q4_K_M\nGPU + CPU")
    box(3, 18, 22, 10, "Parser", "Action + JSON input,\nor Final Answer", light, BLUE)
    box(36, 18, 28, 10, "Tool executor", "check names, convert types,\nblock repeats, catch errors", light, BLUE)
    box(75, 18, 22, 10, "ml_tools.py", "7 tools: scikit-learn\nand PyTorch")
    box(75, 35, 22, 10, "Error classifier", "SHAPE, NAN_LOSS,\nPARAMETER + hint", light, BLUE)
    box(3, 3, 22, 9, "Answer checks", "complete? grounded?", light, BLUE)
    box(36, 3, 28, 9, "Final Answer", "printed and logged")
    arrow((50, 52), (50, 45))
    arrow((36, 40), (25, 40), "prompt", (30.5, 41.6))
    arrow((14, 35), (14, 28), "reply", (15, 31.5), "left")
    arrow((25, 23), (36, 23), "action", (30.5, 24.6))
    arrow((64, 23), (75, 23), "call", (69.5, 24.6))
    arrow((50, 28), (50, 35), "Observation\n(JSON result)", (51, 31.5), "left")
    arrow((86, 28), (86, 35), "exception", (87, 31.5), "left")
    arrow((75, 40), (64, 40), "error text", (69.5, 41.6))
    arrow((14, 18), (14, 12), "final", (15, 15), "left")
    arrow((25, 7.5), (36, 7.5), "accepted", (30.5, 9.1))
    ax.plot([3, 1.6, 1.6, 41], [7.5, 7.5, 47.6, 47.6], color=INK, lw=1.2)
    arrow((41, 47.6), (41, 45))
    ax.text(14, 46.4, "rejected: reason", fontsize=7.3, ha="center", va="center")
    fig.savefig(FIG / "architecture.png")


def model_comparison():
    data = load("results/statistics.json")["datasets"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3), sharey=True, sharex=True)
    order = ["decision_tree", "random_forest", "deep_classifier", "svc", "logistic_regression"]
    for ax, (ds, title) in zip(axes, (("wine", "Wine"), ("breast_cancer", "Breast cancer"))):
        for i, m in enumerate(order):
            s = data[ds]["models"][m]
            ax.plot([s["mean"] - s["std"], s["mean"] + s["std"]], [i, i], color=BLUE, lw=2)
            ax.plot(s["mean"], i, "o", color=BLUE, ms=8, mec="white", mew=1.5)
            ax.text(s["mean"], i + 0.2, f"{s['mean']:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_title(title, fontsize=9, weight="bold", loc="left")
        ax.set(yticks=range(len(order)), yticklabels=[LABEL[m] for m in order],
               xlabel="Accuracy (mean ± 1 SD)", ylim=(-0.5, 4.7),
               xticks=[0.85, 0.90, 0.95, 1.00])
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png")


def latency():
    runs = [(load("results/latency_gpu.json"), BLUE, "GPU + CPU"),
            (load("results/latency_cpu.json"), ORANGE, "CPU only")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2))
    sizes = ["short", "medium", "long"]
    for ax, key, title in ((axes[0], "ttft_s", "Time to first token (s)"),
                           (axes[1], "output_tps", "Generation speed (tokens/s)")):
        top = max(r["sizes"][z][key]["mean"] for r, _, _ in runs for z in sizes)
        for k, (r, color, name) in enumerate(runs):
            y = [r["sizes"][z][key]["mean"] for z in sizes]
            x = np.arange(3) + (k - 0.5) * 0.36
            ax.bar(x, y, 0.33, color=color, label=name)
            for xi, yi in zip(x, y):
                ax.text(xi, yi + top * 0.02, f"{yi:.2f}" if yi < 10 else f"{yi:.0f}",
                        ha="center", va="bottom", fontsize=7.5)
        tokens = [round(runs[0][0]["sizes"][z]["prompt_tokens"]["mean"]) for z in sizes]
        ax.set_title(title, fontsize=9, weight="bold", loc="left")
        ax.set(xticks=range(3), xticklabels=tokens, xlabel="Prompt length (tokens)",
               ylim=(0, top * 1.15))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "latency.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for draw in (q_learning, architecture, model_comparison, latency):
        draw()
        print("ok", draw.__name__)
