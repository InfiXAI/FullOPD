"""Render the published benchmarks and anonymized 9-teacher loss history."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT.parents[1] / "imgs" / "fullopd"

INK, INK2, MUTED = "#111827", "#374151", "#6B7280"
BG_AX, GRID, SPINE = "#F8FAFC", "#E5E7EB", "#CBD5E1"

C_FULL, C_FULL_TINT = "#E05A2B", "#FEF3EE"
C_VERL, C_SLIME, C_KD = "#4A77A8", "#7C8A9E", "#2D8A8A"

# 9 distinct, balanced editorial colors for T1..T9
TEACHER_COLORS = [
    "#E05A2B",  # T1 vermilion
    "#D9822B",  # T2 burnt amber
    "#C4A43D",  # T3 ochre gold
    "#4C9A73",  # T4 sage emerald
    "#2D8A8A",  # T5 deep teal
    "#3E7CB1",  # T6 cerulean blue
    "#5C6BC0",  # T7 indigo slate
    "#8E63A6",  # T8 muted plum
    "#C45B7A",  # T9 dusty rose
]

COLORS = {"fullopd": C_FULL, "slime-sampled": C_SLIME, "verl": C_VERL, "kdflow": C_KD}
NAMES = {"fullopd": "FullOPD", "slime-sampled": "Slime", "verl": "verl", "kdflow": "KDFlow"}
ORDER = ["fullopd", "verl", "slime-sampled", "kdflow"]

PHASES = [
    ("t_rollout", "Generation", "#B8CFE5"),
    ("t_teacher_exposed", "Teacher", "#F2A86C"),
    ("t_learner_recompute", "Recompute", "#D45D6A"),
    ("t_learner_backbone", "Learner", "#4B6B8A"),
    ("t_learner_kl_and_head", "Head / loss", "#E05A2B"),
    ("t_weight_sync", "Weight sync", "#76B5AE"),
    ("t_lifecycle", "Lifecycle", "#D5DCE4"),
]


def read(name):
    with (ROOT / "data" / name).open() as f:
        return list(csv.DictReader(f))


BY_KEY = {(r["framework"], int(r["response_tokens"]), int(r["teachers"])): r for r in read("summary.csv")}


def val(fw, length, teachers, key):
    return float(BY_KEY[fw, length, teachers][key])


def ema(arr, alpha=0.25):
    out = np.empty_like(arr, dtype=float)
    cur = float(arr[0])
    for i, x in enumerate(arr):
        cur = alpha * float(x) + (1.0 - alpha) * cur
        out[i] = cur
    return out


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Avenir Next", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.85,
        "axes.facecolor": BG_AX,
        "figure.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "svg.fonttype": "none",
        "svg.hashsalt": "fullopd-figures-v5",
        "pdf.fonttype": 42,
        "path.simplify": False,
    })


def make_canvas(w, h, title, tag):
    fig = plt.figure(figsize=(w, h), dpi=240)
    fig.text(0.052, 0.955, title, fontsize=15.0, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.968, 0.946, tag, fontsize=9.4, color=MUTED, ha="right", va="top")
    fig.add_artist(Line2D([0.052, 0.095], [0.902, 0.902], transform=fig.transFigure, color=C_FULL, lw=2.8))
    fig.add_artist(Line2D([0.102, 0.968], [0.902, 0.902], transform=fig.transFigure, color=GRID, lw=0.85))
    return fig


def style_ax(ax, grid="y"):
    ax.grid(False)
    if grid in ("y", "both"):
        ax.grid(True, axis="y", color=GRID, lw=0.75)
    if grid in ("x", "both"):
        ax.grid(True, axis="x", color=GRID, lw=0.65)
    ax.tick_params(labelsize=8.6, pad=4)


def save_fig(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=240)
    plt.close(fig)


# === Figure 4: 9-Teacher Production Training Loss (9 distinct colors) ===
def plot_training_loss():
    raw = defaultdict(list)
    for r in read("loss_history.csv"):
        raw[r["series"]].append((int(r["step"]), float(r["reverse_kl"])))
    data = {}
    for s, pts in raw.items():
        pts.sort()
        data[s] = (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))

    fig = make_canvas(13.6, 6.9, "InfiX MOPD training loss", "95 steps")
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.95],
                              left=0.058, right=0.968, top=0.840, bottom=0.095, wspace=0.18)

    # Left: Total reverse KL
    ax_tot = fig.add_subplot(outer[0, 0])
    style_ax(ax_tot, grid="both")
    xs, ys = data["total"]
    ys_s = ema(ys, 0.24)
    ax_tot.plot(xs, ys, color=C_FULL, alpha=0.28, lw=1.15, gid="history-9-teacher-total", label="Recorded")
    ax_tot.plot(xs, ys_s, color=C_FULL, lw=2.5, label="EMA")
    ax_tot.fill_between(xs, ys_s, 0.036, color=C_FULL, alpha=0.08)
    ax_tot.scatter([xs[0], xs[-1]], [ys[0], ys[-1]], s=54, color=C_FULL, edgecolor="#FFFFFF", lw=1.5, zorder=5)
    ax_tot.text(xs[0] + 2.0, ys[0] + 0.0014, f"{ys[0]:.4f}", fontsize=8.8, fontweight="bold", color=INK)
    ax_tot.text(xs[-1] - 1.5, ys[-1] - 0.0032, f"{ys[-1]:.4f}", fontsize=8.8, fontweight="bold", color=C_FULL, ha="right")
    ax_tot.set_ylim(0.036, 0.075)
    ax_tot.set_xlim(-2, xs[-1] + 2)
    ax_tot.set_ylabel("reverse KL", fontsize=9.2, fontweight="bold")
    ax_tot.set_xlabel("Step", fontsize=8.8)
    ax_tot.set_title("Total reverse KL", fontsize=10.6, fontweight="bold", loc="left", pad=8)
    ax_tot.legend(loc="upper right", frameon=False, fontsize=8.4)

    # Right: 3x3 Per-Teacher Weighted KL (9 distinct colors)
    gs_t = outer[0, 1].subgridspec(3, 3, wspace=0.24, hspace=0.42)
    for i in range(9):
        r, c = divmod(i, 3)
        ax = fig.add_subplot(gs_t[r, c])
        style_ax(ax, grid="both")
        sname = f"T{i + 1}"
        tx, ty = data[sname]
        ym = ty * 1000.0
        ys_s = ema(ym, 0.25)
        col = TEACHER_COLORS[i]
        ax.plot(tx, ym, color=col, alpha=0.26, lw=0.95, gid=f"history-9-teacher-{sname}")
        ax.plot(tx, ys_s, color=col, lw=1.9)
        ax.fill_between(tx, ys_s, 0, color=col, alpha=0.07)
        ax.set_ylim(0, float(ym.max()) * 1.22)
        ax.set_xlim(-1, tx[-1] + 1)
        label = "T7 · student model" if sname == "T7" else sname
        ax.set_title(label + (" (x10^-3)" if i == 0 else ""), fontsize=9.0, fontweight="bold", loc="left", pad=4, color=col)
        ax.tick_params(labelsize=7.5)
        if r == 2:
            ax.set_xlabel("Step", fontsize=8.0)

    save_fig(fig, "04_training_loss")


# === Figures 5–6: Four-Framework Speed, One Figure per Response Length ===
def plot_speed_comparison():
    ns, x, bw = [1, 2, 4], np.arange(3), 0.185
    for resp in (4096, 32768):
        tag = f"{resp // 1024}K"
        fig = make_canvas(10.8, 4.8, f"End-to-end speed · {tag}-token responses", "")
        ax = fig.add_subplot(111)
        fig.subplots_adjust(left=0.085, right=0.968, top=0.755, bottom=0.13)
        style_ax(ax, grid="y")
        ymax = max(val(f, resp, n, "mean_step_s") for f in ORDER for n in ns) * 1.16
        for f_i, f in enumerate(ORDER):
            xpos = x + (f_i - 1.5) * (bw + 0.025)
            ys = np.array([val(f, resp, n, "mean_step_s") for n in ns])
            is_f = f == "fullopd"
            bars = ax.bar(xpos, ys, width=bw, color=COLORS[f], alpha=1.0 if is_f else 0.88,
                          edgecolor="#FFFFFF", lw=1.0, label=NAMES[f], zorder=3)
            for n, bar in zip(ns, bars):
                bar.set_gid(f"speed-{f}-{resp}-n{n}")
            for xp, yi in zip(xpos, ys):
                ax.text(xp, yi + ymax * 0.018, f"{yi:.1f}", ha="center", va="bottom",
                        fontsize=9.0 if is_f else 8.6, fontweight="bold" if is_f else "normal",
                        color=C_FULL if is_f else MUTED)
        ax.set_xticks(x)
        ax.set_xticklabels(["1 teacher", "2 teachers", "4 teachers"], fontsize=9.2, fontweight="bold")
        ax.set_ylabel("Step time (s)", fontsize=9.4, fontweight="bold")
        ax.set_ylim(0, ymax)
        h0, l0 = ax.get_legend_handles_labels()
        fig.legend(h0, l0, loc="upper left", bbox_to_anchor=(0.075, 0.870), ncol=4,
                   frameon=False, fontsize=9.4, columnspacing=2.5)
        save_fig(fig, "05_speed_4k" if resp == 4096 else "06_speed_32k")


# === Figures 7–8: Four-Framework Breakdown, N=1 Only ===
def plot_step_breakdown():
    y, ylabels = np.arange(len(ORDER)), [NAMES[f] for f in ORDER]
    for resp in (4096, 32768):
        tag = f"{resp // 1024}K"
        fig = make_canvas(12.8, 4.8, f"Step-time breakdown · {tag}-token responses", "")
        gs = gridspec.GridSpec(1, 2, figure=fig, left=0.095, right=0.968, top=0.790,
                               bottom=0.205, wspace=0.24)
        for col, excl in enumerate((False, True)):
            ax = fig.add_subplot(gs[0, col])
            style_ax(ax, grid="x")
            ax.axhspan(-0.42, 0.42, color=C_FULL_TINT, zorder=0)
            phases = PHASES[1:] if excl else PHASES
            left = np.zeros(len(ORDER))
            for pkey, plab, pcol in phases:
                vals = np.array([val(f, resp, 1, pkey) for f in ORDER])
                bars = ax.barh(y, vals, left=left, height=0.52, color=pcol,
                               edgecolor="#FFFFFF", lw=0.9, zorder=3)
                view = "without-generation" if excl else "complete"
                for framework, bar in zip(ORDER, bars):
                    bar.set_gid(f"breakdown-{framework}-{resp}-n1-{view}-{pkey}")
                thresh = (2.6 if resp == 4096 else 7.2) if excl else (5.5 if resp == 4096 else 26.0)
                for yi, lv, wv in zip(y, left, vals):
                    if wv >= thresh:
                        tc = "#FFFFFF" if pcol in ("#4B6B8A", "#D45D6A", "#E05A2B") else INK
                        ax.text(lv + wv / 2, yi, f"{wv:.1f}", ha="center", va="center",
                                fontsize=7.6, fontweight="bold", color=tc, zorder=4)
                left += vals
            xmax = float(left.max()) * 1.18
            ax.set_xlim(0, xmax)
            for yi, (tot, f) in enumerate(zip(left, ORDER)):
                is_f = f == "fullopd"
                ax.text(tot + xmax * 0.018, yi, f"{tot:.1f} s", va="center", ha="left",
                        fontsize=8.6 if is_f else 8.2, fontweight="bold" if is_f else "normal",
                        color=C_FULL if is_f else INK2)
            ax.set_yticks(y)
            ax.set_yticklabels(ylabels, fontsize=9.4, fontweight="bold")
            ax.get_yticklabels()[0].set_color(C_FULL)
            ax.invert_yaxis()
            ax.set_title("Generation excluded (s)" if excl else "Complete step (s)",
                         fontsize=10.2, fontweight="bold", loc="left", pad=8)
        handles = [Patch(facecolor=c, label=l) for _, l, c in PHASES]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.025),
                   ncol=7, frameon=False, fontsize=8.4, handlelength=1.2)
        save_fig(fig, "07_breakdown_4k" if resp == 4096 else "08_breakdown_32k")


def main():
    setup()
    plot_training_loss()
    plot_speed_comparison()
    plot_step_breakdown()
    print("Rendered 4K/32K speed, single-teacher breakdown and 9-teacher loss figures.")


if __name__ == "__main__":
    main()
