#!/usr/bin/env python3
"""
Figures for the row-wise neutrosophic correction (whole f_max column).

Reads the outputs of rnis.pipeline.phase2_rowwise:
  - rowwise_all_levels_summary.csv               (one row per rate x regressor x seed)
  - missing_<rate>/<regressor>/rowwise_cells.csv (cells of the first seed)
  - missing_<rate>/<regressor>/ga_history.csv

Writes to results/plots/rowwise/:
  1. rowwise_rmse_column.png        whole-column RMSE: z-score vs neutro, by rate
  2. rowwise_rmse_by_cell_type.png  RMSE by cell type (missing, corrupted, clean)
  3. rowwise_detection_roc.png      ROC curves for error detection (score F_i)
  4. rowwise_correction_scatter.png true value vs observed / corrected, by status
  5. rowwise_uncertainty.png        calibration of sigma_i (non-homogeneous uncertainty)
  6. rowwise_intervals.png          PICP and MPIW of the missing cells
  7. rowwise_target_rmse.png        downstream effect on the target
  8. rowwise_triplets.png           distribution of T_i and F_i by status
  9. rowwise_ga_history.png         GA convergence (fitness per cycle)
"""

from rnis.paths import CONFIG_PATH, PLOTS_DIR, ROWWISE_DIR, resolve
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from rnis.core.neutro_rowwise import CLEAN, MISSING, NOISY, GROSS

# Colour = method, identical in all figures
METHODS = {
    "neutro": ("Neutro row-wise", "#2a78d6", "o"),
    "zfix": ("Regression + z-score", "#eb6834", "s"),
    "naive": ("Raw column", "#1baf7a", "^"),
}
REFERENCE = "#8a8984"  # true column / neutral references
STATUS = {
    CLEAN: ("Clean", "#b5b4ae", "o"),
    MISSING: ("Missing", "#2a78d6", "o"),
    NOISY: ("Noisy", "#1baf7a", "s"),
    GROSS: ("Gross", "#eb6834", "^"),
}
LEVEL_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281"]

INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 6,
    "font.size": 10, "axes.titlesize": 11, "legend.frameon": False,
})


def _level_colors(levels):
    idx = np.linspace(0, len(LEVEL_RAMP) - 1, len(levels)).round().astype(int)
    return {lvl: LEVEL_RAMP[i] for lvl, i in zip(levels, idx)}


def _facets(n, width=5.0, height=4.0, sharey=True):
    fig, axes = plt.subplots(1, n, figsize=(width * n, height), sharey=sharey, squeeze=False)
    return fig, axes[0]


def _save(fig, out_dir, name):
    if not fig.get_layout_engine():
        fig.tight_layout()
    path = out_dir / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def _band(ax, g, col, key):
    label, color, marker = METHODS[key]
    m, s = g[col].mean(), g[col].std().fillna(0.0)
    ax.plot(m.index, m.values, color=color, marker=marker, label=label)
    ax.fill_between(m.index, (m - s).values, (m + s).values, color=color, alpha=0.15, linewidth=0)


def plot_rmse_column(df, out_dir):
    regs = sorted(df["regressor"].unique())
    fig, axes = _facets(len(regs))
    for ax, reg in zip(axes, regs):
        g = df[df["regressor"] == reg].groupby("missing_percent")
        _band(ax, g, "rmse_col_zfix", "zfix")
        _band(ax, g, "rmse_col_neutro", "neutro")
        ax.set_title(f"{reg}  (raw column: {g['rmse_col_naive'].mean().mean():.3f})")
        ax.set_xlabel("Missing values (%)")
    axes[0].set_ylabel("RMSE of the f_max column (test)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Whole-column correction: mean +/- standard deviation over the seeds", color=INK)
    _save(fig, out_dir, "rowwise_rmse_column.png")


def plot_rmse_by_cell_type(df, out_dir):
    types = [("Missing cells", "rmse_miss_reg", "rmse_miss_neutro"),
             ("Corrupted cells", "rmse_corrupt_zfix", "rmse_corrupt_neutro"),
             ("Clean cells (degradation)", "rmse_clean_zfix", "rmse_clean_neutro")]
    regs = sorted(df["regressor"].unique())
    means = df.groupby("regressor").mean(numeric_only=True)
    fig, axes = _facets(len(types), width=4.5, sharey=False)
    x = np.arange(len(regs))
    w = 0.38
    for ax, (title, base_col, neutro_col) in zip(axes, types):
        top = 0.0
        for off, col, key in ((-w / 2, base_col, "zfix"), (w / 2, neutro_col, "neutro")):
            label, color, _ = METHODS[key]
            vals = means.loc[regs, col].values
            ax.bar(x + off, vals, width=w - 0.04, color=color, label=label)
            for xi, v in zip(x + off, vals):
                ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK_2)
            top = max(top, np.nanmax(vals))
        ax.set_ylim(0, top * 1.12)
        ax.set_xticks(x, regs)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("RMSE (test, mean over rates and seeds)")
    raw = means["rmse_corrupt_obs"].mean()
    axes[1].set_title(f"Corrupted cells\n(raw observed values: {raw:.3f})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save(fig, out_dir, "rowwise_rmse_by_cell_type.png")


def plot_detection_roc(cells, out_dir):
    regs = sorted({r for _, r in cells})
    levels = sorted({l for l, _ in cells})
    colors = _level_colors(levels)
    fig, axes = _facets(len(regs), width=4.5, height=4.5)
    for ax, reg in zip(axes, regs):
        for lvl in levels:
            c = cells.get((lvl, reg))
            if c is None:
                continue
            t = c[(c["split"] == "test") & (c["status"] != MISSING)]
            y = (t["status"] != CLEAN).astype(int)
            if 0 < y.sum() < len(y):
                fpr, tpr, _ = roc_curve(y, t["F"])
                ax.plot(fpr, tpr, color=colors[lvl], linewidth=1.6,
                        label=f"{lvl} %  (AUC {roc_auc_score(y, t['F']):.2f})")
        ax.plot([0, 1], [0, 1], color=REFERENCE, linestyle="--", linewidth=1)
        ax.set_title(reg)
        ax.set_xlabel("False positive rate")
        ax.legend(loc="lower right", fontsize=8, title="Missing", title_fontsize=8)
    axes[0].set_ylabel("True positive rate")
    fig.suptitle("Detection of erroneous values by F_i (first seed, test)", color=INK)
    _save(fig, out_dir, "rowwise_detection_roc.png")


def plot_correction_scatter(cells, out_dir, level=None, reg=None):
    levels = sorted({l for l, _ in cells})
    level = level if level in levels else levels[len(levels) // 2]
    reg = reg or sorted({r for l, r in cells if l == level})[0]
    c = cells[(level, reg)]
    t = c[c["split"] == "test"]
    lo, hi = np.nanpercentile(np.r_[t["x_true"], t["x_star"]], [0.5, 99.5])
    fig, axes = _facets(2, width=5.0, height=5.0)
    panels = (("Before: observed value (missing = x_hat)", np.where(t["status"] == MISSING, t["x_hat"], t["x_obs"])),
              ("After: corrected value x*", t["x_star"].values))
    for ax, (title, yv) in zip(axes, panels):
        for st in (CLEAN, MISSING, NOISY, GROSS):
            m = (t["status"] == st).values
            label, color, marker = STATUS[st]
            ax.scatter(t["x_true"][m], yv[m], s=14 if st == CLEAN else 22, color=color, marker=marker,
                       edgecolors=SURFACE, linewidths=0.6, label=f"{label} ({m.sum()})", zorder=2 if st == CLEAN else 3)
        ax.plot([lo, hi], [lo, hi], color=INK_2, linewidth=1, linestyle="--", zorder=4)
        ax.set_title(title)
        ax.set_xlabel("True f_max value")
    axes[0].set_ylabel("Value in the column")
    pad = 0.05 * (hi - lo)
    ylo, yhi = np.nanpercentile(t["x_obs"], [0.5, 99.5])
    axes[0].set_ylim(min(lo, ylo) - pad, max(hi, yhi) + pad)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Cell-by-cell correction ({reg}, {level} % missing, test)", color=INK)
    _save(fig, out_dir, "rowwise_correction_scatter.png")


def plot_uncertainty(cells, out_dir, n_bins=10):
    regs = sorted({r for _, r in cells})
    fig, axes = _facets(len(regs), width=4.5, height=4.5, sharey=False)
    for ax, reg in zip(axes, regs):
        frames = [c for (_, r), c in cells.items() if r == reg]
        t = pd.concat(frames)
        t = t[(t["split"] == "test") & (t["status"].isin([CLEAN, MISSING]))]
        t = t.assign(bin=pd.qcut(t["sigma"], n_bins, labels=False, duplicates="drop"))
        b = t.groupby("bin").apply(lambda g: pd.Series({
            "sigma": g["sigma"].mean(),
            "rmse": np.sqrt(np.mean((g["x_true"] - g["x_hat"]) ** 2)),
        }), include_groups=False)
        top = max(b["sigma"].max(), b["rmse"].max()) * 1.05
        ax.plot([0, top], [0, top], color=REFERENCE, linestyle="--", linewidth=1, label="Perfect calibration")
        ax.plot(b["sigma"], b["rmse"], color=METHODS["neutro"][1], marker="o", label="Deciles of sigma_i")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_title(reg)
        ax.set_xlabel("Predicted uncertainty sigma_i")
    axes[0].set_ylabel("RMSE observee |x_true - x_hat|")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Non-homogeneous uncertainty: predicted sigma_i vs actual error (test, all rates)", color=INK)
    _save(fig, out_dir, "rowwise_uncertainty.png")


def plot_intervals(df, out_dir, target=0.9):
    regs = sorted(df["regressor"].unique())
    styles = ["-", "--", ":", "-."]
    markers = ["o", "s", "^", "D"]
    color = METHODS["neutro"][1]
    fig, axes = _facets(2, width=5.5, sharey=False)
    for i, reg in enumerate(regs):
        g = df[df["regressor"] == reg].groupby("missing_percent")
        for ax, col in zip(axes, ("picp_miss", "mpiw_miss")):
            m = g[col].mean()
            ax.plot(m.index, m.values, color=color, linestyle=styles[i % 4], marker=markers[i % 4], label=reg)
    axes[0].axhline(target, color=REFERENCE, linestyle="--", linewidth=1)
    axes[0].annotate(f"target {target:.2f}", xy=(1.0, target), xycoords=("axes fraction", "data"),
                     ha="right", va="bottom", fontsize=8, color=INK_2)
    axes[0].set_title("Coverage (PICP) of the missing cells")
    axes[0].set_ylabel("PICP")
    axes[1].set_title("Mean width (MPIW) of the intervals")
    axes[1].set_ylabel("MPIW (f_max units)")
    for ax in axes:
        ax.set_xlabel("Missing values (%)")
    axes[0].legend(loc="center right", fontsize=8)
    _save(fig, out_dir, "rowwise_intervals.png")


def plot_target_rmse(df, out_dir):
    regs = sorted(df["regressor"].unique())
    fig, axes = _facets(len(regs), sharey=False)
    for ax, reg in zip(axes, regs):
        g = df[df["regressor"] == reg].groupby("missing_percent")
        ref = g["rmse_target_true"].mean()
        ax.plot(ref.index, ref.values, color=REFERENCE, linestyle="--", linewidth=1.5, label="True column")
        for key in ("naive", "zfix", "neutro"):
            label, color, marker = METHODS[key]
            m = g[f"rmse_target_{key}"].mean()
            ax.plot(m.index, m.values, color=color, marker=marker, label=label)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_xlabel("Missing values (%)")
        if ref.max() < 1e-4:
            ax.set_title(f"{reg}\n(target predicted exactly: negligible numerical differences)")
        else:
            ax.set_title(reg)
    axes[0].set_ylabel("Target RMSE (test)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Downstream effect: target prediction with each version of f_max", color=INK)
    _save(fig, out_dir, "rowwise_target_rmse.png")


def plot_triplets(cells, out_dir):
    t = pd.concat(cells.values())
    t = t[(t["split"] == "test") & (t["status"] != MISSING)]
    order = [CLEAN, NOISY, GROSS]
    fig, axes = _facets(2, width=5.0, sharey=True)
    for ax, col, title in ((axes[0], "T", "Trust T_i"), (axes[1], "F", "Suspicion F_i")):
        data = [t.loc[t["status"] == st, col].values for st in order]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops={"color": INK, "linewidth": 1.5})
        for patch, st in zip(bp["boxes"], order):
            patch.set_facecolor(STATUS[st][1])
            patch.set_edgecolor(SURFACE)
        ax.set_xticks(range(1, len(order) + 1), [f"{STATUS[st][0]}\n(n={len(d)})" for st, d in zip(order, data)])
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Degree value")
    fig.suptitle("Per-row triplets by the true status of the observed cells (test)", color=INK)
    _save(fig, out_dir, "rowwise_triplets.png")


def plot_ga_history(histories, out_dir):
    regs = sorted({r for _, r in histories})
    levels = sorted({l for l, _ in histories})
    colors = _level_colors(levels)
    fig, axes = _facets(len(regs), width=4.5)
    for ax, reg in zip(axes, regs):
        for lvl in levels:
            h = histories.get((lvl, reg))
            if h is not None:
                ax.plot(h["cycle"], h["fitness"], color=colors[lvl], marker="o", label=f"{lvl} %")
        ax.set_title(reg)
        ax.set_xlabel("Coevolution cycle (0 = guided initialisation)")
        ax.set_xticks(sorted(next(iter(histories.values()))["cycle"]))
    axes[0].set_ylabel("Fitness J (best individual)")
    axes[0].legend(loc="upper right", fontsize=8, title="Missing", title_fontsize=8)
    fig.suptitle("Convergence of the cooperative GA (first seed)", color=INK)
    _save(fig, out_dir, "rowwise_ga_history.png")


def _load_runs(in_dir, filename):
    runs = {}
    for p in sorted(in_dir.glob(f"missing_*/*/{filename}")):
        level = int(p.parent.parent.name.split("_")[1])
        runs[(level, p.parent.name)] = pd.read_csv(p)
    return runs


def main(in_dir=None, out_dir=None, config=None):
    if in_dir is None and config and Path(config).exists():
        with open(config, "r", encoding="utf-8") as f:
            in_dir = json.load(f).get("rowwise", {}).get("outdir")
    in_dir = resolve(in_dir) if in_dir else ROWWISE_DIR
    out_dir = resolve(out_dir) if out_dir else PLOTS_DIR / "rowwise"
    summary = in_dir / "rowwise_all_levels_summary.csv"
    if not summary.exists():
        print(f"Warning: {summary} not found; run 'python run_all.py rowwise' first.")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(summary)
    cells = _load_runs(in_dir, "rowwise_cells.csv")
    histories = _load_runs(in_dir, "ga_history.csv")

    plot_rmse_column(df, out_dir)
    plot_rmse_by_cell_type(df, out_dir)
    plot_intervals(df, out_dir)
    plot_target_rmse(df, out_dir)
    if cells:
        plot_detection_roc(cells, out_dir)
        plot_correction_scatter(cells, out_dir)
        plot_uncertainty(cells, out_dir)
        plot_triplets(cells, out_dir)
    if histories:
        plot_ga_history(histories, out_dir)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figures for the row-wise neutrosophic correction")
    parser.add_argument("--config", default=str(CONFIG_PATH), help="Path to config.json (reads rowwise.outdir)")
    parser.add_argument("--input", default=None, help="Output folder of phase2_rowwise (takes precedence over --config)")
    parser.add_argument("--out", default=None, help="Figures folder (default: results/plots/rowwise)")
    args = parser.parse_args()
    main(args.input, args.out, args.config)
