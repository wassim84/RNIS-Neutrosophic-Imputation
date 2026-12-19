#!/usr/bin/env python3
"""
build_reports_winkler.py
========================
Regenerates the English synthesis report in reports/ from the multi-dataset campaign
with the Winkler width term (results/width_term/).

Unlike the older generator (build_word_reports.py), no number is hard-coded:
everything is read from all_runs.csv, tableA.csv and tableB.csv.

Usage:
    python -m rnis.reports.build_reports_winkler [--results results/width_term]
"""

import argparse
import sys
from datetime import date

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare
import docx
from docx.shared import Inches, Pt

from rnis.paths import ROOT, RESULTS_DIR, PLOTS_DIR, REPORTS_DIR, resolve
from rnis.reports.build_word_reports import (
    add_header, add_section_title, add_body_p, add_bullet, add_callout,
    add_image_if_exists, format_table, set_rtl,
)

sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from run_multi_dataset import DS  # noqa: E402

FIG_DIR = PLOTS_DIR / "reports"
METHOD_FIGS = RESULTS_DIR / "multi_dataset" / "figs"
ORDER = list(DS)
SHORT = {"LifeStyle_noleak": "Life Style", "Concrete": "Concrete", "Wine_white": "Wine white",
         "Wine_red": "Wine red", "Abalone": "Abalone", "California_5k": "California (5k)", "Adult": "Adult"}
COLORS = {"neutro": "#1F4E79", "conf": "#9DB4C8", "confg": "#E07B39", "scalar": "#7F7F7F"}


# ─────────────────────────────────────────────
#  1.  STATISTICS (read from the campaign)
# ─────────────────────────────────────────────

def _friedman(D, cols):
    M = D.groupby("dataset")[cols].mean().loc[ORDER]
    M2 = D.groupby(["dataset", "regressor"])[cols].mean()
    return {
        "ranks": M.rank(axis=1).mean().to_dict(),
        "p": friedmanchisquare(*[M[c] for c in cols]).pvalue,
        "ranks_blocks": M2.rank(axis=1).mean().to_dict(),
        "p_blocks": friedmanchisquare(*[M2[c] for c in cols]).pvalue,
        "n_blocks": len(M2),
    }


def _dataset_info():
    rows = {}
    for n, d in DS.items():
        cols = pd.read_csv(d["path"], nrows=1).columns
        n_rows = d.get("sub") or sum(1 for _ in open(d["path"], encoding="utf-8")) - 1
        n_bits = len([c for c in cols if c not in (d["target"], d["fmax"], *d["drop"])])
        rows[n] = dict(n_rows=n_rows, n_cols=len(cols), n_bits=n_bits, target=d["target"], fmax=d["fmax"])
    return rows


def compute_stats(results_dir):
    D = pd.read_csv(results_dir / "all_runs.csv")
    if "error" in D:
        D = D[D.error.isna()]
    A = pd.read_csv(results_dir / "tableA.csv").set_index("dataset").loc[ORDER]
    B = pd.read_csv(results_dir / "tableB.csv").set_index("dataset").loc[ORDER]

    cell = D.groupby(["dataset", "regressor", "missing_percent"])[["wis_neutro", "wis_conf", "wis_confg"]].mean()
    S = dict(
        D=D, A=A, B=B, info=_dataset_info(),
        n_runs=len(D), n_ds=D.dataset.nunique(), n_reg=D.regressor.nunique(),
        rates=sorted(D.missing_percent.unique()), n_seeds=D.seed.nunique(),
        K=int(D.K.iloc[0]), beta=float(D.beta.iloc[0]),
        f_rmse=_friedman(D, ["rmse_imp_reg", "rmse_imp_scalar", "rmse_imp_neutro"]),
        f_wis=_friedman(D, ["wis_neutro", "wis_conf", "wis_confg"]),
        wis_win_confg=float((cell.wis_neutro < cell.wis_confg).mean()),
        wis_win_conf=float((cell.wis_neutro < cell.wis_conf).mean()),
        picp_med=float(D.picp_neutro.median()),
        picp_conf_med=float(D.picp_conf.median()),
        picp_confg_med=float(D.picp_confg.median()),
        picp_by_rate=D.groupby("missing_percent").picp_neutro.median(),
        picp_by_ds_rate=D.groupby(["dataset", "missing_percent"]).picp_neutro.median().unstack().loc[ORDER],
        tgt_gain=D.assign(g=100 * (D.rmse_target_base - D.rmse_target_neutro) / D.rmse_target_base)
                  .groupby("dataset").g.median().loc[ORDER],
    )
    # Datasets where the neutrosophic interval significantly beats group conformal
    S["wis_sig"] = [n for n in ORDER if B.loc[n, "p_wis_holm"] < 0.05 and B.loc[n, "wis_win_neutro_vs_confg"] > 0.5]
    S["under"] = [n for n in ORDER if B.loc[n, "picp_neutro"] < 0.88]
    S["pt_up"] = [n for n in ORDER if A.loc[n, "p_neutro_holm"] < 0.05 and A.loc[n, "d_neutro_med"] > 0]
    S["pt_down"] = [n for n in ORDER if A.loc[n, "p_neutro_holm"] < 0.05 and A.loc[n, "d_neutro_med"] < 0]
    return S


# ─────────────────────────────────────────────
#  2.  FIGURES
# ─────────────────────────────────────────────

def make_figures(S):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    A, B = S["A"], S["B"]
    x = np.arange(len(ORDER))
    labels = [SHORT[n] for n in ORDER]
    paths = {}

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, (m, lab) in enumerate([("neutro", "Neutrosophic GA"), ("conf", "Split conformal"),
                                  ("confg", "Group conformal")]):
        ax.bar(x + (i - 1) * 0.27, B["picp_" + m], 0.27, label=lab, color=COLORS[m])
    ax.axhline(0.90, color="black", ls="--", lw=1, label="Target 0.90")
    ax.set_ylim(0.80, 0.965); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("Median PICP"); ax.legend(fontsize=8, ncol=4, loc="upper center")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    paths["picp"] = FIG_DIR / "fig4_picp_by_dataset.png"; fig.savefig(paths["picp"], dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ratio = B["wis_neutro"] / B["wis_confg"]
    ax.bar(x, ratio, color=[COLORS["neutro"] if r < 1 else COLORS["confg"] for r in ratio])
    ax.axhline(1.0, color="black", lw=1)
    for i, n in enumerate(ORDER):
        ax.text(i, ratio.iloc[i] + 0.005, f"win {100 * B.loc[n, 'wis_win_neutro_vs_confg']:.0f}%",
                ha="center", fontsize=8)
    ax.set_ylim(0.8, 1.05); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("WIS neutro / WIS group conformal\n(< 1 = better)")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    paths["wis"] = FIG_DIR / "fig5_wis_ratio.png"; fig.savefig(paths["wis"], dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(x - 0.2, A["d_scalar_med"], 0.4, label="Scalar calibration c_k", color=COLORS["scalar"])
    ax.bar(x + 0.2, A["d_neutro_med"], 0.4, label="Neutrosophic GA", color=COLORS["neutro"])
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("Median RMSE gain vs regression (%)"); ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    paths["rmse"] = FIG_DIR / "fig6_rmse_gain.png"; fig.savefig(paths["rmse"], dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    P = S["picp_by_ds_rate"]
    for n in ORDER:
        ax.plot(P.columns, P.loc[n], marker="o", label=SHORT[n])
    ax.axhline(0.90, color="black", ls="--", lw=1)
    ax.set_xlabel("Missingness (%)"); ax.set_ylabel("Median PICP (neutrosophic)")
    ax.set_xticks(P.columns); ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.grid(alpha=0.3); fig.tight_layout()
    paths["rate"] = FIG_DIR / "fig7_picp_by_rate.png"; fig.savefig(paths["rate"], dpi=160); plt.close(fig)
    return paths


# ─────────────────────────────────────────────
#  3.  TEXTS (English)
# ─────────────────────────────────────────────

def num(v, lang, d=2):
    s = f"{v:.{d}f}"
    return s


def pct(v, lang, d=1, sign=True):
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s + " %"


def pval(p, lang="en"):
    return "< " + num(1e-4, lang, 4) if p < 1e-4 else num(p, lang, 3)


def peq(p, lang):
    """'p = 0.005' or 'p < 0.0001'."""
    return "p " + (pval(p, lang) if p < 1e-4 else "= " + pval(p, lang))


AND = {"en": " and "}


def names(lst, lang="en"):
    lst = [SHORT[n] for n in lst]
    if not lst:
        return "—"
    return lst[0] if len(lst) == 1 else ", ".join(lst[:-1]) + AND[lang] + lst[-1]


MONTHS = {
    "en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"],
}


def today(lang):
    t = date.today()
    return f"{MONTHS[lang][t.month - 1]} {t.year}"


def text(lang, S):
    """All the texts of a report, computed from the statistics S."""
    A, B, fr, fw = S["A"], S["B"], S["f_rmse"], S["f_wis"]
    ls = A.loc["LifeStyle_noleak"]
    lsb = B.loc["LifeStyle_noleak"]
    n_bits_ls = S["info"]["LifeStyle_noleak"]["n_bits"]
    v = dict(
        n_runs=f"{S['n_runs']:,}", n_ds=S["n_ds"], n_reg=S["n_reg"],
        rates=", ".join(f"{r} %" for r in S["rates"]), n_seeds=S["n_seeds"], K=S["K"], nK=3 * S["K"],
        beta=num(S["beta"], lang, 1),
        picp=num(S["picp_med"], lang, 3), picp_conf=num(S["picp_conf_med"], lang, 3),
        picp_confg=num(S["picp_confg_med"], lang, 3),
        wis_win=pct(100 * S["wis_win_confg"], lang, 0, False), wis_win_conf=pct(100 * S["wis_win_conf"], lang, 0, False),
        rk_w=num(fw["ranks"]["wis_neutro"], lang), rk_wc=num(fw["ranks"]["wis_conf"], lang),
        rk_wg=num(fw["ranks"]["wis_confg"], lang), p_w=peq(fw["p"], lang), p_wb=peq(fw["p_blocks"], lang),
        rk_r=num(fr["ranks"]["rmse_imp_reg"], lang), rk_s=num(fr["ranks"]["rmse_imp_scalar"], lang),
        rk_n=num(fr["ranks"]["rmse_imp_neutro"], lang), p_r=peq(fr["p"], lang),
        rkb_r=num(fr["ranks_blocks"]["rmse_imp_reg"], lang), rkb_s=num(fr["ranks_blocks"]["rmse_imp_scalar"], lang),
        rkb_n=num(fr["ranks_blocks"]["rmse_imp_neutro"], lang), nb=fr["n_blocks"],
        rkb_w=num(fw["ranks_blocks"]["wis_neutro"], lang), rkb_wg=num(fw["ranks_blocks"]["wis_confg"], lang),
        ls_gain=pct(ls.d_neutro_med, lang), ls_scal=pct(ls.d_scalar_med, lang),
        ls_win=pct(100 * ls.win_neutro, lang, 0, False), ls_p=peq(ls.p_neutro_holm, lang)[2:],
        ls_picp=num(lsb.picp_neutro, lang, 3), ls_ratio=num(lsb.wis_ratio_neutro_conf, lang),
        n_bits_ls=n_bits_ls,
        wis_sig=names(S["wis_sig"], lang), n_wis_sig=len(S["wis_sig"]),
        under=names(S["under"], lang), pt_up=names(S["pt_up"], lang), pt_down=names(S["pt_down"], lang),
        under_vals=", ".join(f"{SHORT[n]} {num(B.loc[n, 'picp_neutro'], lang, 3)}" for n in S["under"]),
        tgt_max=pct(S["tgt_gain"].abs().max(), lang, 2, False),
    )

    if lang == "en":
        return dict(
            title="Robust Neutrosophic Imputation System (RNIS)",
            subtitle=f"Synthesis report: neutrosophic GA with a Winkler width term — {v['n_ds']}-dataset campaign",
            meta="RNIS Project • Scientific report",
            s1="1. Executive summary",
            summary=(f"This version of the report is based on the campaign with the Winkler width term "
                     f"(β = {v['beta']}, λ = 0.2): {v['n_runs']} runs, i.e. {v['n_ds']} datasets × {v['n_reg']} "
                     f"regressors × {len(S['rates'])} missingness rates ({v['rates']}) × {v['n_seeds']} seeds. "
                     "Every value below is read from results/width_term/."),
            key=[
                ("Intervals:", f"the neutrosophic GA has the best interval score (WIS): mean rank {v['rk_w']} versus "
                 f"{v['rk_wc']} (split conformal) and {v['rk_wg']} (group conformal), Friedman {v['p_w']}. It "
                 f"beats group conformal in {v['wis_win']} of regressor × rate cells, significantly (Holm) on "
                 f"{v['n_wis_sig']} of {v['n_ds']} datasets."),
                ("Coverage:", f"median PICP {v['picp']} for a 0.90 target (conformal: {v['picp_conf']} and "
                 f"{v['picp_confg']}). Intervals are narrower, at the cost of slight under-coverage on "
                 f"{v['under_vals']}."),
                ("Point accuracy:", f"scalar calibration c_k remains best (mean rank {v['rk_s']}, versus {v['rk_n']} "
                 f"for the neutrosophic GA and {v['rk_r']} for regression alone). The GA significantly lowers RMSE "
                 f"only on {v['pt_up']} (median gain {v['ls_gain']}); it significantly raises it on {v['pt_down']}."),
                ("Downstream target:", f"the effect on the downstream target prediction is negligible "
                 f"(|median gain| ≤ {v['tgt_max']})."),
            ],
            callout_t="Main message",
            callout=("The contribution of the neutrosophic GA is a narrower, better-scored uncertainty interval than "
                     "the conformal intervals, not a general reduction of point error. For the point estimate, "
                     "per-group scalar calibration is preferable."),
            s2="2. Processing: leakage-free protocol",
            steps=[
                "75/25 train/test split before any other operation.",
                "MCAR mask on f_max (the feature most correlated with the target), applied separately to train and test.",
                "Validation set V: 20% of the observed train rows (true value known).",
                "On the rest of the observed train: StandardScaler, feature-selection GA (GA 1), then the imputer "
                "(one of the 14 regressors).",
                f"Impute V and split it into K = {v['K']} quantile groups of the imputed value x̂.",
                "Neutrosophic GA (GA 2) optimised on V; scalar calibration c_k and conformal intervals computed on "
                "the same V.",
                "θ* and group edges frozen, applied to the missing test rows only, then compared to the true value.",
            ],
            s3="3. The two genetic algorithms",
            ga_rows=[
                ["", "GA 1: feature selection", "GA 2: neutrosophic"],
                ["Chromosome", "binary, 1 bit per feature", f"real in [0, 1], 3K = {v['nK']} genes"],
                ["Length", f"number of features (Life Style: {v['n_bits_ls']} bits)", f"{v['nK']} (K = {v['K']})"],
                ["Gene", "1 = feature kept, 0 = dropped", "(T, I, F) triplet of one group"],
                ["Fitness", "Ridge RMSE × (1 + 0.01 · proportion)", "RMSE/σ + λ · WIS/σ + η · mean(T² + F²)"],
                ["Operators", "tournament 3, uniform crossover 0.7, bit flip 0.02, elitism 2",
                 "tournament 3, uniform crossover 0.5, Gaussian mutation σ = 0.1, elitism 1"],
                ["Population / generations", "30 / 20", "30 / 50"],
            ],
            ga_text=(f"For an imputed value x̂ in group k: centre c = x̂ (1 + α T_k − γ F_k), half-width "
                     f"h = β I_k |x̂|, with α = γ = 0.1 and β = {v['beta']}. The Winkler term "
                     "WIS = (hi − lo) + (2/0.1) · (misses outside the interval) penalises both width and "
                     "non-covered values. It replaces the |PICP − 0.90| term of the previous version, which produced "
                     "over-wide intervals as soon as β was raised."),
            s4="4. Campaign datasets",
            ds_head=["Dataset", "Rows", "GA 1 bits", "Target", "Imputed f_max"],
            s5="5. Point accuracy (imputation RMSE)",
            a_head=["Dataset", "Reg. R²", "Best imputer", "Scalar gain", "Neutro gain", "% cells won", "Holm p"],
            a_text=(f"Gain = median RMSE reduction versus regression alone over regressor × rate cells. Friedman over "
                    f"the {v['n_ds']} datasets: mean ranks regression {v['rk_r']}, scalar {v['rk_s']}, neutro "
                    f"{v['rk_n']} ({v['p_r']}). Over the {v['nb']} dataset × regressor blocks: {v['rkb_r']}, "
                    f"{v['rkb_s']} and {v['rkb_n']}."),
            s6="6. Interval quality (PICP, MPIW, WIS)",
            b_head=["Dataset", "PICP neutro", "PICP conf.", "PICP group conf.", "WIS neutro", "WIS group conf.",
                    "% WIS won", "Holm p"],
            b_text=(f"Friedman on WIS: mean ranks neutro {v['rk_w']}, conformal {v['rk_wc']}, group conformal "
                    f"{v['rk_wg']} ({v['p_w']}). Over the {v['nb']} blocks: {v['rkb_w']} for neutro versus "
                    f"{v['rkb_wg']} for group conformal ({v['p_wb']}). The GA beats split conformal in "
                    f"{v['wis_win_conf']} of cells."),
            s7="7. Figures",
            caps=dict(
                fs="Figure 1: GA 1, feature selection with a binary chromosome.",
                gn="Figure 2: GA 2, 3K chromosome and neutrosophic correction.",
                pipe="Figure 3: leakage-free protocol (run_level).",
                picp="Figure 4: median PICP per dataset against the 0.90 target.",
                wis="Figure 5: WIS ratio neutro / group conformal (< 1 = better), with the % of cells won.",
                rmse="Figure 6: median RMSE gain, scalar calibration and neutrosophic GA.",
                rate="Figure 7: median PICP of the neutrosophic GA by missingness rate.",
            ),
            s8="8. Discussion and limitations",
            disc=[
                ("Life Style:", f"this is where the GA helps most: median RMSE gain {v['ls_gain']} (scalar: "
                 f"{v['ls_scal']}), {v['ls_win']} of cells won, Holm p {v['ls_p']}, PICP {v['ls_picp']}. The "
                 "cal_balance and expected_burn columns, which leaked the target, are removed."),
                ("Under-coverage:", f"on {v['under']}, coverage stays below 0.88. Conformal intervals keep a "
                 "coverage guarantee that the GA lacks; this must be stated clearly."),
                ("Point vs interval:", "shifting the centre of an already low-bias estimator does not reduce error. "
                 "The GA should not be presented as a general RMSE-improvement method."),
                ("Reproducibility:", f"{v['n_seeds']} seeds per configuration, paired Wilcoxon tests with Holm "
                 "correction and Friedman tests; scripts in scripts/experiments/."),
            ],
            s9="9. Conclusion",
            concl=("With the Winkler term, the neutrosophic GA yields narrower and better-scored uncertainty intervals "
                   "than the conformal baselines, with coverage close to target on most datasets. The paper should "
                   "lead with this uncertainty contribution, report the residual under-coverage, and leave point "
                   "correction to scalar calibration."),
        )

    raise ValueError(f"Only English reports are generated (got lang={lang!r})")


# ─────────────────────────────────────────────
#  4.  DOCUMENT BUILDING
# ─────────────────────────────────────────────

def add_table(doc, rows, rtl=False, widths=None):
    if rtl:
        rows = [r[::-1] for r in rows]
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    for i, r in enumerate(rows):
        for j, val in enumerate(r):
            cell = t.cell(i, j)
            cell.text = str(val)
            if rtl:
                for p in cell.paragraphs:
                    set_rtl(p)
            if widths:
                cell.width = widths[::-1][j] if rtl else widths[j]
    format_table(t)
    doc.add_paragraph()


def add_header_l(doc, title, subtitle, meta, date_text, rtl=False):
    """add_header with a custom meta line (the original always writes it in English)."""
    add_header(doc, title, subtitle, date_text=date_text, is_rtl=rtl)
    doc.paragraphs[-2].runs[0].text = f"{meta} • {date_text}"


def add_numbered(doc, items, rtl):
    for k, it in enumerate(items, 1):
        add_body_p(doc, it, is_rtl=rtl, bold_prefix=f"{k}. ", space_after=2)


def build_content(doc, lang, S, figs):
    T = text(lang, S)
    rtl = lang == "ar"
    A, B, info = S["A"], S["B"], S["info"]

    add_header_l(doc, T["title"], T["subtitle"], T["meta"], today(lang), rtl)
    add_section_title(doc, T["s1"], is_rtl=rtl)
    add_body_p(doc, T["summary"], is_rtl=rtl)
    for pre, t in T["key"]:
        add_bullet(doc, t, bold_prefix=pre, is_rtl=rtl)
    doc.add_paragraph()
    add_callout(doc, T["callout"], title=T["callout_t"], is_rtl=rtl)

    add_section_title(doc, T["s2"], is_rtl=rtl)
    add_numbered(doc, T["steps"], rtl)

    add_section_title(doc, T["s3"], is_rtl=rtl)
    add_table(doc, T["ga_rows"], rtl, widths=[Inches(1.4), Inches(2.5), Inches(2.6)])
    add_body_p(doc, T["ga_text"], is_rtl=rtl)

    add_section_title(doc, T["s4"], is_rtl=rtl)
    rows = [T["ds_head"]] + [[SHORT[n], f"{info[n]['n_rows']:,}".replace(",", " "), info[n]["n_bits"],
                              info[n]["target"], info[n]["fmax"]] for n in ORDER]
    add_table(doc, rows, rtl)

    add_section_title(doc, T["s5"], is_rtl=rtl)
    rows = [T["a_head"]] + [[SHORT[n], num(A.loc[n, "r2_reg"], lang), A.loc[n, "best"],
                             pct(A.loc[n, "d_scalar_med"], lang, 2), pct(A.loc[n, "d_neutro_med"], lang, 2),
                             pct(100 * A.loc[n, "win_neutro"], lang, 0, False), pval(A.loc[n, "p_neutro_holm"], lang)]
                            for n in ORDER]
    add_table(doc, rows, rtl)
    add_body_p(doc, T["a_text"], is_rtl=rtl)

    add_section_title(doc, T["s6"], is_rtl=rtl)
    rows = [T["b_head"]] + [[SHORT[n], num(B.loc[n, "picp_neutro"], lang, 3), num(B.loc[n, "picp_conf"], lang, 3),
                             num(B.loc[n, "picp_confg"], lang, 3), num(B.loc[n, "wis_neutro"], lang, 3),
                             num(B.loc[n, "wis_confg"], lang, 3),
                             pct(100 * B.loc[n, "wis_win_neutro_vs_confg"], lang, 0, False),
                             pval(B.loc[n, "p_wis_holm"], lang)] for n in ORDER]
    add_table(doc, rows, rtl)
    add_body_p(doc, T["b_text"], is_rtl=rtl)

    add_section_title(doc, T["s7"], is_rtl=rtl)
    c = T["caps"]
    for path, cap, w in [(METHOD_FIGS / "fig1_ga_fs.png", c["fs"], 6.0), (METHOD_FIGS / "fig2_ga_neutro.png", c["gn"], 6.0),
                         (METHOD_FIGS / "fig3_pipeline.png", c["pipe"], 6.0), (figs["picp"], c["picp"], 6.0),
                         (figs["wis"], c["wis"], 6.0), (figs["rmse"], c["rmse"], 6.0), (figs["rate"], c["rate"], 6.0)]:
        add_image_if_exists(doc, str(path), cap, width=Inches(w), is_rtl=rtl)

    add_section_title(doc, T["s8"], is_rtl=rtl)
    for pre, t in T["disc"]:
        add_bullet(doc, t, bold_prefix=pre, is_rtl=rtl)

    add_section_title(doc, T["s9"], is_rtl=rtl)
    add_body_p(doc, T["concl"], is_rtl=rtl)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(RESULTS_DIR / "width_term"))
    args = ap.parse_args()
    results_dir = resolve(args.results)

    S = compute_stats(results_dir)
    figs = make_figures(S)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {}

    doc = docx.Document()
    build_content(doc, "en", S, figs)
    out["en"] = REPORTS_DIR / "RNIS_Synthesis_Report_EN.docx"
    doc.save(out["en"])

    print(f"Source: {results_dir}  ({S['n_runs']} runs)")
    for p in list(out.values()) + list(figs.values()):
        print("  ->", p)


if __name__ == "__main__":
    main()
