#!/usr/bin/env python3
"""
build_reports_winkler.py
========================
Regenere tout le dossier reports/ (FR, EN, AR, dossier trilingue, rapport d'avancement)
a partir de la campagne multi-datasets avec terme de largeur Winkler (results/width_term/).

Contrairement aux anciens generateurs (build_word_reports.py, generate_avancement_docx.py),
aucun chiffre n'est ecrit en dur : tout est lu dans all_runs.csv, tableA.csv et tableB.csv.

Usage :
    python -m rnis.reports.build_reports_winkler [--results results/width_term]
"""

import argparse
import shutil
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
#  1.  STATISTIQUES (lues dans la campagne)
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
    # Datasets ou l'intervalle neutrosophique bat significativement le conforme par groupe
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
#  3.  TEXTES (FR / EN / AR)
# ─────────────────────────────────────────────

def num(v, lang, d=2):
    s = f"{v:.{d}f}"
    return s.replace(".", ",") if lang == "fr" else s


def pct(v, lang, d=1, sign=True):
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return (s.replace(".", ",") if lang == "fr" else s) + " %"


def pval(p, lang="en"):
    return "< " + num(1e-4, lang, 4) if p < 1e-4 else num(p, lang, 3)


def peq(p, lang):
    """'p = 0,005' ou 'p < 0,0001'."""
    return "p " + (pval(p, lang) if p < 1e-4 else "= " + pval(p, lang))


AND = {"fr": " et ", "en": " and ", "ar": " و"}


def names(lst, lang="en"):
    lst = [SHORT[n] for n in lst]
    if not lst:
        return "—"
    return lst[0] if len(lst) == 1 else ", ".join(lst[:-1]) + AND[lang] + lst[-1]


MONTHS = {
    "fr": ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
           "novembre", "décembre"],
    "en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"],
    "ar": ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر",
           "ديسمبر"],
}


def today(lang):
    t = date.today()
    return f"{MONTHS[lang][t.month - 1]} {t.year}"


def text(lang, S):
    """Tous les textes d'un rapport, calcules a partir des statistiques S."""
    A, B, fr, fw = S["A"], S["B"], S["f_rmse"], S["f_wis"]
    ls = A.loc["LifeStyle_noleak"]
    lsb = B.loc["LifeStyle_noleak"]
    n_bits_ls = S["info"]["LifeStyle_noleak"]["n_bits"]
    v = dict(
        n_runs=f"{S['n_runs']:,}".replace(",", " " if lang == "fr" else ","), n_ds=S["n_ds"], n_reg=S["n_reg"],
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

    if lang == "fr":
        return dict(
            title="Système d'Imputation Neutrosophique Robuste (RNIS)",
            subtitle="Rapport de synthèse : GA neutrosophique avec terme de largeur de Winkler — campagne sur "
                     f"{v['n_ds']} datasets",
            meta="Projet RNIS • Rapport scientifique",
            s1="1. Résumé exécutif",
            summary=(f"Cette version du rapport s'appuie sur la campagne avec terme de largeur de Winkler "
                     f"(β = {v['beta']}, λ = 0,2) : {v['n_runs']} exécutions, soit {v['n_ds']} datasets × "
                     f"{v['n_reg']} régresseurs × {len(S['rates'])} taux de valeurs manquantes ({v['rates']}) × "
                     f"{v['n_seeds']} seeds. Toutes les valeurs ci-dessous sont lues dans results/width_term/."),
            key=[
                ("Intervalles :", f"le GA neutrosophique obtient le meilleur score d'intervalle (WIS) : rang moyen "
                 f"{v['rk_w']} contre {v['rk_wc']} (conforme split) et {v['rk_wg']} (conforme par groupe), test de "
                 f"Friedman {v['p_w']}. Il bat le conforme par groupe dans {v['wis_win']} des cellules "
                 f"régresseur × taux, de façon significative (Holm) sur {v['n_wis_sig']} datasets sur {v['n_ds']}."),
                ("Couverture :", f"PICP médiane {v['picp']} pour une cible de 0,90 (conformes : {v['picp_conf']} et "
                 f"{v['picp_confg']}). Les intervalles sont plus étroits, au prix d'une légère sous-couverture sur "
                 f"{v['under_vals']}."),
                ("Précision ponctuelle :", f"la calibration scalaire c_k reste la meilleure (rang moyen {v['rk_s']}, "
                 f"contre {v['rk_n']} pour le GA neutrosophique et {v['rk_r']} pour la régression seule). Le GA "
                 f"améliore significativement le RMSE seulement sur {v['pt_up']} (gain médian {v['ls_gain']}) ; "
                 f"il le dégrade significativement sur {v['pt_down']}."),
                ("Cible finale :", f"l'effet sur la prédiction de la cible en aval est négligeable "
                 f"(|gain médian| ≤ {v['tgt_max']})."),
            ],
            callout_t="Message principal",
            callout=("L'apport du GA neutrosophique est un intervalle d'incertitude plus étroit et mieux noté que les "
                     "intervalles conformes, pas une baisse générale de l'erreur ponctuelle. Pour le point, la "
                     "calibration scalaire par groupe est préférable."),
            s2="2. Traitement : protocole sans fuite de données",
            steps=[
                "Split train/test 75/25 avant toute autre opération.",
                "Masque MCAR sur la variable f_max (la plus corrélée à la cible), appliqué séparément au train et au test.",
                "Validation V : 20 % des lignes observées du train (vraie valeur connue).",
                "Sur le reste du train observé : StandardScaler, GA de sélection de features (GA n°1), puis imputeur "
                "(un des 14 régresseurs).",
                f"Imputation de V puis découpage en K = {v['K']} groupes par quantiles de la valeur imputée x̂.",
                "GA neutrosophique (GA n°2) optimisé sur V ; calibration scalaire c_k et intervalles conformes "
                "calculés sur le même V.",
                "θ* et bornes de groupes figés, appliqués aux seules lignes manquantes du test, puis comparaison à la "
                "vraie valeur.",
            ],
            s3="3. Les deux algorithmes génétiques",
            ga_rows=[
                ["", "GA n°1 : sélection de features", "GA n°2 : neutrosophique"],
                ["Chromosome", "binaire, 1 bit par feature", f"réel dans [0, 1], 3K = {v['nK']} gènes"],
                ["Taille", f"nombre de features (Life Style : {v['n_bits_ls']} bits)", f"{v['nK']} (K = {v['K']})"],
                ["Gène", "1 = feature gardée, 0 = éliminée", "triplet (T, I, F) d'un groupe"],
                ["Fitness", "RMSE Ridge × (1 + 0,01 · proportion)", "RMSE/σ + λ · WIS/σ + η · moy(T² + F²)"],
                ["Opérateurs", "tournoi 3, croisement uniforme 0,7, flip-bit 0,02, élitisme 2",
                 "tournoi 3, croisement uniforme 0,5, mutation gaussienne σ = 0,1, élitisme 1"],
                ["Population / générations", "30 / 20", "30 / 50"],
            ],
            ga_text=(f"Pour une valeur imputée x̂ du groupe k : centre c = x̂ (1 + α T_k − γ F_k), demi-largeur "
                     f"h = β I_k |x̂|, avec α = γ = 0,1 et β = {v['beta']}. Le terme de Winkler "
                     "WIS = (hi − lo) + (2/0,1) · (dépassements hors intervalle) pénalise à la fois la largeur et "
                     "les valeurs non couvertes. Il remplace le terme |PICP − 0,90| de la version précédente, qui "
                     "donnait des intervalles trop larges dès que β augmentait."),
            s4="4. Datasets de la campagne",
            ds_head=["Dataset", "Lignes", "Bits GA n°1", "Cible", "f_max imputée"],
            s5="5. Précision ponctuelle (RMSE d'imputation)",
            a_head=["Dataset", "R² régr.", "Meilleur imputeur", "Gain scalaire", "Gain neutro", "% cellules gagnées",
                    "p Holm"],
            a_text=(f"Gain = baisse médiane du RMSE par rapport à la régression seule, sur les cellules régresseur × "
                    f"taux. Friedman sur les {v['n_ds']} datasets : rangs moyens régression {v['rk_r']}, scalaire "
                    f"{v['rk_s']}, neutro {v['rk_n']} ({v['p_r']}). Sur les {v['nb']} blocs dataset × régresseur : "
                    f"{v['rkb_r']}, {v['rkb_s']} et {v['rkb_n']}."),
            s6="6. Qualité des intervalles (PICP, MPIW, WIS)",
            b_head=["Dataset", "PICP neutro", "PICP conf.", "PICP conf. groupe", "WIS neutro", "WIS conf. groupe",
                    "% WIS gagnés", "p Holm"],
            b_text=(f"Friedman sur le WIS : rangs moyens neutro {v['rk_w']}, conforme {v['rk_wc']}, conforme par "
                    f"groupe {v['rk_wg']} ({v['p_w']}). Sur les {v['nb']} blocs : {v['rkb_w']} pour le neutro "
                    f"contre {v['rkb_wg']} pour le conforme par groupe ({v['p_wb']}). Le GA bat le conforme "
                    f"split dans {v['wis_win_conf']} des cellules."),
            s7="7. Figures",
            caps=dict(
                fs="Figure 1 : GA n°1, sélection de features par chromosome binaire.",
                gn="Figure 2 : GA n°2, chromosome 3K et correction neutrosophique.",
                pipe="Figure 3 : enchaînement du protocole sans fuite (run_level).",
                picp="Figure 4 : PICP médiane par dataset, comparée à la cible 0,90.",
                wis="Figure 5 : rapport de WIS neutro / conforme par groupe (< 1 = mieux), avec le % de cellules gagnées.",
                rmse="Figure 6 : gain médian de RMSE, calibration scalaire et GA neutrosophique.",
                rate="Figure 7 : PICP médiane du GA neutrosophique selon le taux de valeurs manquantes.",
            ),
            s8="8. Discussion et limites",
            disc=[
                ("Life Style :", f"c'est le dataset où le GA apporte le plus : gain médian de RMSE {v['ls_gain']} "
                 f"(scalaire : {v['ls_scal']}), {v['ls_win']} des cellules gagnées, p Holm {v['ls_p']}, "
                 f"PICP {v['ls_picp']}. Les colonnes cal_balance et expected_burn, qui fuyaient la cible, sont "
                 "retirées."),
                ("Sous-couverture :", f"sur {v['under']}, la couverture reste sous 0,88. Les intervalles conformes "
                 "gardent une garantie de couverture que le GA n'a pas : il faut le dire clairement."),
                ("Point vs intervalle :", "déplacer le centre d'un estimateur déjà peu biaisé ne réduit pas l'erreur. "
                 "Le GA ne doit pas être présenté comme une méthode d'amélioration du RMSE en général."),
                ("Reproductibilité :", f"{v['n_seeds']} seeds par configuration, tests de Wilcoxon appariés avec "
                 "correction de Holm et tests de Friedman ; scripts dans scripts/experiments/."),
            ],
            s9="9. Conclusion",
            concl=("Avec le terme de Winkler, le GA neutrosophique produit des intervalles d'incertitude plus étroits "
                   "et mieux notés que les références conformes, avec une couverture proche de la cible sur la "
                   "majorité des datasets. L'article doit mettre en avant cet apport d'incertitude, signaler la "
                   "sous-couverture résiduelle, et laisser à la calibration scalaire le rôle de correction ponctuelle."),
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

    # Arabe
    return dict(
        title="نظام الاستكمال النيوتروسوفيكي المتين (RNIS)",
        subtitle=f"تقرير تركيبي: الخوارزمية الجينية النيوتروسوفيكية مع حدّ عرض وينكلر — حملة على {v['n_ds']} مجموعات بيانات",
        meta="مشروع RNIS • تقرير علمي",
        s1="1. الملخص التنفيذي",
        summary=(f"تعتمد هذه النسخة على الحملة التجريبية مع حدّ عرض وينكلر (β = {v['beta']}، λ = 0.2): "
                 f"{v['n_runs']} تشغيلاً، أي {v['n_ds']} مجموعات بيانات × {v['n_reg']} نموذج انحدار × "
                 f"{len(S['rates'])} نسب فقد ({v['rates']}) × {v['n_seeds']} بذور عشوائية. "
                 "جميع القيم أدناه مقروءة من results/width_term/."),
        key=[
            ("المجالات:", f"تحقق الخوارزمية النيوتروسوفيكية أفضل درجة مجال (WIS): متوسط الرتبة {v['rk_w']} مقابل "
             f"{v['rk_wc']} (المطابق البسيط) و{v['rk_wg']} (المطابق حسب المجموعات)، اختبار فريدمان {v['p_w']}. "
             f"وتتفوق على المطابق حسب المجموعات في {v['wis_win']} من خلايا النموذج × النسبة، بدلالة إحصائية "
             f"(هولم) على {v['n_wis_sig']} من {v['n_ds']} مجموعات."),
            ("التغطية:", f"الوسيط PICP = {v['picp']} لهدف 0.90 (المطابق: {v['picp_conf']} و{v['picp_confg']}). "
             f"المجالات أضيق، مقابل نقص طفيف في التغطية على {v['under_vals']}."),
            ("الدقة النقطية:", f"تبقى المعايرة القياسية c_k الأفضل (متوسط الرتبة {v['rk_s']} مقابل {v['rk_n']} "
             f"للخوارزمية و{v['rk_r']} للانحدار وحده). لا تخفض الخوارزمية RMSE بدلالة إلا على {v['pt_up']} "
             f"(ربح وسيط {v['ls_gain']})، وترفعه بدلالة على {v['pt_down']}."),
            ("الهدف النهائي:", f"الأثر على التنبؤ بالهدف النهائي مهمل (|الربح الوسيط| ≤ {v['tgt_max']})."),
        ],
        callout_t="الرسالة الرئيسية",
        callout=("إسهام الخوارزمية النيوتروسوفيكية هو مجال لايقين أضيق وأفضل تقييماً من المجالات المطابقة، وليس "
                 "خفضاً عاماً للخطأ النقطي. أما للتقدير النقطي فالمعايرة القياسية حسب المجموعات أفضل."),
        s2="2. المعالجة: بروتوكول بلا تسرّب للبيانات",
        steps=[
            "تقسيم تدريب/اختبار 75/25 قبل أي عملية أخرى.",
            "قناع فقد عشوائي (MCAR) على المتغير f_max الأكثر ارتباطاً بالهدف، يُطبَّق منفصلاً على التدريب والاختبار.",
            "مجموعة تحقق V: ‏20% من صفوف التدريب المرصودة (القيمة الحقيقية معروفة).",
            "على باقي التدريب المرصود: StandardScaler، ثم خوارزمية اختيار الميزات (GA 1)، ثم نموذج الاستكمال "
            "(أحد النماذج الأربعة عشر).",
            f"استكمال V ثم تقسيمها إلى K = {v['K']} مجموعات حسب مئينات القيمة المستكملة x̂.",
            "تحسين الخوارزمية النيوتروسوفيكية (GA 2) على V، وحساب المعايرة القياسية c_k والمجالات المطابقة على "
            "نفس V.",
            "تجميد θ* وحدود المجموعات، وتطبيقها على صفوف الاختبار المفقودة فقط، ثم المقارنة بالقيمة الحقيقية.",
        ],
        s3="3. الخوارزميتان الجينيتان",
        ga_rows=[
            ["", "GA 1: اختيار الميزات", "GA 2: النيوتروسوفيكية"],
            ["الكروموسوم", "ثنائي، بت لكل ميزة", f"حقيقي في [0, 1]، ‏3K = {v['nK']} جيناً"],
            ["الطول", f"عدد الميزات (Life Style: ‏{v['n_bits_ls']} بت)", f"{v['nK']} (K = {v['K']})"],
            ["الجين", "1 = ميزة محتفظ بها، 0 = مستبعدة", "ثلاثية (T, I, F) لمجموعة"],
            ["دالة اللياقة", "RMSE Ridge × (1 + 0.01 · النسبة)", "RMSE/σ + λ · WIS/σ + η · mean(T² + F²)"],
            ["العوامل", "مسابقة 3، تهجين منتظم 0.7، قلب البت 0.02، نخبوية 2",
             "مسابقة 3، تهجين منتظم 0.5، طفرة غاوسية σ = 0.1، نخبوية 1"],
            ["الحجم / الأجيال", "30 / 20", "30 / 50"],
        ],
        ga_text=(f"لقيمة مستكملة x̂ في المجموعة k: المركز c = x̂ (1 + α T_k − γ F_k)، ونصف العرض h = β I_k |x̂|، "
                 f"مع α = γ = 0.1 وβ = {v['beta']}. حدّ وينكلر WIS = (hi − lo) + (2/0.1) · (التجاوزات خارج المجال) "
                 "يعاقب العرض والقيم غير المغطاة معاً، ويحل محل الحد |PICP − 0.90| في النسخة السابقة الذي كان "
                 "يعطي مجالات واسعة جداً عند رفع β."),
        s4="4. مجموعات البيانات",
        ds_head=["المجموعة", "الصفوف", "بتات GA 1", "الهدف", "f_max المستكمل"],
        s5="5. الدقة النقطية (RMSE الاستكمال)",
        a_head=["المجموعة", "R² الانحدار", "أفضل نموذج", "ربح قياسي", "ربح نيوترو", "% خلايا رابحة", "p هولم"],
        a_text=(f"الربح = الانخفاض الوسيط لـ RMSE مقارنة بالانحدار وحده على خلايا النموذج × النسبة. فريدمان على "
                f"{v['n_ds']} مجموعات: متوسط الرتب انحدار {v['rk_r']}، قياسي {v['rk_s']}، نيوترو {v['rk_n']} "
                f"({v['p_r']}). على {v['nb']} كتلة مجموعة × نموذج: {v['rkb_r']} و{v['rkb_s']} و{v['rkb_n']}."),
        s6="6. جودة المجالات (PICP، MPIW، WIS)",
        b_head=["المجموعة", "PICP نيوترو", "PICP مطابق", "PICP مطابق/مجموعة", "WIS نيوترو", "WIS مطابق/مجموعة",
                "% WIS رابحة", "p هولم"],
        b_text=(f"فريدمان على WIS: متوسط الرتب نيوترو {v['rk_w']}، مطابق {v['rk_wc']}، مطابق حسب المجموعات "
                f"{v['rk_wg']} ({v['p_w']}). على {v['nb']} كتلة: {v['rkb_w']} للنيوترو مقابل {v['rkb_wg']} "
                f"للمطابق حسب المجموعات ({v['p_wb']}). تتفوق الخوارزمية على المطابق البسيط في "
                f"{v['wis_win_conf']} من الخلايا."),
        s7="7. الأشكال",
        caps=dict(
            fs="الشكل 1: ‏GA 1، اختيار الميزات بكروموسوم ثنائي.",
            gn="الشكل 2: ‏GA 2، كروموسوم 3K والتصحيح النيوتروسوفيكي.",
            pipe="الشكل 3: تسلسل البروتوكول بلا تسرّب (run_level).",
            picp="الشكل 4: الوسيط PICP لكل مجموعة مقارنة بالهدف 0.90.",
            wis="الشكل 5: نسبة WIS نيوترو / مطابق حسب المجموعات (< 1 = أفضل) مع نسبة الخلايا الرابحة.",
            rmse="الشكل 6: الربح الوسيط في RMSE للمعايرة القياسية وللخوارزمية النيوتروسوفيكية.",
            rate="الشكل 7: الوسيط PICP للخوارزمية النيوتروسوفيكية حسب نسبة الفقد.",
        ),
        s8="8. النقاش والحدود",
        disc=[
            ("Life Style:", f"هي المجموعة الأكثر استفادة: ربح وسيط في RMSE ‏{v['ls_gain']} (القياسي: {v['ls_scal']})، "
             f"{v['ls_win']} من الخلايا رابحة، p هولم {v['ls_p']}، PICP ‏{v['ls_picp']}. تم حذف العمودين "
             "cal_balance وexpected_burn لأنهما يسرّبان الهدف."),
            ("نقص التغطية:", f"على {v['under']} تبقى التغطية دون 0.88. تحتفظ المجالات المطابقة بضمان تغطية لا تملكه "
             "الخوارزمية، ويجب ذكر ذلك بوضوح."),
            ("النقطة مقابل المجال:", "إزاحة مركز مقدّر قليل التحيز أصلاً لا تخفض الخطأ، فلا ينبغي تقديم الخوارزمية "
             "كطريقة عامة لتحسين RMSE."),
            ("قابلية التكرار:", f"{v['n_seeds']} بذور لكل إعداد، اختبارات ويلكوكسون المزدوجة مع تصحيح هولم واختبارات "
             "فريدمان؛ السكربتات في scripts/experiments/."),
        ],
        s9="9. الخلاصة",
        concl=("مع حدّ وينكلر، تنتج الخوارزمية النيوتروسوفيكية مجالات لايقين أضيق وأفضل تقييماً من المراجع المطابقة، "
               "بتغطية قريبة من الهدف على أغلب المجموعات. ينبغي أن يُبرز المقال هذا الإسهام في قياس اللايقين، وأن "
               "يذكر نقص التغطية المتبقي، وأن يترك التصحيح النقطي للمعايرة القياسية."),
    )


# ─────────────────────────────────────────────
#  4.  CONSTRUCTION DES DOCUMENTS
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
    """add_header avec une ligne de meta traduite (l'original l'ecrit toujours en anglais)."""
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


def build_avancement(doc, S, figs):
    """Rapport d'avancement (FR) : travaux realises depuis la v1, puis la synthese complete."""
    add_header_l(doc, "Rapport d'avancement — Projet RNIS",
                 "Passage à la v2.3 : protocole sans fuite, références conformes et terme de largeur de Winkler",
                 "Projet RNIS • Rapport d'avancement", today("fr"))
    add_section_title(doc, "Travaux réalisés depuis la version précédente")
    for pre, t in [
        ("Configuration sans fuite (Life Style) :", "retrait des colonnes cal_balance et expected_burn, dérivées de la "
         "cible ; pondérations α, β, γ désormais lues dans config.json."),
        ("Références d'intervalle :", "ajout d'intervalles conformes split et conformes par groupe, calibrés sur le même "
         "ensemble V que le GA, pour une comparaison équitable."),
        ("Extension multi-datasets :", f"{S['n_ds']} datasets (dont Adult) et une étude de sensibilité à β "
         "(0,1 ; 0,25 ; 0,5 ; 1,0). Avec β = 0,1, la couverture s'effondre sur plusieurs datasets ; avec β = 1,0 sans "
         "terme de largeur, les intervalles deviennent trop larges."),
        ("Terme de largeur de Winkler :", "la fitness du GA n°2 remplace |PICP − 0,90| par le score de Winkler "
         "normalisé, qui pénalise largeur et non-couverture."),
        ("Campagne complète :", f"{S['n_runs']:,} exécutions".replace(",", " ") + f" ({S['n_ds']} datasets × {S['n_reg']} régresseurs × "
         f"{len(S['rates'])} taux × {S['n_seeds']} seeds), analysées avec Wilcoxon/Holm et Friedman."),
        ("Figures :", "figures 1 à 3 redessinées à partir du code réellement exécuté (GA-FS, ga_fit, run_level)."),
    ]:
        add_bullet(doc, t, bold_prefix=pre)
    add_section_title(doc, "Points ouverts et prochaines étapes")
    for t in [
        f"Sous-couverture sur {names(S['under'], 'fr')} : tester un β adaptatif par dataset, ou une étape conforme finale "
        "appliquée à l'intervalle neutrosophique.",
        "Recentrer l'article sur l'apport en incertitude (WIS) plutôt que sur le RMSE ponctuel.",
        "Ajouter le temps de calcul à la discussion : Life Style avec MLP domine le coût total de la campagne.",
        "Mettre à jour la Phase 1 et les figures de results/plots/ avec la configuration v2.3 avant soumission.",
    ]:
        add_bullet(doc, t)
    doc.add_page_break()
    build_content(doc, "fr", S, figs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(RESULTS_DIR / "width_term"))
    args = ap.parse_args()
    results_dir = resolve(args.results)

    S = compute_stats(results_dir)
    figs = make_figures(S)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {}

    for lang, name in [("fr", "RNIS_Rapport_Synthese_FR.docx"), ("en", "RNIS_Synthesis_Report_EN.docx"),
                       ("ar", "RNIS_Synthesis_Report_AR.docx")]:
        doc = docx.Document()
        build_content(doc, lang, S, figs)
        out[lang] = REPORTS_DIR / name
        doc.save(out[lang])

    doc = docx.Document()
    add_header(doc, "Robust Neutrosophic Imputation System (RNIS)",
               "Global Multilingual Report • Dossier trilingue (Français, English, العربية)",
               date_text=f"{today('en')} / {today('fr')}")
    add_callout(doc, "Ce dossier réunit les trois versions complètes (Français, English, العربية) du rapport de "
                     "synthèse, toutes générées à partir de la campagne avec terme de largeur de Winkler "
                     "(results/width_term/).", title="DOSSIER TRILINGUE • TRILINGUAL DOSSIER")
    for lang in ("fr", "en", "ar"):
        doc.add_page_break()
        build_content(doc, lang, S, figs)
    out["multi"] = REPORTS_DIR / "RNIS_Global_Synthesis_Multilingual_Report.docx"
    doc.save(out["multi"])

    doc = docx.Document()
    build_avancement(doc, S, figs)
    out["av"] = REPORTS_DIR / "RNIS_Rapport_Avancement_Final.docx"
    doc.save(out["av"])
    for alias in ("RNIS_Rapport_Avancement_Complet.docx", "RNIS_Rapport_Avancement.docx"):
        shutil.copyfile(out["av"], REPORTS_DIR / alias)

    print(f"Source : {results_dir}  ({S['n_runs']} runs)")
    for p in list(out.values()) + list(figs.values()):
        print("  ->", p)


if __name__ == "__main__":
    main()
