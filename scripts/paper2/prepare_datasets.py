"""
Bruts -> CSV numériques data/paper2/<Nom>.csv, puis rapport f_max / fuites.

    python scripts/paper2/prepare_datasets.py                 # tous les datasets téléchargés
    python scripts/paper2/prepare_datasets.py Ames --update-specs

--update-specs écrit f_max, f_max2 et le driver MAR proposés dans la fiche JSON quand son champ
status contient « à confirmer ». Relire le rapport avant de lancer la campagne.
"""
import json
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402
from rnis.paper2.leakage import check  # noqa: E402
from rnis.paper2.prepare import prepare  # noqa: E402
from rnis.paper2.registry import SPEC_DIR, list_specs, load_spec  # noqa: E402


def main(names, update):
    lines = ["# Rapport f_max et fuites (papier 2)", ""]
    report = {}
    for n in names:
        spec = load_spec(n)
        try:
            path, df = prepare(n, spec)
        except FileNotFoundError as e:
            print(f"{n} : fichier brut manquant ({e}) ; lancer download_datasets.py")
            continue
        df = df.drop(columns=[c for c in spec.drop_columns if c in df.columns])
        r = check(df, spec)
        report[n] = r
        print(f"{n}: n={r['n']} p={r['p']} f_max={r['fmax']} ({r['fmax_r']:.3f}) f_max2={r['fmax2']} "
              f"driver MAR={r['mar_driver']} drapeaux={list(r['flags'])}")
        lines += [f"## {n}", f"- n = {r['n']}, p = {r['p']}, R² linéaire de la cible sur toutes les features = {r['r2_all']}",
                  f"- f_max proposée : `{r['fmax']}` (|r| = {r['fmax_r']:.3f}), NA réels {r['fmax_native_na']:.1%}",
                  f"- f_max2 proposée : `{r['fmax2']}` (|r| = {r['fmax2_r']})",
                  f"- driver MAR proposé : `{r['mar_driver']}`",
                  f"- fiche actuelle : masked_features = {spec.masked_features}, drop_columns = {spec.drop_columns}",
                  f"- drapeaux : {r['flags'] or 'aucun'}",
                  f"- top |r| : {r['top']}",
                  f"- NA réels (part des lignes) : {dict(list(r['native_na'].items())[:12]) or 'aucun'}", ""]
        if update and "à confirmer" in spec.status and r["fmax"]:
            p = SPEC_DIR / f"{n}.json"
            d = json.load(open(p, encoding="utf-8"))
            d["masked_features"] = [c for c in (r["fmax"], r["fmax2"]) if c]
            d["mar_driver"] = {c: r["mar_driver"] for c in d["masked_features"]}
            d["status"] = "f_max calculée par prepare_datasets.py : à relire"
            json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            print(f"  fiche {p.name} mise à jour")
    out = REPO / "data" / "paper2" / "fmax_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    json.dump(report, open(out.with_suffix(".json"), "w"), indent=2, default=str)
    print(f"Rapport : {out}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args or list_specs(), "--update-specs" in sys.argv)
