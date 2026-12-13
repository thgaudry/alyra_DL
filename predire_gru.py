"""
Prévision à 48 h (taux de CO2 et prix spot) avec le GRU déployé, depuis une console.

Exemples :
  python predire_gru.py --date "15/06/2026 9h"         prévision émise le 15/06/2026 à 9 h
  python predire_gru.py --date 15/06/2026              sans heure : 9 h
  python predire_gru.py --date maintenant              à partir de la dernière donnée disponible
  python predire_gru.py                                la date est demandée au clavier
  python predire_gru.py --date 15/06/2026 --afficher   ouvre aussi le graphique dans une fenêtre
  python predire_gru.py --periode                      affiche les dates possibles

Résultats dans le dossier « previsions » :
  prevision_AAAAMMJJ_HHhMM.csv   les 48 heures (format Excel français)
  prevision_AAAAMMJJ_HHhMM.png   le graphique

Prérequis, à côté de ce script : preparation_donnees.py, deploiement_gru.py, data_ref/,
et le dossier modele_deploye/ enregistré depuis le notebook (model_gru.keras + parametres.json).
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")      # moins de messages TensorFlow

import numpy as np  # noqa: E402

from deploiement_gru import bornes_prevision, charger_modele, lire_date, predire_48h, tracer_48h  # noqa: E402
from preparation_donnees import DOSSIER_SCRIPT, chemin  # noqa: E402


def demander_date(debut, fin):
    print(f"Dates possibles : du {debut:%d/%m/%Y %Hh} au {fin:%d/%m/%Y %Hh} (heure de Paris).")
    print("Formats : 15/06/2026 · 15/06/2026 9h · 15/06/2026 14:00 (sans heure : 9 h). Entrée vide = quitter.")
    while True:
        saisie = input("Date d'émission de la prévision : ").strip()
        if not saisie:
            sys.exit(0)
        try:
            return lire_date(saisie)
        except (ValueError, TypeError):
            print("  ✗ Date non reconnue, réessayez (ex. 15/06/2026 9h).")


def main():
    p = argparse.ArgumentParser(description="Prévision à 48 h du taux de CO2 et du prix spot (GRU).")
    p.add_argument("--date", help='date d\'émission, ex. "15/06/2026 9h", ou « maintenant »')
    p.add_argument("--modele", default="modele_deploye", help="dossier du modèle enregistré")
    p.add_argument("--donnees", default="data_ref", help="dossier des données sources")
    p.add_argument("--sortie", default="previsions", help="dossier des résultats")
    p.add_argument("--poids-co2", type=float, default=0.5,
                   help="créneaux favorables : 1 = CO2 seul, 0 = prix seul (défaut 0,5)")
    p.add_argument("--afficher", action="store_true", help="ouvre le graphique dans une fenêtre")
    p.add_argument("--periode", action="store_true", help="affiche les dates possibles et s'arrête")
    a = p.parse_args()

    try:
        model, P = charger_modele(a.modele)
    except (OSError, ValueError) as e:
        sys.exit(f"Modèle introuvable dans « {chemin(a.modele)} » : enregistrez-le depuis le notebook.\n{e}")

    debut, fin = bornes_prevision(P, a.donnees)
    if a.periode:
        print(f"Dates possibles : du {debut:%d/%m/%Y %Hh} au {fin:%d/%m/%Y %Hh} (heure de Paris).")
        return

    if a.date is None:
        t0 = demander_date(debut, fin)
    elif a.date.strip().lower() in ("maintenant", "now", "dernier"):
        t0 = fin
    else:
        try:
            t0 = lire_date(a.date)
        except (ValueError, TypeError):
            sys.exit(f"Date non reconnue : « {a.date} » (ex. \"15/06/2026 9h\").")
    if not debut <= t0 <= fin:
        sys.exit(f"Date hors de la période disponible : du {debut:%d/%m/%Y %Hh} au {fin:%d/%m/%Y %Hh}.")

    try:
        res = predire_48h(model, P, t0, a.donnees, a.poids_co2)
    except ValueError as e:
        sys.exit(str(e))

    # --- Affichage console ---
    print(f"\nPrévision à 48 h émise le {t0:%d/%m/%Y à %H:%M} (heure de Paris)")
    print(f"  CO2  : moyenne {res['co2_prevu_g_kwh'].mean():5.1f} g/kWh   "
          f"(min {res['co2_prevu_g_kwh'].min():.0f} à {res.loc[res['co2_prevu_g_kwh'].idxmin(), 'heure']:%d/%m %Hh}, "
          f"max {res['co2_prevu_g_kwh'].max():.0f} à {res.loc[res['co2_prevu_g_kwh'].idxmax(), 'heure']:%d/%m %Hh})")
    print(f"  Prix : moyenne {res['prix_prevu_eur_mwh'].mean():5.1f} €/MWh  "
          f"({int(res['prix_publie'].sum())} heures déjà publiées sur 48)")

    print("\n  Heure          CO2 (g/kWh)   Prix (€/MWh)   ")
    for _, r in res.iterrows():
        marque = "  ← favorable" if r["creneau_favorable"] else ""
        publie = " (publié)" if r["prix_publie"] else ""
        print(f"  {r['heure']:%d/%m %Hh}      {r['co2_prevu_g_kwh']:7.1f}      {r['prix_prevu_eur_mwh']:8.2f}{publie}{marque}")

    if res["co2_reel"].notna().all() and res["prix_reel"].notna().all():
        inc = ~res["prix_publie"]
        print(f"\n  Comparaison au réel : MAE CO2 {np.abs(res['co2_prevu_g_kwh'] - res['co2_reel']).mean():.1f} g/kWh, "
              f"MAE prix {np.abs(res['prix_prevu_eur_mwh'] - res['prix_reel'])[inc].mean():.1f} €/MWh "
              f"(heures non publiées)")

    # --- Fichiers ---
    sortie = a.sortie if os.path.isabs(a.sortie) else os.path.join(DOSSIER_SCRIPT, a.sortie)
    os.makedirs(sortie, exist_ok=True)
    base = os.path.join(sortie, f"prevision_{t0:%Y%m%d_%Hh%M}")
    export = res.copy()
    export["heure"] = export["heure"].dt.strftime("%d/%m/%Y %H:%M")
    export["co2_reel"], export["prix_reel"] = export["co2_reel"].round(1), export["prix_reel"].round(2)
    for c in ["prix_publie", "creneau_favorable"]:
        export[c] = np.where(export[c], "oui", "non")
    export.to_csv(base + ".csv", index=False, sep=";", decimal=",")
    tracer_48h(res, base + ".png", afficher=a.afficher)
    print(f"\n→ {base}.csv\n→ {base}.png")


if __name__ == "__main__":
    main()
