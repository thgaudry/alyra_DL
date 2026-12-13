"""
Application Streamlit : prévision à 48 h du taux de CO2 et du prix spot avec le GRU déployé.

Installation (une fois) :   pip install streamlit
Lancement :                 streamlit run app_gru.py
→ la page s'ouvre dans le navigateur (http://localhost:8501).

Prérequis, à côté de ce fichier : preparation_donnees.py, deploiement_gru.py, data_ref/,
et modele_deploye/ (model_gru.keras + parametres.json) enregistré depuis le notebook.
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from deploiement_gru import FUSEAU, bornes_prevision, charger_modele, predire_48h, tracer_48h  # noqa: E402

st.set_page_config(page_title="Prévision CO₂ et prix — 48 h", page_icon="⚡", layout="wide")


# ---------------------------------------------------------------- chargements (mis en cache)
@st.cache_resource(show_spinner="Chargement du modèle…")
def modele():
    return charger_modele("modele_deploye")


@st.cache_data(show_spinner=False)
def bornes(_P):
    return bornes_prevision(_P, "data_ref")


@st.cache_data(show_spinner="Calcul de la prévision…")
def prevision(t0_texte: str, poids_co2: float):
    model, P = modele()
    return predire_48h(model, P, t0_texte, "data_ref", poids_co2)


# ---------------------------------------------------------------- page
st.title("⚡ Prévision à 48 h — taux de CO₂ et prix spot")
st.caption("Modèle GRU · France · signal commun aux bâtiments de Lyon, Paris et Nantes")

try:
    model, P = modele()
except (OSError, ValueError) as e:
    st.error(f"Modèle introuvable dans « modele_deploye » : enregistrez-le depuis le notebook.\n\n{e}")
    st.stop()

debut, fin = bornes(P)

with st.sidebar:
    st.header("Paramètres")
    date = st.date_input("Date d'émission", value=fin.date(), min_value=debut.date(), max_value=fin.date(),
                         format="DD/MM/YYYY")
    heures_dispo = list(range(24))
    heure = st.selectbox("Heure d'émission", heures_dispo, index=9, format_func=lambda h: f"{h:02d}:00")
    poids = st.slider("Priorité des créneaux favorables", 0.0, 1.0, 0.5, 0.1,
                      help="0 = prix seul · 1 = CO₂ seul")
    st.caption(f"{'Prix' if poids < 0.5 else 'CO₂' if poids > 0.5 else 'Équilibré'} "
               f"(CO₂ {poids:.0%} · prix {1 - poids:.0%})")
    st.divider()
    st.caption(f"Données disponibles : du {debut:%d/%m/%Y %Hh} au {fin:%d/%m/%Y %Hh}")
    if st.button("Dernière heure disponible"):
        date, heure = fin.date(), fin.hour

t0 = pd.Timestamp(date).replace(hour=heure).tz_localize(FUSEAU)
if not debut <= t0 <= fin:
    st.warning(f"Pas assez de données pour une prévision émise le {t0:%d/%m/%Y à %H:%M}. "
               f"Choisissez une heure entre le {debut:%d/%m/%Y %Hh} et le {fin:%d/%m/%Y %Hh}.")
    st.stop()

try:
    res = prevision(t0.strftime("%Y-%m-%d %H:%M"), poids)
except ValueError as e:
    st.error(str(e))
    st.stop()

# ---------------------------------------------------------------- indicateurs
st.subheader(f"Prévision émise le {t0:%d/%m/%Y à %H:%M}")
reel_connu = res["co2_reel"].notna().all() and res["prix_reel"].notna().all()
inc = ~res["prix_publie"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("CO₂ moyen prévu", f"{res['co2_prevu_g_kwh'].mean():.1f} g/kWh",
          help=f"min {res['co2_prevu_g_kwh'].min():.0f} · max {res['co2_prevu_g_kwh'].max():.0f}")
c2.metric("Prix moyen prévu", f"{res['prix_prevu_eur_mwh'].mean():.1f} €/MWh",
          help=f"{int(res['prix_publie'].sum())} heures déjà publiées sur 48")
c3.metric("Créneaux favorables", f"{int(res['creneau_favorable'].sum())} h",
          help="25 % des heures les mieux notées (CO₂ et prix bas)")
if reel_connu:
    c4.metric("Erreur moyenne (réel connu)",
              f"{np.abs(res['co2_prevu_g_kwh'] - res['co2_reel']).mean():.1f} g/kWh",
              f"prix {np.abs(res['prix_prevu_eur_mwh'] - res['prix_reel'])[inc].mean():.1f} €/MWh",
              delta_color="off")
else:
    c4.metric("Réel", "pas encore connu")

# ---------------------------------------------------------------- graphique
st.pyplot(tracer_48h(res, afficher=False, retourner=True))

# ---------------------------------------------------------------- tableaux
gauche, droite = st.columns([1, 2])
with gauche:
    st.markdown("**🟢 Créneaux favorables**")
    fav = res.loc[res["creneau_favorable"], ["heure", "co2_prevu_g_kwh", "prix_prevu_eur_mwh"]].copy()
    fav["heure"] = fav["heure"].dt.strftime("%a %d/%m %Hh")
    st.dataframe(fav.rename(columns={"heure": "Heure", "co2_prevu_g_kwh": "CO₂ (g/kWh)",
                                     "prix_prevu_eur_mwh": "Prix (€/MWh)"}),
                 hide_index=True)
with droite:
    st.markdown("**Détail des 48 heures**")
    tab = res.copy()
    tab["heure"] = tab["heure"].dt.strftime("%d/%m %Hh")
    tab["prix_publie"] = np.where(tab["prix_publie"], "publié", "prévu")
    tab["creneau_favorable"] = np.where(tab["creneau_favorable"], "✔", "")
    tab = tab.rename(columns={"heure": "Heure", "co2_prevu_g_kwh": "CO₂ prévu", "prix_prevu_eur_mwh": "Prix prévu",
                              "prix_publie": "Prix", "creneau_favorable": "Favorable",
                              "co2_reel": "CO₂ réel", "prix_reel": "Prix réel"})
    if not reel_connu:
        tab = tab.drop(columns=["CO₂ réel", "Prix réel"])
    st.dataframe(tab, hide_index=True, height=360)

export = res.copy()
export["heure"] = export["heure"].dt.strftime("%d/%m/%Y %H:%M")
st.download_button("⬇️ Télécharger la prévision (CSV)",
                   export.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                   file_name=f"prevision_{t0:%Y%m%d_%Hh%M}.csv", mime="text/csv")
