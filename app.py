from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from actuarial import GEN_MAX, GEN_MIN, age_min, prix, reserve
from dataset import generer_dataset
from ml import entraine_tout, predire_tout, tableau_comparatif

st.set_page_config(
    page_title="ActuarAI | Calculateur actuariel",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Identité visuelle Dashboard FinTech : bleu nuit, turquoise et surfaces claires.
st.markdown("""
<style>
:root { --navy:#101b2d; --teal:#0e8f83; }
.stApp { background:radial-gradient(circle at 85% 0%,rgba(24,182,164,.09),transparent 28%),#f4f7fb; }
/* Couleurs de texte pour le contenu standard uniquement.
   Le bandeau hero conserve volontairement ses propres couleurs claires. */
[data-testid="stMain"] .section-heading,
[data-testid="stMain"] h2:not(.hero h2),
[data-testid="stMain"] h3,
[data-testid="stMain"] h4,
[data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p {
    color: #17263b;
}
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] * {
    color: #64748b !important;
}
[data-testid="stMain"] [data-testid="stExpander"] summary,
[data-testid="stMain"] [data-testid="stExpander"] summary p,
[data-testid="stMain"] [data-testid="stExpander"] svg {
    color: #17263b !important;
    fill: #17263b !important;
}
[data-testid="stMain"] [data-testid="stSlider"] label {
    color: #334155 !important;
}

[data-testid="stHeader"] { background:rgba(244,247,251,.9); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#101b2d,#1b3852); }
[data-testid="stSidebar"] * { color:#eef5fb; }
[data-testid="stSidebar"] [data-baseweb="input"], [data-testid="stSidebar"] [data-baseweb="select"]>div { background:#22344b; border-color:#40536a; }
[data-testid="stSidebar"] input { color:white!important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#d3deea; }
.hero { padding:1.7rem 2rem; border-radius:22px; background:linear-gradient(120deg,#101b2d 0%,#1b3852 72%,#176c70 100%); color:white; margin:.25rem 0 1.7rem; box-shadow:0 14px 35px rgba(16,27,45,.15); }
.hero-kicker { color:#8de5d9; font-size:.78rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; margin-bottom:.45rem; }
.hero h1 { color:white; font-size:2.5rem; line-height:1.1; margin:0 0 .45rem; font-weight:800; }
.hero p { color:#dce8f1; font-size:1rem; margin:0; max-width:850px; }
.eyebrow { color:#0e8f83; font-size:.75rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; margin-bottom:.2rem; }
.section-heading { color:#14243a; font-size:1.45rem; font-weight:750; margin:0 0 .25rem; }
.section-caption { color:#64748b; margin:0 0 1rem; font-size:.94rem; }
[data-testid="stMetric"] { background:white; border:1px solid #e5eaf1; border-radius:16px; padding:1rem 1.2rem; box-shadow:0 5px 18px rgba(24,39,58,.045); }
[data-testid="stMetricLabel"] { color:#64748b; font-weight:600; }
[data-testid="stMetricValue"] { color:#14243a; font-weight:750; }
div.stButton>button,div.stDownloadButton>button { border-radius:10px; font-weight:650; min-height:2.7rem; }
div.stButton>button[kind="primary"] { background:#0e8f83; border:1px solid #0e8f83; color:white; }
div.stButton>button[kind="primary"]:hover { background:#08776f; border-color:#08776f; color:white; }
div.stDownloadButton>button { border:1px solid #b9d8d5; color:#08776f; background:#effaf8; }
[data-testid="stExpander"], [data-testid="stDataFrame"] { background:white; border:1px solid #e5eaf1; border-radius:13px; overflow:hidden; }
[data-testid="stAlert"] { border-radius:12px; }
.footer { color:#8290a2; font-size:.8rem; text-align:center; padding:1.5rem 0 .5rem; }
@media(max-width:700px){.hero{padding:1.25rem}.hero h1{font-size:1.9rem}}

/* Le bandeau d'accueil doit toujours afficher du texte clair sur fond sombre. */
[data-testid="stMain"] .hero,
[data-testid="stMain"] .hero * {
    color: #ffffff !important;
}
[data-testid="stMain"] .hero .hero-kicker {
    color: #8de5d9 !important;
}
[data-testid="stMain"] .hero p {
    color: #dce8f1 !important;
}

/* Alertes Streamlit (st.info, st.success, etc.) : fond clair + texte contrasté.
   Les règles ciblent uniquement les encadrés d'alerte, pas le bandeau hero. */
[data-testid="stMain"] [data-testid="stAlert"],
[data-testid="stMain"] [data-testid="stAlert"] > div,
[data-testid="stMain"] [data-testid="stAlert"] [data-testid="stAlertContent"] {
    background: #eaf7f5 !important;
    background-color: #eaf7f5 !important;
    border: 1px solid #bfe7df !important;
    border-radius: 14px !important;
}
[data-testid="stMain"] [data-testid="stAlert"] *,
[data-testid="stMain"] [data-testid="stAlert"] p,
[data-testid="stMain"] [data-testid="stAlert"] span,
[data-testid="stMain"] [data-testid="stAlert"] div {
    color: #173b3a !important;
    -webkit-text-fill-color: #173b3a !important;
    opacity: 1 !important;
}
[data-testid="stMain"] [data-testid="stAlert"] svg {
    fill: #0e8f83 !important;
    color: #0e8f83 !important;
}

/* Protection explicite du texte du bandeau d'accueil. */
[data-testid="stMain"] .hero,
[data-testid="stMain"] .hero * {
    color: #ffffff !important;
}
[data-testid="stMain"] .hero .hero-kicker {
    color: #8de5d9 !important;
}
[data-testid="stMain"] .hero p {
    color: #dce8f1 !important;
}


/* Règle générale de contraste : fond clair -> texte foncé.
   Le bandeau .hero est l'exception sombre et garde son texte clair. */
[data-testid="stMain"] {
    color: #17263b !important;
}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stMain"] label,
[data-testid="stMain"] summary {
    color: #17263b !important;
    -webkit-text-fill-color: #17263b !important;
}
[data-testid="stMain"] .hero,
[data-testid="stMain"] .hero * {
    -webkit-text-fill-color: #ffffff !important;
}
[data-testid="stMain"] .hero .hero-kicker {
    -webkit-text-fill-color: #8de5d9 !important;
}
[data-testid="stMain"] .hero p {
    -webkit-text-fill-color: #dce8f1 !important;
}
</style>
<div class="hero">
  <div class="hero-kicker">Actuarial intelligence</div>
  <h1>ActuarAI</h1>
  <p>Calculateur de rentes viagères temporaires et différées. Calculez les primes et les réserves à partir de la table générationnelle TGF05, puis préparez vos données pour le Machine Learning.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Entraînement ML : on réutilise le module ml.py du projet
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def entrainer_modeles(df_entrainement: pd.DataFrame):
    """Entraîne et compare les modèles définis dans ml.py pour les 4 cibles."""
    return entraine_tout(df_entrainement)


# ---------------------------------------------------------------------
# Paramètres du contrat et taille N
# ---------------------------------------------------------------------
st.sidebar.markdown("## Paramètres du contrat")
st.sidebar.caption("Renseignez les caractéristiques de la rente.")

x = int(st.sidebar.number_input(
    "Âge à la souscription (x)",
    min_value=0, max_value=120, value=40, step=1,
    help="Âge entier compris entre 0 et 120 ans. Le couple âge/génération doit exister dans TGF05.",
))
mp = int(st.sidebar.number_input(
    "Durée du différé (m')", min_value=0, max_value=120, value=5, step=1
))
m = int(st.sidebar.number_input(
    "Nombre de primes (m)", min_value=1, max_value=120, value=2, step=1,
    help="Nombre de versements de prime au début de chaque année.",
))
n = int(st.sidebar.number_input(
    "Nombre d'annuités (n)", min_value=1, max_value=120, value=20, step=1
))
i_percent = st.sidebar.number_input(
    "Taux technique (i, en %)",
    min_value=0.0, max_value=100.0, value=1.5, step=0.25, format="%.2f",
)
i = i_percent / 100
A = st.sidebar.number_input(
    "Montant annuel de la rente (A, en €)",
    min_value=0.01, max_value=1_000_000_000.0,
    value=1000.0, step=100.0, format="%.2f",
)

generation_min = max(GEN_MIN, 1996 - x)
generation_default = min(GEN_MAX, max(generation_min, 1986))
generation = int(st.sidebar.number_input(
    "Année de naissance (génération)",
    min_value=generation_min, max_value=GEN_MAX,
    value=generation_default, step=1,
    help=f"Pour l'âge {x}, les générations valides vont de {generation_min} à {GEN_MAX}.",
))

st.sidebar.divider()
st.sidebar.markdown("## Dataset Machine Learning")
N = st.sidebar.slider("Taille du dataset (N)", min_value=1, max_value=200, value=100)
st.sidebar.caption("L'entraînement des modèles nécessite au moins 20 observations.")

# Évite d'afficher des prédictions issues d'un ancien entraînement si N change.
if st.session_state.get("n_ml_actuarai") not in (None, N):
    st.session_state.pop("resultats_ml_actuarai", None)
    st.session_state.pop("n_ml_actuarai", None)


# ---------------------------------------------------------------------
# 1. Calcul actuariel
# ---------------------------------------------------------------------
st.markdown('<div class="eyebrow">01 / Calcul actuariel</div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">Résultats actuariels</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-caption">Synthèse des primes et des réserves pour les paramètres sélectionnés.</div>',
    unsafe_allow_html=True,
)

calcul_actuariel_valide = False
resultat_actuariel = None
date_eval = 0

if x < age_min(generation):
    st.error(
        f"Âge et génération incompatibles avec la table TGF05 : pour la génération "
        f"{generation}, l'âge doit être au moins {age_min(generation)}."
    )
else:
    try:
        resultat_actuariel = prix(x, m, n, i, A, mp, generation)
        calcul_actuariel_valide = True

        col1, col2 = st.columns(2)
        col1.metric("Prime unique actuarielle", f"{resultat_actuariel.prime_unique:,.2f} €")
        col2.metric("Prime annuelle actuarielle", f"{resultat_actuariel.prime_annuelle:,.2f} €")

        st.markdown("#### Évaluation des réserves")
        date_eval = st.slider(
            "Date d'évaluation (t, en années)",
            min_value=0, max_value=mp + n, value=0,
            key="date_evaluation",
            help="Déplacez le curseur pour observer les réserves à différentes dates du contrat.",
        )
        reserve_annuelle = reserve(x, m, n, i, A, mp, generation, date_eval, "annuelle")
        reserve_unique = reserve(x, m, n, i, A, mp, generation, date_eval, "unique")

        r1, r2 = st.columns(2)
        r1.metric("Réserve — primes annuelles", f"{reserve_annuelle:,.2f} €")
        r2.metric("Réserve — prime unique", f"{reserve_unique:,.2f} €")

        with st.expander("Explorer l'évolution des réserves"):
            dates = list(range(mp + n + 1))
            df_reserves = pd.DataFrame({
                "Année t": dates,
                "Réserve — primes annuelles (€)": [
                    reserve(x, m, n, i, A, mp, generation, k, "annuelle") for k in dates
                ],
                "Réserve — prime unique (€)": [
                    reserve(x, m, n, i, A, mp, generation, k, "unique") for k in dates
                ],
            })
            st.line_chart(df_reserves.set_index("Année t"), height=320)
            st.dataframe(df_reserves, width="stretch", hide_index=True)

        with st.expander("Consulter les paramètres du contrat"):
            df_parametres = pd.DataFrame({
                "Paramètre": ["Âge (x)", "Nombre de primes (m)", "Annuités (n)",
                              "Taux technique (i)", "Rente annuelle (A)",
                              "Différé (m')", "Génération", "Date d'évaluation (t)"],
                "Valeur": [str(x), str(m), str(n), f"{i_percent:.2f} %",
                           f"{A:,.2f} €", str(mp), str(generation), str(date_eval)],
            })
            st.dataframe(df_parametres, width="stretch", hide_index=True)

    except (ValueError, KeyError, ZeroDivisionError) as exc:
        st.error(f"Impossible d'effectuer le calcul actuariel : {exc}")



# ---------------------------------------------------------------------
# 2. Génération du dataset
# ---------------------------------------------------------------------
st.divider()
st.markdown('<div class="eyebrow">02 / Préparation des données</div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">Génération du dataset</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-caption">Créez un jeu de données destiné à l’entraînement et à l’évaluation des modèles ML.</div>',
    unsafe_allow_html=True,
)
st.info(
    "Le dataset est généré à partir des valeurs discrètes prévues dans le cahier des charges. "
    "Il est indépendant des paramètres personnalisés utilisés pour le calcul actuariel."
)

g1, g2 = st.columns([1, 2])
g1.metric("Taille sélectionnée", f"{N} contrats")
g2.markdown(
    "**À savoir**  \nLe dataset contient les paramètres des contrats, les primes "
    "et les réserves calculées pour chaque observation."
)

if st.button("Générer le dataset", type="primary"):
    try:
        with st.spinner("Génération du dataset en cours..."):
            df_genere = generer_dataset(N)
        st.session_state["dataset_actuarai"] = df_genere
        # Un nouveau dataset invalide les anciens résultats ML.
        st.session_state.pop("resultats_ml_actuarai", None)
        st.success(f"Dataset généré : {len(df_genere)} lignes et {len(df_genere.columns)} colonnes.")
    except Exception as exc:
        st.error(f"Erreur pendant la génération du dataset : {exc}")

if "dataset_actuarai" in st.session_state:
    df_affiche = st.session_state["dataset_actuarai"]
    st.markdown("#### Aperçu des données")
    st.dataframe(df_affiche, width="stretch", hide_index=True)
    csv_data = df_affiche.to_csv(index=False, sep=";").encode("utf-8-sig")
    st.download_button(
        "Télécharger le dataset (CSV)",
        data=csv_data,
        file_name="dataset_actuarai.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------
# 3. Entraînement, prédictions et comparaison ML
# ---------------------------------------------------------------------
st.divider()
st.markdown('<div class="eyebrow">03 / Intelligence artificielle</div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">Estimations Machine Learning</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-caption">Comparaison des modèles ML et de leurs estimations avec les calculs actuariels.</div>',
    unsafe_allow_html=True,
)
st.info(
    "Les modèles et leurs critères de sélection proviennent de ml.py. "
    "Pour chaque grandeur (prime ou réserve), le modèle retenu est celui qui obtient "
    "la meilleure RMSE en validation croisée."
)

if N < 20:
    st.warning("Choisissez N ≥ 20 pour entraîner et évaluer les modèles de Machine Learning.")
else:
    if st.button("Entraîner et comparer les modèles ML", type="primary"):
        try:
            if "dataset_actuarai" not in st.session_state or len(st.session_state["dataset_actuarai"]) != N:
                with st.spinner("Génération du dataset pour l'entraînement..."):
                    st.session_state["dataset_actuarai"] = generer_dataset(N, seed=42)

            df_ml = st.session_state["dataset_actuarai"]
            with st.spinner(
                "Entraînement et comparaison des modèles pour les quatre cibles. "
                "Cette opération peut prendre quelques minutes..."
            ):
                resultats_ml = entrainer_modeles(df_ml)

            st.session_state["resultats_ml_actuarai"] = resultats_ml
            st.session_state["n_ml_actuarai"] = len(df_ml)
            st.success("Les modèles ML ont été entraînés et comparés.")

        except Exception as exc:
            st.error(f"Erreur pendant l'entraînement des modèles ML : {exc}")

if "resultats_ml_actuarai" in st.session_state:
    resultats_ml = st.session_state["resultats_ml_actuarai"]

    if calcul_actuariel_valide:
        params_prediction = {
            "x": x,
            "m": m,
            "n": n,
            "i": i,
            "A": A,
            "mp": mp,
            "generation": generation,
            "t": date_eval,
        }

        try:
            predictions_ml = predire_tout(resultats_ml, params_prediction)

            st.markdown("#### Comparaison des prix et des réserves")
            comparaison = pd.DataFrame({
                "Indicateur": [
                    "Prime unique",
                    "Prime annuelle",
                    "Réserve — primes annuelles",
                    "Réserve — prime unique",
                ],
                "Actuariel (€)": [
                    resultat_actuariel.prime_unique,
                    resultat_actuariel.prime_annuelle,
                    reserve(x, m, n, i, A, mp, generation, date_eval, "annuelle"),
                    reserve(x, m, n, i, A, mp, generation, date_eval, "unique"),
                ],
                "Estimation ML (€)": [
                    predictions_ml["prime_unique"],
                    predictions_ml["prime_annuelle"],
                    predictions_ml["reserve_annuelle"],
                    predictions_ml["reserve_unique"],
                ],
                "Modèle retenu": [
                    resultats_ml["prime_unique"].meilleur,
                    resultats_ml["prime_annuelle"].meilleur,
                    resultats_ml["reserve_annuelle"].meilleur,
                    resultats_ml["reserve_unique"].meilleur,
                ],
            })
            comparaison["Écart absolu (€)"] = (
                comparaison["Estimation ML (€)"] - comparaison["Actuariel (€)"]
            ).abs()

            st.dataframe(
                comparaison.style.format({
                    "Actuariel (€)": "{:,.2f}",
                    "Estimation ML (€)": "{:,.2f}",
                    "Écart absolu (€)": "{:,.2f}",
                }),
                width="stretch",
                hide_index=True,
            )

        except (ValueError, KeyError, ZeroDivisionError) as exc:
            st.error(f"Comparaison impossible : {exc}")
    else:
        st.warning(
            "Les modèles sont entraînés, mais les prédictions du contrat ne sont pas affichées "
            "tant que les paramètres actuariels ne sont pas valides."
        )

    st.markdown("#### Scores de chaque modèle ML")
    df_scores = tableau_comparatif(resultats_ml).copy()
    colonnes_hyperparametres = [
        colonne for colonne in df_scores.columns
        if "hyperparam" in str(colonne).lower()
    ]
    if colonnes_hyperparametres:
        df_scores = df_scores.drop(columns=colonnes_hyperparametres)
    df_scores = df_scores.rename(columns={
        "cible": "Cible",
        "modele": "Modèle",
        "retenu": "Modèle retenu",
        "cv_rmse": "RMSE CV (€)",
        "cv_r2": "R² CV",
        "test_rmse": "RMSE test (€)",
        "test_mae": "MAE test (€)",
        "test_r2": "R² test",
    })
    st.dataframe(
        df_scores.style.format({
            "RMSE CV (€)": "{:,.2f}",
            "R² CV": "{:.3f}",
            "RMSE test (€)": "{:,.2f}",
            "MAE test (€)": "{:,.2f}",
            "R² test": "{:.3f}",
        }),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Les scores de test sont calculés sur une partie des données non utilisée "
        "pour l'ajustement du modèle (20 %). La RMSE de validation croisée sert "
        "à sélectionner le modèle retenu pour chaque cible. Un R² négatif indique "
        "que le modèle fait moins bien, sur l'échantillon considéré, qu'une prédiction "
        "constante égale à la moyenne."
    )

    with st.expander("Voir les paramètres du contrat"):
        st.markdown("**Paramètres du contrat utilisés pour la prédiction**")
        st.dataframe(
            pd.DataFrame({
                "Paramètre": ["x", "m", "n", "i", "A", "m'", "Génération", "t"],
                "Valeur": [
                    x, m, n, f"{i_percent:.2f} %", f"{A:,.2f} €",
                    mp, generation, date_eval,
                ],
            }),
            width="stretch",
            hide_index=True,
        )

st.markdown(
    '<div class="footer">ActuarAI · Calcul actuariel et Machine Learning · Comparaison multi-modèles</div>',
    unsafe_allow_html=True,
)