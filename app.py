import io
import csv
import hashlib
import os
import time
import pickle
import warnings
from math import ceil, prod
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from scipy.stats import chi2_contingency, fisher_exact

import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.diagnostic import het_breuschpagan, lilliefors
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.outliers_influence import variance_inflation_factor

from sklearn.base import clone
from sklearn.model_selection import (train_test_split, cross_val_score, GridSearchCV,
                                     RandomizedSearchCV, learning_curve)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import (LinearRegression, Ridge, Lasso, ElasticNet,
                                  LogisticRegression)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              ExtraTreesRegressor, ExtraTreesClassifier,
                              GradientBoostingRegressor, GradientBoostingClassifier,
                              HistGradientBoostingRegressor, HistGradientBoostingClassifier,
                              AdaBoostRegressor, AdaBoostClassifier, IsolationForest)
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error,
                             accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, roc_curve,
                             classification_report, silhouette_score)
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore", category=FutureWarning)

# =====================================================
# CONFIGURATION ET THÈME (modifie les couleurs ici)
# =====================================================
st.set_page_config(page_title="DataLab Pro", page_icon="📊", layout="wide")
# Compteur de graphiques pour éviter les conflits de clés
# On initialise seulement si ce n'est pas déjà fait (pour éviter les réinitialisations
# intempestives lors des changements de page)
if "_n_graph" not in st.session_state:
    st.session_state['_n_graph'] = 0
st.markdown("""
<style>
/* Polices système : évite une requête réseau au chargement */

/* ===== THÈME : change seulement ces lignes ===== */
:root {
    --accent: #35C6B0;
    --accent2: #8BE2D4;
    --fond1: #081B22;
    --fond2: #102A33;
    --panneau: rgba(255,255,255,.04);
    --texte: #F4F6FA;
    --doux: rgba(226,232,240,.82);
    --bordure: rgba(255,255,255,.14);
    --rgb: 53,198,176;
}
/* =============================================== */

html, body { font-family: Inter, "Segoe UI", Arial, sans-serif; }
h1, h2, h3, h4 { font-family: "Space Grotesk", Inter, "Segoe UI", sans-serif; letter-spacing: -.01em; }

.stApp {
    background:
        radial-gradient(900px 500px at 8% -5%, rgba(var(--rgb),.22), transparent 60%),
        radial-gradient(800px 500px at 100% 0%, rgba(100,116,139,.10), transparent 60%),
        linear-gradient(160deg, var(--fond1) 0%, var(--fond2) 100%);
    background-attachment: fixed; color: var(--texte);
}
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1350px; animation: entree .5s ease; }
h1, h2, h3, h4, h5, h6, p, label, li, span { color: var(--texte); }
@keyframes entree { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: none; } }

::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-thumb { background: rgba(var(--rgb),.45); border-radius: 8px; }
::-webkit-scrollbar-track { background: transparent; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102A33, #081B22);
    border-right: 1px solid var(--bordure); backdrop-filter: blur(14px);
}
[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 10px 14px; border-radius: 12px; border: 1px solid transparent;
    transition: all .2s ease; width: 100%; cursor: pointer;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(var(--rgb),.14); border-color: rgba(var(--rgb),.35);
    transform: translateX(4px);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(135deg, rgba(var(--rgb),.28), rgba(139,226,212,.10));
    border-color: rgba(var(--rgb),.6); box-shadow: 0 0 22px rgba(var(--rgb),.25);
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }

input, textarea, [data-baseweb="select"] > div {
    background-color: rgba(255,255,255,.05) !important; color: var(--texte) !important;
    border-radius: 12px !important; border: 1px solid var(--bordure) !important;
    transition: all .2s ease;
}
input:focus, textarea:focus, [data-baseweb="select"] > div:focus-within {
    border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(var(--rgb),.25) !important;
}

.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #08201F;
    border: none; border-radius: 14px; font-weight: 600; padding: .6rem 1.4rem;
    box-shadow: 0 8px 26px rgba(var(--rgb),.38); transition: all .25s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-3px) scale(1.02); filter: brightness(1.12);
    box-shadow: 0 14px 34px rgba(var(--rgb),.32); color: #08201F;
}
.stButton > button:active { transform: translateY(0) scale(.99); }

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #16343D, #102A33);
    border: 1px solid var(--bordure); border-radius: 18px; padding: 18px;
    backdrop-filter: blur(10px); transition: all .25s ease;
}
[data-testid="stMetric"]:hover { transform: translateY(-3px); border-color: rgba(var(--rgb),.55);
    box-shadow: 0 12px 30px rgba(var(--rgb),.2); }
[data-testid="stMetricValue"] { font-family: 'Space Grotesk', Inter, 'Segoe UI', sans-serif; font-weight: 700;
    background: linear-gradient(90deg, #8BE2D4, #35C6B0);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
[data-testid="stMetricLabel"] { color: var(--doux); }

.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--bordure); }
.stTabs [data-baseweb="tab"] { font-weight: 600; border-radius: 12px 12px 0 0; padding: 10px 16px; }
.stTabs [aria-selected="true"] { color: #8BE2D4 !important; background: rgba(var(--rgb),.12); }
.stTabs [data-baseweb="tab-highlight"] { background: linear-gradient(90deg, var(--accent), var(--accent2)); height: 3px; }

[data-testid="stDataFrame"] { border: 1px solid var(--bordure); border-radius: 14px; overflow: hidden; }
[data-testid="stPlotlyChart"] { background: var(--panneau); border: 1px solid var(--bordure);
    border-radius: 18px; padding: 8px; backdrop-filter: blur(8px); }
[data-testid="stExpander"] { border: 1px solid var(--bordure); border-radius: 16px;
    background: var(--panneau); }
[data-testid="stAlert"] { border-radius: 14px; border: 1px solid var(--bordure); }
hr { border-color: var(--bordure); }

.titre-page { font-family: 'Space Grotesk', Inter, 'Segoe UI', sans-serif; font-size: 2.2rem; font-weight: 700;
    background: linear-gradient(90deg, #F9FAFB, #8BE2D4 60%, #35C6B0);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.sous-titre { color: var(--doux); margin-bottom: 24px; }

.hero {
    position: relative; overflow: hidden; border-radius: 28px; padding: 56px 44px; margin-bottom: 30px;
    background: linear-gradient(120deg, #102A33, #16343D 55%, #1B4148);
    background-size: 100% 100%; animation: none;
    box-shadow: 0 28px 80px rgba(0,0,0,.28);
}
.hero::after { content: ""; position: absolute; width: 420px; height: 420px; right: -120px; top: -160px;
    background: radial-gradient(circle, rgba(53,198,176,.24), transparent 65%); border-radius: 50%; }
@keyframes flux { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }
.hero h1 { color: #fff; font-size: 3.4rem; font-weight: 700; margin: 0; }
.hero p { color: rgba(255,255,255,.93); font-size: 1.2rem; margin: 12px 0 18px; max-width: 640px; }
.badge { display: inline-block; padding: 6px 14px; margin: 0 8px 8px 0; border-radius: 999px;
    background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
    color: #fff; font-size: .85rem; font-weight: 600; backdrop-filter: blur(6px); }

.carte-lien { display: block; height: 100%; color: inherit !important; text-decoration: none !important; }
.carte-lien:hover { color: inherit !important; text-decoration: none !important; }
.carte {
    background: linear-gradient(145deg, #16343D, #102A33);
    border: 1px solid var(--bordure); border-radius: 20px; padding: 24px; height: 100%;
    transition: all .3s ease; backdrop-filter: blur(10px);
}
.carte:hover { transform: translateY(-6px); border-color: rgba(var(--rgb),.7);
    box-shadow: 0 16px 44px rgba(var(--rgb),.3); }
.carte h3 { margin: 0 0 8px; font-size: 1.15rem; }
.carte p { margin: 0; color: var(--doux); font-size: .93rem; line-height: 1.5; }

/* Finition premium : hiérarchie, lisibilité et adaptation mobile */
.block-container { padding-left: clamp(1rem, 4vw, 3rem); padding-right: clamp(1rem, 4vw, 3rem); }
[data-testid="stSidebar"] { box-shadow: 18px 0 50px rgba(0,0,0,.18); }
[data-testid="stSidebar"] h2 { font-size: 1.15rem; letter-spacing: -.03em; }
[data-testid="stSidebar"] hr { margin: 1.1rem 0; }
[data-testid="stMetric"] { min-height: 118px; display: flex; flex-direction: column; justify-content: center; }
[data-testid="stMetricLabel"] p { font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; }
[data-testid="stDataFrame"] { box-shadow: 0 14px 36px rgba(0,0,0,.14); }
[data-testid="stPlotlyChart"] { box-shadow: 0 14px 36px rgba(0,0,0,.12); }
.stTabs [data-baseweb="tab"] { transition: color .2s ease, background .2s ease; }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible { outline: 3px solid rgba(53,198,176,.9); outline-offset: 3px; }
.hero { border: 1px solid rgba(53,198,176,.42); }
.carte { min-height: 132px; }
@media (max-width: 760px) {
  .block-container { padding-top: 1.1rem; }
  .hero { border-radius: 20px; padding: 34px 24px; }
  .hero h1 { font-size: clamp(2rem, 10vw, 3rem); }
  .hero p { font-size: 1rem; }
  .titre-page { font-size: 1.8rem; }
  [data-testid="stMetric"] { min-height: 96px; padding: 14px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .01ms !important; animation-iteration-count: 1 !important; scroll-behavior: auto !important; transition-duration: .01ms !important; }
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# OUTILS GÉNÉRAUX
# =====================================================
PALETTE = ["#35C6B0", "#5B9BD5", "#F28C72", "#8CBF88", "#A68BE0", "#E0B866", "#D979A4"]
MAX_CHART_POINTS = 5000
N_JOBS = max(1, min(4, (os.cpu_count() or 2) - 1))


def show(fig):
    # Réduit les séries longues avant sérialisation et affichage Plotly.
    for trace in fig.data:
        if getattr(trace, "type", "") not in ("scatter", "scattergl"):
            continue
        x, y = getattr(trace, "x", None), getattr(trace, "y", None)
        if x is None or y is None or len(x) != len(y) or len(x) <= MAX_CHART_POINTS:
            continue
        idx = np.linspace(0, len(x) - 1, MAX_CHART_POINTS, dtype=int)
        for attr in ("x", "y", "text", "customdata", "ids"):
            values = getattr(trace, attr, None)
            if values is not None and hasattr(values, "__len__") and len(values) == len(x):
                setattr(trace, attr, np.asarray(values)[idx])
        marker = getattr(trace, "marker", None)
        if marker is not None:
            for attr in ("color", "size", "opacity", "symbol"):
                values = getattr(marker, attr, None)
                if isinstance(values, (list, tuple, np.ndarray)) and len(values) == len(x):
                    setattr(marker, attr, np.asarray(values)[idx])
    fig.update_layout(
        template="plotly_dark", colorway=PALETTE,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", color="#F4F6FA"),
        title_font=dict(family="Space Grotesk, Inter, Segoe UI, sans-serif", size=18),
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#16343D", font_size=13),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zerolinecolor="rgba(255,255,255,.12)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zerolinecolor="rgba(255,255,255,.12)")
    st.session_state["_n_graph"] = st.session_state.get("_n_graph", 0) + 1
    st.plotly_chart(fig, key=f"graph_{st.session_state['_n_graph']}")

def entete(titre, sous_titre="", guide=""):
    st.markdown(f'<h1 class="titre-page">{titre}</h1>'
                f'<div class="sous-titre">{sous_titre}</div>', unsafe_allow_html=True)
    if guide:
        st.caption(f"💡 {guide}")


def hyp(h0, h1):
    st.markdown(f"**H0 :** {h0}  \n**H1 :** {h1}")


def afficher_p(p):
    """Formate une p-valeur sans l’arrondir artificiellement à zéro."""
    if not np.isfinite(p):
        return "Non calculable"
    if p < 0.0001:
        return "< 0,0001"
    return f"{p:.4f}".replace(".", ",")


def verdict(p, alpha, sig="", nonsig=""):
    if not np.isfinite(p):
        st.warning("Le test n’a pas produit de résultat interprétable. Vérifiez le nombre de valeurs et leur variabilité.")
    elif p < alpha:
        st.success(f"Résultat statistiquement significatif (p = {p:.4g} < α = {alpha:g}). {sig}")
    else:
        st.info(f"Résultat non significatif (p = {p:.4g} ≥ α = {alpha:g}). {nonsig}")


@st.cache_data(show_spinner=False, max_entries=2)
def types_colonnes(d):
    quanti = d.select_dtypes(include="number").columns.tolist()
    dates = d.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    quali = [c for c in d.columns if c not in quanti and c not in dates]
    return quanti, quali, dates


@st.cache_data(show_spinner=False, max_entries=2)
def lire(contenu, nom, sep, enc, feuille):
    """Charge les formats tabulaires courants et met en cache le résultat."""
    if nom.lower().endswith(".csv"):
        if sep in (None, "Automatique"):
            extrait = contenu[:65536].decode(enc, errors="replace")
            try:
                separateur = csv.Sniffer().sniff(extrait, delimiters=",;\t|").delimiter
                return pd.read_csv(io.BytesIO(contenu), sep=separateur,
                                   encoding=enc, low_memory=False)
            except csv.Error:
                return pd.read_csv(io.BytesIO(contenu), sep=None, engine="python",
                                   encoding=enc)
        return pd.read_csv(io.BytesIO(contenu), sep=sep, encoding=enc, low_memory=False)
    return pd.read_excel(io.BytesIO(contenu), sheet_name=feuille)


@st.cache_data(show_spinner=False, max_entries=2)
def noms_feuilles_excel(contenu):
    return pd.ExcelFile(io.BytesIO(contenu)).sheet_names


@st.cache_data(show_spinner=False, max_entries=2)
def normaliser_donnees(d):
    """Uniformise les en-têtes et remplace les infinis par des valeurs manquantes."""
    if d.empty or d.shape[1] == 0:
        raise ValueError("Le fichier ne contient aucune ligne ou colonne exploitable.")
    d = d.copy()
    noms, utilises = [], set()
    for i, nom in enumerate(d.columns, start=1):
        base = str(nom).strip() or f"Colonne {i}"
        candidat, suffixe = base, 2
        while candidat in utilises:
            candidat = f"{base}_{suffixe}"
            suffixe += 1
        noms.append(candidat)
        utilises.add(candidat)
    d.columns = noms
    numeriques = d.select_dtypes(include="number").columns
    if len(numeriques):
        d[numeriques] = d[numeriques].replace([np.inf, -np.inf], np.nan)
    return d


@st.cache_data(show_spinner=False, max_entries=2)
def csv_bytes(d):
    return d.to_csv(index=False).encode("utf-8-sig")


@st.cache_data(show_spinner=False, max_entries=2)
def excel_bytes(d):
    tampon = io.BytesIO()
    d.to_excel(tampon, index=False)
    return tampon.getvalue()


@st.cache_data(show_spinner=False, max_entries=3)
def standardiser(X):
    return StandardScaler().fit_transform(X)


@st.cache_data(show_spinner=False, max_entries=2)
def kmeans_profiles(X, kmax):
    ks, inertie, silhouette = [], [], []
    for k in range(2, kmax + 1):
        model = KMeans(k, n_init=5, random_state=0).fit(X)
        ks.append(k)
        inertie.append(model.inertia_)
        silhouette.append(silhouette_score(
            X, model.labels_, sample_size=min(1200, len(X)), random_state=0
        ))
    return ks, inertie, silhouette


@st.cache_data(show_spinner=False, max_entries=2)
def gmm_bic_profile(X, kmax):
    return [GaussianMixture(k, random_state=0).fit(X).bic(X)
            for k in range(1, kmax + 1)]

@st.cache_data(show_spinner=False, max_entries=2)
@st.cache_data(show_spinner=False, max_entries=2)
def column_profile(d):
    return pd.DataFrame({
        "Type": d.dtypes.astype(str),
        "Non nuls": d.notna().sum(),
        "Manquants": d.isna().sum(),
        "% manquants": (d.isna().mean() * 100).round(2),
        "Valeurs uniques": d.nunique(),
    })

def quality_summary(d):
    missing = int(d.isna().sum().sum())
    return {
        "manquantes": missing,
        "doublons": int(d.duplicated().sum()),
        "completude": 100 * (1 - d.isna().mean().mean()),
        "memoire_mo": d.memory_usage(deep=True).sum() / 1e6,
    }


@st.cache_data(show_spinner=False, max_entries=3)
def correlation_matrix(d, method="pearson"):
    return d.corr(method=method)


@st.cache_data(show_spinner=False, max_entries=3)
def numeric_summary(d):
    return d.describe().T

def cramer_v(table):
    chi2 = chi2_contingency(table, correction=False)[0]
    k = min(table.shape) - 1
    return np.sqrt(chi2 / (table.values.sum() * k)) if k > 0 else np.nan


def force_cramer(v):
    if not np.isfinite(v):
        return "non calculable"
    return ("négligeable" if v < .1 else "faible" if v < .3 else
            "modérée" if v < .5 else "forte")


def force_cohen(d):
    if not np.isfinite(d):
        return "non calculable"
    d = abs(d)
    return ("négligeable" if d < .2 else "petit" if d < .5 else
            "moyen" if d < .8 else "grand")


def force_corr(r):
    if not np.isfinite(r):
        return "non calculable"
    r = abs(r)
    return "Très faible" if r < .2 else "Faible" if r < .4 else \
           "Modérée" if r < .7 else "Forte" if r < .9 else "Très forte"


def interp_r2(r2):
    if r2 < 0:
        return "❌ Le modèle fait **pire que prédire simplement la moyenne**."
    if r2 < .3:
        return "🔴 **Faible** : le modèle explique moins de 30 % de la variabilité de la cible."
    if r2 < .5:
        return "🟠 **Modéré** : 30 à 50 % de la variabilité est expliquée."
    if r2 < .7:
        return "🟡 **Bon** : 50 à 70 % de la variabilité est expliquée."
    if r2 < .9:
        return "🟢 **Très bon** : 70 à 90 % de la variabilité est expliquée."
    return ("🟢 **Excellent** (> 90 %). Vérifie qu'il n'y a pas de *fuite de données* "
            "(une variable explicative qui contient déjà la réponse).")


def interp_f1(s):
    if s < .6:
        return "🔴 **Faible** : le modèle se trompe souvent."
    if s < .75:
        return "🟠 **Moyen** : performance acceptable mais perfectible."
    if s < .9:
        return "🟢 **Bon** : le modèle classe bien la plupart des cas."
    return ("🟢 **Excellent** (> 90 %). Vérifie qu'il n'y a pas de fuite de données.")


def diagnostic(train, test, tache):
    seuil = .5 if tache == "Régression" else .6
    if train < seuil and test < seuil:
        return "🔻 Sous-apprentissage"
    if train - test > .15:
        return "🔺 Surapprentissage"
    return "✅ Équilibré"


def conseil(diag):
    if diag.startswith("🔺"):
        return ("**Surapprentissage** : le modèle a *appris par cœur* les données "
                "d'entraînement mais généralise mal. Pistes : réduire la complexité "
                "(`max_depth` plus petit, plus de régularisation : `alpha` grand, `C` petit), "
                "supprimer des variables inutiles, obtenir plus de données, "
                "activer l'optimisation des hyperparamètres avec validation croisée.")
    if diag.startswith("🔻"):
        return ("**Sous-apprentissage** : le modèle est trop simple ou les variables "
                "n'expliquent pas assez la cible. Pistes : modèle plus complexe "
                "(Random Forest, Gradient Boosting), ajouter ou transformer des variables, "
                "réduire la régularisation.")
    return ("**Équilibré** : performances d'entraînement et de test proches et correctes. "
            "Le modèle généralise bien.")


# =====================================================
# MODÈLES ET GRILLES D'HYPERPARAMÈTRES
# =====================================================
REG = {
    "Régression linéaire": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(max_iter=10000),
    "ElasticNet": ElasticNet(max_iter=10000),
    "Arbre de décision": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=120, random_state=42),
    "Extra Trees": ExtraTreesRegressor(n_estimators=120, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=42),
    "AdaBoost": AdaBoostRegressor(random_state=42),
    "KNN": KNeighborsRegressor(),
    "SVR": SVR(),
    "Réseau de neurones (MLP)": MLPRegressor(max_iter=500, random_state=42),
}
CLF = {
    "Régression logistique": LogisticRegression(max_iter=3000),
    "LDA": LinearDiscriminantAnalysis(),
    "Arbre de décision": DecisionTreeClassifier(random_state=0),
    "Random Forest": RandomForestClassifier(n_estimators=120, random_state=0),
    "Extra Trees": ExtraTreesClassifier(n_estimators=120, random_state=0),
    "Gradient Boosting": GradientBoostingClassifier(random_state=0),
    "HistGradientBoosting": HistGradientBoostingClassifier(random_state=0),
    "AdaBoost": AdaBoostClassifier(random_state=0),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(probability=True, random_state=0),
    "Naive Bayes": GaussianNB(),
    "Réseau de neurones (MLP)": MLPClassifier(max_iter=500, random_state=0),
}
DENSE_MODELS = {"Gradient Boosting", "HistGradientBoosting", "LDA", "Naive Bayes"}
ARBRES = {"max_depth": [None, 3, 5, 10, 20], "min_samples_leaf": [1, 3, 5, 10]}
GRILLES = {
    "Ridge": {"alpha": [0.01, 0.1, 1, 10, 100]},
    "Lasso": {"alpha": [0.001, 0.01, 0.1, 1, 10]},
    "ElasticNet": {"alpha": [0.01, 0.1, 1], "l1_ratio": [0.2, 0.5, 0.8]},
    "Arbre de décision": ARBRES,
    "Random Forest": {"n_estimators": [100, 300], **ARBRES},
    "Extra Trees": {"n_estimators": [100, 300], **ARBRES},
    "Gradient Boosting": {"n_estimators": [100, 200], "learning_rate": [0.03, 0.1, 0.3],
                          "max_depth": [2, 3, 5]},
    "HistGradientBoosting": {"learning_rate": [0.03, 0.1, 0.3], "max_depth": [None, 3, 6],
                             "max_iter": [100, 300]},
    "AdaBoost": {"n_estimators": [50, 100, 200], "learning_rate": [0.03, 0.1, 1.0]},
    "KNN": {"n_neighbors": [3, 5, 7, 11, 15, 25], "weights": ["uniform", "distance"]},
    "SVR": {"C": [0.1, 1, 10, 100], "kernel": ["rbf", "linear"]},
    "SVM": {"C": [0.1, 1, 10, 100], "kernel": ["rbf", "linear"]},
    "Régression logistique": {"C": [0.01, 0.1, 1, 10, 100]},
    "LDA": {"solver": ["svd", "lsqr"]},
    "Naive Bayes": {"var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]},
    "Réseau de neurones (MLP)": {"hidden_layer_sizes": [(50,), (100,), (50, 50)],
                                 "alpha": [0.0001, 0.001, 0.01]},
}


def preprocesseur(num, cat, dense=False):
    blocs = []
    if num:
        blocs.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                       ("sc", StandardScaler())]), num))
    if cat:
        blocs.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 max_categories=30, sparse_output=not dense))]), cat))
    return ColumnTransformer(blocs, sparse_threshold=0.0 if dense else 1.0)


# =====================================================
# BARRE LATÉRALE : NAVIGATION ET IMPORT
# =====================================================
P_ACC, P_DON, P_PRE, P_DASH, P_EXP, P_TEST, P_REG, P_SUP, P_NSUP, P_AIDE, P_EXPORT = (
    "🏠 Accueil", "📂 Données", "🧹 Préparation", "📊 Tableau de bord",
    "🔎 Exploration", "🧪 Tests statistiques", "📉 Régression",
    "🤖 Modèles supervisés", "🧭 Analyse non supervisée", "📚 Aide", "💾 Export")
PAGES = [P_ACC, P_DON, P_PRE, P_DASH, P_EXP, P_TEST, P_REG, P_SUP, P_NSUP, P_AIDE, P_EXPORT]
ROUTES_CARTES = {
    "donnees": P_DON, "preparation": P_PRE, "tableau-de-bord": P_DASH,
    "exploration": P_EXP, "tests-statistiques": P_TEST, "regression": P_REG,
    "modeles-supervises": P_SUP, "analyse-non-supervisee": P_NSUP,
    "aide": P_AIDE, "export": P_EXPORT,
}
page_demandee = st.query_params.get("page")
if page_demandee in ROUTES_CARTES:
    st.session_state["navigation_page"] = ROUTES_CARTES[page_demandee]
    del st.query_params["page"]
EXEMPLES = {"Iris (fleurs)": px.data.iris, "Tips (pourboires)": px.data.tips,
            "Gapminder (pays)": px.data.gapminder}

with st.sidebar:
    st.markdown("## 📊 DataLab Pro")
    page = st.radio("Choisir un onglet", PAGES, key="navigation_page", label_visibility="collapsed")
    st.caption("Parcours conseillé : Données → Préparation → Exploration → Analyse → Export.")
    st.markdown("### ♿ Accessibilité")
    contraste_renforce = st.checkbox("Contraste renforcé", key="contraste_renforce")
    texte_agrandi = st.checkbox("Texte agrandi", key="texte_agrandi")
    if contraste_renforce or texte_agrandi:
        css_accessible = "<style>"
        if contraste_renforce:
            css_accessible += ":root { --doux: rgba(255,255,255,.96); --bordure: rgba(255,255,255,.30); }"
        if texte_agrandi:
            css_accessible += '[data-testid="stAppViewContainer"] p, [data-testid="stAppViewContainer"] label, [data-testid="stAppViewContainer"] li { font-size: 1.08rem !important; line-height: 1.55 !important; }'
        st.markdown(css_accessible + "</style>", unsafe_allow_html=True)
    st.divider()
    st.markdown("### 📥 Importer des données")
    source = st.radio("Source", ["Parcourir", "Exemple", "Chemin du fichier"])
    sep = st.selectbox("Séparateur (CSV)", ["Automatique", ",", ";", "\t", "|"])
    enc = st.selectbox("Encodage (CSV)", ["utf-8-sig", "utf-8", "latin-1"])

    contenu, nom, feuille = None, None, 0
    if source == "Chemin du fichier":
        chemin = st.text_input("Chemin complet du fichier",
                               placeholder="Exemple : chemin/vers/votre_fichier.csv")
        chemin = chemin.strip().strip('"')
        if chemin:
            try:
                with open(chemin, "rb") as f:
                    contenu = f.read()
                nom = chemin
            except Exception as e:
                st.error(f"Fichier introuvable : {e}")
    elif source == "Parcourir":
        up = st.file_uploader("Charge un fichier", type=["csv", "xlsx", "xls"])
        if up is not None:
            contenu, nom = up.getvalue(), up.name
    else:
        choix_ex = st.selectbox("Jeu de données", list(EXEMPLES))
        cle = f"exemple|{choix_ex}"
        if st.session_state.get("cle") != cle:
            st.session_state.pop("res", None)
            st.session_state.df = normaliser_donnees(EXEMPLES[choix_ex]())
            st.session_state.original = st.session_state.df.copy()
            st.session_state.cle = cle
            st.session_state.pop("res", None)

    if contenu is not None:
        if nom.lower().endswith((".xlsx", ".xls")):
            try:
                feuille = st.selectbox("Feuille Excel",
                                       noms_feuilles_excel(contenu))
            except Exception:
                feuille = 0
        cle = f"{nom}|{sep}|{enc}|{feuille}|{hashlib.sha256(contenu).hexdigest()[:16]}"
        if st.session_state.get("cle") != cle:
            try:
                st.session_state.pop("res", None)
                st.session_state.df = normaliser_donnees(lire(contenu, nom, sep, enc, feuille))
                st.session_state.original = st.session_state.df.copy()
                st.session_state.cle = cle
                st.session_state.pop("res", None)
            except Exception as e:
                st.error(f"Impossible de lire le fichier : {e}")

    st.divider()
    alpha = st.number_input("Seuil de signification α", 0.001, 0.2, 0.05, 0.005)

df = st.session_state.get("df")

if df is None and page not in (P_ACC, P_AIDE):
    st.info("👈 Importez un fichier dans la barre latérale ou choisissez un jeu d’exemple pour commencer l’analyse.")
    st.stop()

if df is not None:
    quanti, quali, dates = types_colonnes(df)
    # variables utilisables comme "groupe" : qualitatives + quantitatives à peu de valeurs
    categ = quali + [c for c in quanti if df[c].nunique() <= 10]

# =====================================================
# ACCUEIL
# =====================================================
if page == P_ACC:
    st.markdown("""
    <div class="hero"><h1>📊 DataLab Pro</h1>
    <p>Importez, préparez et explorez vos données. Réalisez des analyses statistiques et créez des modèles de prédiction, sans écrire de code.</p></div>""", unsafe_allow_html=True)
    cartes = [
        ("📂 Données", "Importez un fichier CSV ou Excel, ou explorez un jeu de données d’exemple.", "donnees"),
        ("🧹 Préparation", "Nettoyez les données, traitez les valeurs manquantes et transformez les colonnes.", "preparation"),
        ("📊 Tableau de bord", "Consultez les indicateurs clés et les alertes sur la qualité des données.", "tableau-de-bord"),
        ("🔎 Exploration", "Étudiez les statistiques, les liens entre variables et les graphiques.", "exploration"),
        ("🧪 Tests statistiques", "Vérifiez des hypothèses avec des tests adaptés à vos données.", "tests-statistiques"),
        ("📉 Régression", "Mesurez et interprétez les relations entre variables.", "regression"),
        ("🤖 Modèles supervisés", "Entraînez des modèles pour prédire une catégorie ou une valeur.", "modeles-supervises"),
        ("🧭 Analyse non supervisée", "Repérez des groupes, réduisez les dimensions et détectez des anomalies.", "analyse-non-supervisee"),
        ("📚 Aide", "Retrouvez le glossaire et les étapes conseillées pour analyser vos données.", "aide"),
        ("💾 Export", "Téléchargez les données préparées et les résultats de vos analyses.", "export"),
    ]
    for i in range(0, len(cartes), 3):
        cols = st.columns(3)
        for c, (t, d_, route) in zip(cols, cartes[i:i + 3]):
            c.html(
                f'<a class="carte-lien" href="?page={route}" aria-label="Accéder à {t}">'
                f'<div class="carte"><h3>{t}</h3><p>{d_}</p></div></a>'
            )
        st.write("")
    if df is None:
        st.info("👈 Commencez par importer des données dans la barre latérale.")
    else:
        st.success("Données chargées avec succès. Choisissez une page dans le menu.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lignes", f"{df.shape[0]:,}")
        c2.metric("Colonnes", df.shape[1])
        c3.metric("Quantitatives", len(quanti))
        c4.metric("Qualitatives", len(quali))

    annee = datetime.now().year
    st.markdown(
        f"""
        <style>
        .dl-footer {{
            position: relative; display: flex; align-items: center; justify-content: space-between;
            flex-wrap: wrap; gap: 1.15rem; margin-top: 3.25rem; padding: 1.35rem 1.6rem;
            overflow: hidden; border: 1px solid rgba(53,198,176,.42); border-radius: 18px;
            background: linear-gradient(125deg, #102A33, #16343D);
            box-shadow: 0 14px 38px rgba(0,0,0,.18);
        }}
        .dl-footer::before {{ content: ""; position: absolute; inset: 0 0 auto; height: 2px;
            background: linear-gradient(90deg, #35C6B0, #8BE2D4); }}
        .dl-footer-brand {{ display: flex; align-items: center; gap: .8rem; }}
        .dl-footer-mark {{ display: grid; place-items: center; width: 42px; height: 42px;
            border-radius: 13px; color: #08201F; font-size: 1.2rem;
            background: linear-gradient(135deg, #8BE2D4, #35C6B0);
            box-shadow: 0 6px 18px rgba(0,0,0,.25); }}
        .dl-footer-name {{ color: #F9FAFB; font-weight: 700; letter-spacing: .01em; }}
        .dl-footer-tagline {{ display: block; margin-top: .15rem; color: #B8C0CC; font-size: .78rem; }}
        .dl-footer-credit {{ color: #CBD2DC; font-size: .82rem; line-height: 1.6; }}
        .dl-footer-credit strong {{ display: block; color: #fff; font-size: .95rem; }}
        .dl-footer-mail {{ display: inline-flex; align-items: center; gap: .5rem; padding: .62rem .9rem;
            border: 1px solid rgba(53,198,176,.52); border-radius: 999px;
            background: #173842; color: #A6F0E4 !important;
            font-size: .83rem; font-weight: 600; text-decoration: none !important;
            transition: background .2s ease, border-color .2s ease; }}
        .dl-footer-mail:hover {{ background: #35C6B0; border-color: #35C6B0; color: #08201F !important; }}
        .dl-footer-copy {{ color: #CBD2DC; font-size: .78rem; text-align: right; line-height: 1.6; }}
        .dl-footer-copy span {{ color: #AAB4C2; }}
        @media (max-width: 700px) {{ .dl-footer {{ align-items: flex-start; flex-direction: column; }}
            .dl-footer-copy {{ text-align: left; }} }}
        </style>
        <div class="dl-footer">
            <div class="dl-footer-brand">
                <span class="dl-footer-mark">✦</span>
                <div><span class="dl-footer-name">DataLab Pro</span>
                    <span class="dl-footer-tagline">L’analyse des données, en toute simplicité</span></div>
            </div>
            <div class="dl-footer-credit">Conçu et développé par<strong>THE KING</strong></div>
            <a class="dl-footer-mail" href="mailto:mamadoukone9678@gmail.com">✉&nbsp; mamadoukone9678@gmail.com</a>
            <div class="dl-footer-copy">© {annee} DataLab Pro<br><span>Tous droits réservés</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
# =====================================================
# DONNÉES
# =====================================================
elif page == P_DON:
    entete("📂 Données", "Comprendre la structure de votre fichier",
           "Vérifiez les dimensions, les types de colonnes, les valeurs manquantes et les doublons avant l’analyse.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lignes", f"{df.shape[0]:,}")
    c2.metric("Colonnes", df.shape[1])
    c3.metric("Valeurs manquantes", quality_summary(df)["manquantes"])
    c4.metric("Doublons", quality_summary(df)["doublons"])
    nb = st.slider("Lignes à afficher", 5, 100, 10)
    st.dataframe(df.head(nb))
    st.markdown("#### La structure des colonnes")
    st.dataframe(column_profile(df))
    manq = df.isna().sum()
    manq = manq[manq > 0]
    if len(manq):
        show(px.bar(manq.sort_values(), orientation="h",
                    title="Valeurs manquantes par colonne"))

# =====================================================
# PRÉPARATION
# =====================================================
elif page == P_PRE:
    entete("🧹 Préparation", "Nettoyer et transformer vos données",
           "Les opérations effectuées ici modifient le jeu de données utilisé dans les autres onglets.")
    t1, t2, t3, t4 = st.tabs(["🧱 Colonnes et lignes", "🩹 Valeurs manquantes",
                              "🔁 Doublons et valeurs atypiques", "⚙️ Transformations"])

    with t1:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Modifier le type d’une colonne**")
            col = st.selectbox("Colonne", df.columns, key="tcol")
            nv = st.selectbox("Nouveau type", ["Numérique", "Texte/Catégorie", "Date"])
            if st.button("Convertir"):
                if nv == "Numérique":
                    st.session_state.pop("res", None)
                    st.session_state.df[col] = pd.to_numeric(df[col], errors="coerce")
                elif nv == "Texte/Catégorie":
                    st.session_state.pop("res", None)
                    st.session_state.df[col] = df[col].astype("string")
                else:
                    st.session_state.pop("res", None)
                    st.session_state.df[col] = pd.to_datetime(df[col], errors="coerce")
                st.rerun()
        with c2:
            st.markdown("**Renommer une colonne**")
            ancien = st.selectbox("Colonne", df.columns, key="rcol")
            nouveau = st.text_input("Nouveau nom")
            if st.button("Renommer") and nouveau:
                st.session_state.pop("res", None)
                st.session_state.df = df.rename(columns={ancien: nouveau})
                st.rerun()
        st.markdown("**Supprimer les colonnes inutiles**")
        a_suppr = st.multiselect("Colonnes à supprimer", df.columns)
        if st.button("Supprimer") and a_suppr:
            st.session_state.pop("res", None)
            st.session_state.df = df.drop(columns=a_suppr)
            st.rerun()
        st.markdown("**Filtrer les lignes**")
        filtre_col = st.selectbox("Colonne à filtrer", df.columns, key="filter_col")
        serie_filtre = df[filtre_col]
        garder_manquants = st.checkbox("Conserver les valeurs manquantes", key="filter_na")
        if filtre_col in quanti:
            valeurs_num = serie_filtre.dropna()
            if valeurs_num.empty:
                masque = serie_filtre.isna()
                st.info("Cette colonne ne contient aucune valeur numérique exploitable.")
            else:
                mini, maxi = float(valeurs_num.min()), float(valeurs_num.max())
                if mini < maxi:
                    intervalle = st.slider("Plage de valeurs", min_value=mini, max_value=maxi,
                                           value=(mini, maxi), key=f"filter_range_{filtre_col}")
                    masque = serie_filtre.between(intervalle[0], intervalle[1])
                else:
                    st.info("Toutes les valeurs non manquantes sont identiques.")
                    masque = serie_filtre.notna()
        else:
            options = serie_filtre.dropna().astype(str).unique().tolist()
            if len(options) <= 300:
                selection = st.multiselect("Valeurs à conserver", options,
                                           default=options, key=f"filter_values_{filtre_col}")
                masque = serie_filtre.astype("string").isin(selection)
            else:
                st.caption(f"{len(options):,} modalités. Indique une valeur exacte pour filtrer.")
                valeur_exacte = st.text_input("Valeur à conserver", key=f"filter_exact_value_{filtre_col}")
                masque = serie_filtre.astype("string").eq(valeur_exacte)
        if garder_manquants:
            masque = masque | serie_filtre.isna()
        if st.button("Appliquer le filtre"):
            resultat_filtre = df.loc[masque].copy()
            if resultat_filtre.empty:
                st.warning("Aucune ligne ne correspond. Modifie tes critères et réessaie.")
            else:
                st.session_state.pop("res", None)
                st.session_state.df = resultat_filtre
                st.rerun()

    with t2:
        action = st.selectbox("Action", [
            "Supprimer les lignes avec des manquants",
            "Remplacer par la moyenne (quantitatives)",
            "Remplacer par la médiane (quantitatives)",
            "Remplacer par le mode",
            "Remplacer par une valeur fixe"])
        cols = st.multiselect("Colonnes concernées (vide = toutes)", df.columns)
        cols = cols or df.columns.tolist()
        valeur = st.text_input("Valeur fixe") if action.endswith("fixe") else None
        if st.button("Appliquer aux manquants"):
            d = df.copy()
            if action.startswith("Supprimer"):
                d = d.dropna(subset=cols)
            elif "moyenne" in action:
                for c in [c for c in cols if c in quanti]:
                    d[c] = d[c].fillna(d[c].mean())
            elif "médiane" in action:
                for c in [c for c in cols if c in quanti]:
                    d[c] = d[c].fillna(d[c].median())
            elif "mode" in action:
                for c in cols:
                    m = d[c].mode()
                    if not m.empty:
                        d[c] = d[c].fillna(m[0])
            else:
                for c in cols:
                    if c in quanti:
                        v = pd.to_numeric(valeur, errors="coerce")
                        if pd.notna(v):
                            d[c] = d[c].fillna(v)
                    else:
                        d[c] = d[c].fillna(valeur)
            st.session_state.pop("res", None)
            st.session_state.df = d
            st.rerun()

    with t3:
        st.write(f"Doublons détectés : **{quality_summary(df)['doublons']}**")
        if st.button("Supprimer les doublons"):
            st.session_state.pop("res", None)
            st.session_state.df = df.drop_duplicates()
            st.rerun()
        st.divider()
        st.markdown("**Valeurs atypiques (méthode de l’écart interquartile)**")
        if quanti:
            cols_o = st.multiselect("Variables", quanti, key="outp")
            k = st.number_input("Coefficient IQR", 1.0, 5.0, 1.5, 0.5)
            mode_o = st.radio("Traitement", ["Supprimer les lignes",
                                             "Plafonner aux bornes (winsorisation)"],
                              horizontal=True)
            if cols_o:
                lignes = {}
                for c in cols_o:
                    q1, q3 = df[c].quantile([0.25, 0.75])
                    i = q3 - q1
                    lignes[c] = int(((df[c] < q1 - k * i) | (df[c] > q3 + k * i)).sum())
                st.dataframe(pd.Series(lignes, name="Nb d'aberrantes"))
                if st.button("Appliquer aux aberrantes"):
                    d = df.copy()
                    for c in cols_o:
                        q1, q3 = d[c].quantile([0.25, 0.75])
                        i = q3 - q1
                        bas, haut = q1 - k * i, q3 + k * i
                        if mode_o.startswith("Supprimer"):
                            d = d[d[c].isna() | ((d[c] >= bas) & (d[c] <= haut))]
                        else:
                            d[c] = d[c].clip(bas, haut)
                    st.session_state.pop("res", None)
                    st.session_state.df = d
                    st.rerun()

    with t4:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Transformer une variable**")
            if quanti:
                col = st.selectbox("Variable", quanti, key="trc")
                t = st.selectbox("Transformation", ["Logarithme", "Racine carrée",
                                                    "Standardisation (z-score)",
                                                    "Min-Max (0-1)"])
                if st.button("Créer la colonne"):
                    s = df[col]
                    if t == "Logarithme":
                        n = np.log(s.where(s > 0))
                    elif t == "Racine carrée":
                        n = np.sqrt(s.where(s >= 0))
                    elif t.startswith("Standard"):
                        ecart = s.std()
                        n = (s - s.mean()) / ecart if ecart and pd.notna(ecart) else pd.Series(0.0, index=s.index)
                    else:
                        amplitude = s.max() - s.min()
                        n = (s - s.min()) / amplitude if amplitude and pd.notna(amplitude) else pd.Series(0.0, index=s.index)
                    st.session_state.df[f"{col}_{t.split()[0].lower()}"] = n
                    st.rerun()
        with c2:
            st.markdown("**Découper en classes**")
            if quanti:
                col = st.selectbox("Variable", quanti, key="cutc")
                nb = st.slider("Nombre de classes", 2, 10, 4)
                if st.button("Créer les classes"):
                    st.session_state.pop("res", None)
                    st.session_state.df[f"{col}_classes"] = pd.cut(df[col], bins=nb, duplicates="drop").astype("string")
                    st.rerun()
        st.markdown("**Encodage one-hot (qualitatives → colonnes 0/1)**")
        if quali:
            cols_e = st.multiselect("Variables qualitatives", quali, key="ohe")
            if st.button("Encoder") and cols_e:
                st.session_state.pop("res", None)
                st.session_state.df = pd.get_dummies(df, columns=cols_e, dtype=int)
                st.rerun()
    st.divider()
    if st.button("↩️ Revenir aux données d'origine"):
        st.session_state.pop("res", None)
        st.session_state.df = st.session_state.original.copy()
        st.rerun()

# =====================================================
# TABLEAU DE BORD
# =====================================================
elif page == P_DASH:
    entete("📊 Tableau de bord", "Un résumé visuel de la qualité des données",
           "Repérez rapidement les valeurs manquantes, les doublons, les distributions et les relations fortes.")
    qualite = quality_summary(df)
    complet = qualite["completude"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Lignes", f"{df.shape[0]:,}")
    c2.metric("Colonnes", df.shape[1])
    c3.metric("Complétude", f"{complet:.1f} %")
    c4.metric("Doublons", quality_summary(df)["doublons"])
    c5.metric("Mémoire", f"{quality_summary(df)['memoire_mo']:.2f} Mo")

    # ---- Alertes automatiques ----
    st.markdown("#### 🔎 Diagnostic automatique")
    alertes = []
    for c in df.columns:
        pm = df[c].isna().mean()
        if pm > .3:
            alertes.append(f"⚠️ **{c}** : {pm:.0%} de valeurs manquantes (envisagez de la supprimer).")
        elif pm > 0:
            alertes.append(f"ℹ️ **{c}** : {pm:.1%} de valeurs manquantes.")
        if df[c].nunique() <= 1:
            alertes.append(f"⚠️ **{c}** est constante : elle n'apporte aucune information.")
    for c in quanti:
        x = df[c].dropna()
        if len(x) > 3 and x.std() > 0:
            if abs(x.skew()) > 1:
                alertes.append(f"📐 **{c}** est fortement asymétrique (skewness = {x.skew():.2f}) : "
                               "une transformation log peut aider.")
            q1, q3 = x.quantile([.25, .75])
            iqr = q3 - q1
            part = ((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).mean()
            if part > .05:
                alertes.append(f"🎯 **{c}** : {part:.1%} de valeurs aberrantes (méthode IQR).")
    for c in quali:
        if df[c].nunique() > 50:
            alertes.append(f"🆔 **{c}** a {df[c].nunique()} modalités : probablement un identifiant, "
                           "à exclure des modèles.")
    if len(quanti) >= 2:
        cm = correlation_matrix(df[quanti]).abs()
        for i, a in enumerate(quanti):
            for b in quanti[i + 1:]:
                if cm.loc[a, b] > .85:
                    alertes.append(f"🔗 **{a}** et **{b}** sont très corrélées "
                                   f"(|r| = {cm.loc[a, b]:.2f}) : risque de redondance (multicolinéarité).")
    if quality_summary(df)["doublons"] > 0:
        alertes.append(f"👯 {quality_summary(df)['doublons']} lignes dupliquées.")
    if alertes:
        for a in alertes[:25]:
            st.markdown(a)
    else:
        st.success("Aucun problème majeur détecté 🎉")

    # ---- Graphiques de synthèse ----
    g1, g2 = st.columns(2)
    with g1:
        rep = pd.Series({"Quantitatives": len(quanti), "Qualitatives": len(quali),
                         "Dates": len(dates)})
        rep = rep[rep > 0].reset_index()
        rep.columns = ["Type", "Nombre"]
        show(px.pie(rep, names="Type", values="Nombre", hole=.5,
                    title="Types de variables"))
    with g2:
        manq = (df.isna().mean() * 100).sort_values(ascending=False).head(15)
        manq = manq[manq > 0]
        if len(manq):
            show(px.bar(manq, orientation="h", title="% de manquants (top 15)",
                        labels={"value": "%", "index": ""}))
        else:
            st.success("Aucune valeur manquante.")

    if quanti:
        st.markdown("#### La distributions des variables quantitatives")
        choix = st.multiselect("Variables (max 9)", quanti, default=quanti[:6], key="dbq")[:9]
        if choix:
            nl = ceil(len(choix) / 3)
            fig = make_subplots(rows=nl, cols=3, subplot_titles=choix)
            for i, c in enumerate(choix):
                fig.add_trace(go.Histogram(x=df[c], name=c, showlegend=False,
                                           marker_color="#35C6B0"),
                              row=i // 3 + 1, col=i % 3 + 1)
            fig.update_layout(height=280 * nl)
            show(fig)

    if len(quanti) >= 2:
        st.markdown("#### Les corrélations les plus fortes")
        cm = correlation_matrix(df[quanti])
        paires = [(a, b, cm.loc[a, b]) for i, a in enumerate(quanti) for b in quanti[i + 1:]]
        top = pd.DataFrame(paires, columns=["Var 1", "Var 2", "r"])
        top = top.reindex(top["r"].abs().sort_values(ascending=False).index).head(10)
        top["Paire"] = top["Var 1"] + " × " + top["Var 2"]
        top["Force"] = top["r"].apply(force_corr)
        c1, c2 = st.columns([1, 1])
        with c1:
            show(px.bar(top, x="r", y="Paire", orientation="h", color="r",
                        color_continuous_scale="RdBu_r", range_color=(-1, 1)))
        with c2:
            show(px.imshow(cm, zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                           title="Matrice de corrélation"))

    if quali:
        st.markdown("#### Les variables qualitatives")
        cols = st.columns(2)
        for i, c in enumerate(quali[:4]):
            e = df[c].value_counts().head(8).reset_index()
            e.columns = ["Modalité", "Effectif"]
            e["Modalité"] = e["Modalité"].astype(str)
            with cols[i % 2]:
                show(px.bar(e, x="Modalité", y="Effectif", title=c))

    if quanti:
        st.markdown("#### Résumé statistique")
        res = numeric_summary(df[quanti])
        st.dataframe(res.round(3))
        st.download_button("⬇️ Télécharger le résumé pour vous s'en servir", res.round(3).to_csv().encode("utf-8"),
                           "resume.csv", "text/csv")

# =====================================================
# EXPLORATION
# =====================================================
elif page == P_EXP:
    entete("🔎 Exploration", "Décrire les variables et découvrir leurs relations",
           "Choisissez une vue pour comparer les groupes, examiner les corrélations ou créer des graphiques.")
    tabs = st.tabs(["📏 Statistiques", "🏷️ Variables qualitatives", "🔗 Corrélations", "📈 Graphiques"])

    with tabs[0]:
        if not quanti:
            st.warning("Aucune variable quantitative n’est disponible dans ce jeu de données.")
        else:
            choix = st.multiselect("Variables", quanti, default=quanti)
            if choix:
                d = df[choix]
                res = pd.DataFrame({
                    "N": d.count(), "Moyenne": d.mean(), "Médiane": d.median(),
                    "Écart-type": d.std(), "Variance": d.var(),
                    "CV (%)": d.std() / d.mean() * 100, "Min": d.min(),
                    "Q1": d.quantile(.25), "Q3": d.quantile(.75), "Max": d.max(),
                    "IQR": d.quantile(.75) - d.quantile(.25),
                    "Asymétrie": d.skew(), "Kurtosis": d.kurt(), "Err. std": d.sem()})
                st.dataframe(res.round(4))
                st.download_button("⬇️ Télécharger", res.round(4).to_csv().encode("utf-8"),
                                   "statistiques.csv", "text/csv")
                st.caption("CV = écart-type / moyenne : > 30 % indique une forte dispersion. "
                           "Asymétrie ≈ 0 : distribution symétrique ; > 1 : très étalée à droite.")
                niveau = st.slider("Niveau de confiance (IC de la moyenne)", .80, .99, .95, .01)
                ic = {}
                for c in choix:
                    x = df[c].dropna()
                    if len(x) > 1:
                        b, h = stats.t.interval(niveau, len(x) - 1, loc=x.mean(),
                                                scale=stats.sem(x))
                        ic[c] = {"Borne basse": b, "Moyenne": x.mean(), "Borne haute": h}
                st.dataframe(pd.DataFrame(ic).T.round(4))
            if categ:
                st.markdown("#### Statistiques par groupe(Catégorie)")
                g = st.selectbox("Grouper par", categ)
                v = st.selectbox("Variable quantitative", quanti, key="gv")
                st.dataframe(df.groupby(g)[v].agg(
                    ["count", "mean", "median", "std", "min", "max"]).round(3))

    with tabs[1]:
        if not quali:
            st.warning("Aucune variable qualitative n’est disponible dans ce jeu de données.")
        else:
            col = st.selectbox("Variable", quali)
            eff = df[col].value_counts(dropna=False)
            tab = pd.DataFrame({"Effectif": eff,
                                "Fréquence (%)": (eff / eff.sum() * 100).round(2)})
            tab["Cumulée (%)"] = tab["Fréquence (%)"].cumsum().round(2)
            st.dataframe(tab)
            top = st.slider("Modalités affichées", 3, 30, 10)
            e = eff.head(top).reset_index()
            e.columns = ["Modalité", "Effectif"]
            e["Modalité"] = e["Modalité"].astype(str)
            c1, c2 = st.columns(2)
            with c1:
                show(px.bar(e, x="Modalité", y="Effectif", title="Effectifs"))
            with c2:
                show(px.pie(e, names="Modalité", values="Effectif", hole=.45,
                            title="Répartition"))
            if len(quali) >= 2:
                st.markdown("#### Tableau croisé entre deux variables qualitatives")
                a = st.selectbox("Lignes", quali, key="tca")
                b = st.selectbox("Colonnes", [q for q in quali if q != a], key="tcb")
                m = st.radio("Affichage", ["Effectifs", "% en ligne", "% en colonne"],
                             horizontal=True)
                norm = {"Effectifs": False, "% en ligne": "index", "% en colonne": "columns"}[m]
                tc = pd.crosstab(df[a], df[b], normalize=norm)
                st.dataframe((tc * 100).round(2) if norm else tc)

    with tabs[2]:
        if len(quanti) < 2:
            st.warning("Il faut au moins 2 variables quantitatives.")
        else:
            choix = st.multiselect("Variables", quanti, default=quanti[:10], key="cc")
            meth = st.radio("Méthode", ["pearson", "spearman", "kendall"], horizontal=True)
            if len(choix) >= 2:
                corr = correlation_matrix(df[choix], meth)
                show(px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1,
                               color_continuous_scale="RdBu_r",
                               title="Matrice de corrélation"))
                f = {"pearson": stats.pearsonr, "spearman": stats.spearmanr,
                     "kendall": stats.kendalltau}[meth]
                lignes = []
                for i, a in enumerate(choix):
                    for b in choix[i + 1:]:
                        d = df[[a, b]].dropna()
                        if len(d) > 2:
                            r, p = f(d[a], d[b])
                            lignes.append({"Variable 1": a, "Variable 2": b, "n": len(d),
                                           "r": round(r, 4), "p-value": round(p, 4),
                                           "Significatif": "Oui" if p < alpha else "Non",
                                           "Force": force_corr(r)})
                if lignes:
                    st.dataframe(pd.DataFrame(lignes).sort_values("r", key=abs, ascending=False))
                st.caption("Pearson : lien linéaire. Spearman/Kendall : lien monotone, "
                           "robustes aux valeurs extrêmes. Corrélation n'est pas causalité.")

    with tabs[3]:
        type_g = st.selectbox("Type de graphique", [
            "Histogramme", "Densité cumulée (ECDF)", "Boxplot", "Violon",
            "Barres (effectifs)", "Barres empilées (croisé)", "Camembert",
            "Nuage de points", "Nuage de points 3D", "Courbe", "Matrice de nuages",
            "Moyenne par groupe", "Heatmap croisée (quali × quali)"])
        opt = ["Aucune"] + categ
        pick = lambda v: None if v == "Aucune" else v

        if type_g == "Histogramme" and quanti:
            col = st.selectbox("Variable", quanti, key="g1")
            nb = st.slider("Classes", 5, 100, 25)
            coul = pick(st.selectbox("Couleur", opt, key="g1c"))
            d = df.assign(**{coul: df[coul].astype(str)}) if coul else df
            show(px.histogram(d, x=col, nbins=nb, color=coul, marginal="box",
                              barmode="overlay", opacity=.75))
        elif type_g.startswith("Densité cumulée") and quanti:
            col = st.selectbox("Variable", quanti, key="g1e")
            coul = pick(st.selectbox("Couleur", opt, key="g1ec"))
            d = df.assign(**{coul: df[coul].astype(str)}) if coul else df
            show(px.ecdf(d, x=col, color=coul))
        elif type_g in ("Boxplot", "Violon") and quanti:
            col = st.selectbox("Variable", quanti, key="g2")
            grp = pick(st.selectbox("Grouper par", opt, key="g2g"))
            d = df.assign(**{grp: df[grp].astype(str)}) if grp else df
            if type_g == "Boxplot":
                show(px.box(d, y=col, x=grp, color=grp, points="outliers"))
            else:
                show(px.violin(d, y=col, x=grp, color=grp, box=True))
        elif type_g == "Barres (effectifs)" and categ:
            col = st.selectbox("Variable", categ, key="g3")
            e = df[col].value_counts().head(20).reset_index()
            e.columns = ["Modalité", "Effectif"]
            e["Modalité"] = e["Modalité"].astype(str)
            show(px.bar(e, x="Modalité", y="Effectif", color="Modalité"))
        elif type_g.startswith("Barres empilées") and len(categ) >= 2:
            a = st.selectbox("Axe X", categ, key="g3a")
            b = st.selectbox("Empilement", [q for q in categ if q != a], key="g3b")
            norm = st.checkbox("En pourcentage")
            t = pd.crosstab(df[a].astype(str), df[b].astype(str),
                            normalize="index" if norm else False)
            show(px.bar(t, barmode="stack"))
        elif type_g == "Camembert" and categ:
            col = st.selectbox("Variable", categ, key="g4")
            e = df[col].value_counts().head(10).reset_index()
            e.columns = ["Modalité", "Effectif"]
            e["Modalité"] = e["Modalité"].astype(str)
            show(px.pie(e, names="Modalité", values="Effectif", hole=.45))
        elif type_g == "Nuage de points" and len(quanti) >= 2:
            x = st.selectbox("Axe X", quanti, key="g5x")
            y = st.selectbox("Axe Y", [q for q in quanti if q != x], key="g5y")
            coul = pick(st.selectbox("Couleur", opt, key="g5c"))
            droite = st.checkbox("Droite de tendance")
            d = df.assign(**{coul: df[coul].astype(str)}) if coul else df
            try:
                show(px.scatter(d, x=x, y=y, color=coul, opacity=.8,
                                trendline="ols" if droite else None))
            except Exception:
                show(px.scatter(d, x=x, y=y, color=coul, opacity=.8))
        elif type_g == "Nuage de points 3D" and len(quanti) >= 3:
            x = st.selectbox("X", quanti, key="g6x")
            y = st.selectbox("Y", [q for q in quanti if q != x], key="g6y")
            z = st.selectbox("Z", [q for q in quanti if q not in (x, y)], key="g6z")
            coul = pick(st.selectbox("Couleur", opt, key="g6c"))
            d = df.assign(**{coul: df[coul].astype(str)}) if coul else df
            show(px.scatter_3d(d, x=x, y=y, z=z, color=coul, opacity=.8))
        elif type_g == "Courbe" and quanti:
            axe = st.selectbox("Axe X", dates + df.columns.tolist(), key="g7x")
            y = st.selectbox("Variable Y", quanti, key="g7y")
            coul = pick(st.selectbox("Couleur", opt, key="g7c"))
            d = df.assign(**{coul: df[coul].astype(str)}) if coul else df
            show(px.line(d.sort_values(axe), x=axe, y=y, color=coul))
        elif type_g == "Matrice de nuages" and len(quanti) >= 2:
            ch = st.multiselect("Variables (2 à 6)", quanti, default=quanti[:4], key="g8")
            coul = pick(st.selectbox("Couleur", opt, key="g8c"))
            d = df.assign(**{coul: df[coul].astype(str)}) if coul else df
            if 2 <= len(ch) <= 6:
                show(px.scatter_matrix(d, dimensions=ch, color=coul, opacity=.6))
            else:
                st.warning("Choisis entre 2 et 6 variables.")
        elif type_g == "Moyenne par groupe" and quanti and categ:
            v = st.selectbox("Variable quantitative", quanti, key="g9v")
            g = st.selectbox("Groupe", categ, key="g9g")
            m = df.groupby(g)[v].agg(["mean", "std"]).reset_index()
            m[g] = m[g].astype(str)
            show(px.bar(m, x=g, y="mean", error_y="std", color=g,
                        title=f"Moyenne de {v} par {g} (± écart-type)"))
        elif type_g.startswith("Heatmap") and len(categ) >= 2:
            a = st.selectbox("Variable 1", categ, key="g10a")
            b = st.selectbox("Variable 2", [q for q in categ if q != a], key="g10b")
            show(px.imshow(pd.crosstab(df[a], df[b]), text_auto=True,
                           color_continuous_scale="Purples"))
        else:
            st.warning("Pas assez de variables du bon type pour ce graphique.")

# =====================================================
# TESTS D'HYPOTHÈSES
# =====================================================
elif page == P_TEST:
    entete("🧪 Tests statistiques", "Vérifier une hypothèse à partir de vos données",
           "Sélectionnez le test selon le type de variable et le nombre de groupes, puis interprétez la p-valeur avec prudence.")
    with st.expander("🧭 Quel test choisir ?"):
        st.markdown("""
| Ta question | Test à utiliser |
|---|---|
| Ma variable suit-elle une loi normale ? | Normalité |
| Ma moyenne est-elle égale à une valeur donnée ? | t à un échantillon |
| Deux groupes différents ont-ils la même moyenne ? | 2 groupes indépendants |
| Avant/après sur les mêmes individus ? | Test apparié |
| 3 groupes ou plus ont-ils la même moyenne ? | ANOVA / Kruskal-Wallis |
| Les variances sont-elles égales ? | Levene / Bartlett / Fligner |
| Deux facteurs influencent-ils ma variable ? | ANOVA à 2 facteurs |
| 3 mesures ou plus sur les mêmes individus ? | Friedman |
| Deux variables qualitatives sont-elles liées ? | Khi-deux d'indépendance |
| Mes modalités sont-elles équiréparties ? | Khi-deux d'adéquation |
| Ma proportion est-elle égale à une valeur ? | Test de proportion |
| Deux variables quantitatives sont-elles liées ? | Corrélation |

**Règle générale :** si **p < α**, on rejette H0 (effet significatif). Si **p ≥ α**, on n’a pas suffisamment d’éléments pour 
conclure à un effet. Les tests *non paramétriques* (Mann-Whitney, Kruskal, Wilcoxon, Friedman)
sont à préférer quand la normalité n'est pas respectée ou que l'échantillon est petit.
""")
    ALT = {"Bilatéral (≠)": "two-sided", "Inférieur (<)": "less", "Supérieur (>)": "greater"}
    tests_disponibles = [
        "Normalité d'une variable", "t à un échantillon / Wilcoxon",
        "2 groupes indépendants (Student, Welch, Mann-Whitney)",
        "Test apparié (t apparié / Wilcoxon)",
        "ANOVA / Kruskal-Wallis (3 groupes ou plus)",
        "Égalité des variances (Levene, Bartlett, Fligner)",
        "ANOVA à 2 facteurs", "Friedman (mesures répétées)",
        "Khi-deux d'indépendance", "Khi-deux d'adéquation",
        "Test de proportion (binomial)", "Corrélation (test)"]
    test = st.selectbox("Choisir un test", tests_disponibles)
    explications_tests = {
        tests_disponibles[0]: "Vérifie si une variable quantitative est compatible avec une distribution normale. Examinez aussi l’histogramme et le graphique Q-Q.",
        tests_disponibles[1]: "Compare la moyenne d’une variable à une valeur de référence. Le test t suppose une distribution approximativement normale ; Wilcoxon est une alternative fondée sur les rangs.",
        tests_disponibles[2]: "Compare deux groupes indépendants. Welch est généralement prudent pour comparer les moyennes ; Mann-Whitney porte sur les rangs.",
        tests_disponibles[3]: "Compare deux mesures prises sur les mêmes individus. Les lignes doivent correspondre aux mêmes personnes ou unités ; le test porte sur les différences.",
        tests_disponibles[4]: "Compare au moins trois groupes indépendants. Le résultat global ne précise pas à lui seul quelles paires de groupes diffèrent.",
        tests_disponibles[5]: "Évalue si la dispersion est comparable entre groupes. Levene est robuste ; Bartlett est sensible aux écarts à la normalité.",
        tests_disponibles[6]: "Évalue l’effet de deux facteurs et, si demandé, leur interaction sur une variable quantitative.",
        tests_disponibles[7]: "Compare au moins trois mesures répétées sur les mêmes lignes. Chaque ligne doit représenter la même unité observée dans chaque condition.",
        tests_disponibles[8]: "Évalue si deux variables catégorielles sont associées. Vérifiez les effectifs théoriques ; Fisher est aussi proposé pour les tableaux 2 × 2.",
        tests_disponibles[9]: "Compare les effectifs observés à une répartition uniforme entre modalités.",
        tests_disponibles[10]: "Compare la proportion observée d’une modalité à une valeur de référence, avec un test binomial exact.",
        tests_disponibles[11]: "Mesure le sens et l’intensité du lien entre deux variables quantitatives. Une corrélation ne prouve pas un lien de causalité."
    }
    st.info(f"**À quoi sert ce test ?** {explications_tests[test]}")
    st.caption("La p-valeur n’est pas la probabilité que H0 soit vraie. Elle indique dans quelle mesure les données sont compatibles avec H0. Si p < α, le résultat est statistiquement significatif, mais cela ne mesure ni son importance ni une causalité. Vérifiez aussi la taille d’effet et les hypothèses du test.")

    # ---------- Normalité ----------
    if test.startswith("Normalité"):
        if quanti:
            col = st.selectbox("Variable", quanti)
            x = df[col].dropna()
            if len(x) < 8:
                st.warning("Minimum 8 observations.")
                st.stop()
            elif x.nunique() < 2:
                st.warning("La variable est constante : le test de normalité n’est pas pertinent.")
            else:
                hyp("la variable suit une loi normale", "la variable ne suit pas une loi normale")
                ech = x.sample(5000, random_state=0) if len(x) > 5000 else x
                c1, c2 = st.columns(2)
                with c1:
                    show(px.histogram(ech, nbins=30, marginal="box", title="Histogramme"))
                with c2:
                    (osm, osr), (pente, orig, _) = stats.probplot(ech, dist="norm")
                    fig = go.Figure()
                    fig.add_scatter(x=osm, y=osr, mode="markers", name="Données")
                    fig.add_scatter(x=osm, y=pente * osm + orig, mode="lines",
                                    name="Normale", line=dict(color="red"))
                    fig.update_layout(title="Diagramme Q-Q (points sur la droite = normal)")
                    show(fig)
                sw = stats.shapiro(ech)
                da = stats.normaltest(ech)
                jb = stats.jarque_bera(ech)
                ks = lilliefors(ech)
                tests = pd.DataFrame({
                    "Statistique": [sw[0], da[0], jb[0], ks[0]],
                    "p-value": [sw[1], da[1], jb[1], ks[1]],
                    "Normale ?": ["Oui" if p >= alpha else "Non"
                                  for p in (sw[1], da[1], jb[1], ks[1])]},
                    index=["Shapiro-Wilk", "D'Agostino-Pearson", "Jarque-Bera",
                           "Lilliefors (KS ajusté)"])
                tests["p-value"] = tests["p-value"].map(afficher_p)
                st.dataframe(tests.round(4))
                verdict(sw[1], alpha, "Ce n'est pas une loi normale : préfère les tests non paramétriques.",
                        "Rien n'empêche de considérer la variable comme normale.")
                st.caption(("Tests calculés sur un échantillon aléatoire de 5 000 lignes pour préserver la réactivité. "
                            if len(x) > 5000 else "")
                           + "Avec un grand échantillon, de petits écarts peuvent devenir significatifs : examinez aussi le graphique Q-Q.")

        else:
            st.warning("Ce test nécessite au moins une variable quantitative. Vérifiez le type des colonnes dans l’onglet Données.")

    # ---------- t 1 échantillon ----------
    elif test.startswith("t à un"):
        if quanti:
            col = st.selectbox("Variable", quanti)
            mu0 = st.number_input("Valeur de référence μ0", value=0.0)
            alt = ALT[st.selectbox("Hypothèse alternative", list(ALT))]
            x = df[col].dropna()
            if len(x) < 2:
                st.warning("Il faut au moins deux observations non manquantes pour effectuer ce test.")
                st.stop()
            hyp(f"la moyenne de {col} = {mu0}", f"la moyenne de {col} ≠ / < / > {mu0} (selon le choix)")
            t, p = stats.ttest_1samp(x, mu0, alternative=alt)
            try:
                w, pw = stats.wilcoxon(x - mu0, alternative=alt)
            except ValueError:
                w, pw = np.nan, np.nan
            resultats = pd.DataFrame({"Statistique": [t, w], "p-value": [p, pw]},
                                     index=["t de Student", "Wilcoxon (non paramétrique)"])
            resultats["p-value"] = resultats["p-value"].map(afficher_p)
            st.dataframe(resultats.round(4))
            st.metric("Moyenne observée", f"{x.mean():.3f}")
            verdict(p, alpha, f"La moyenne est significativement différente de {mu0}.",
                    f"Pas de différence significative avec {mu0}.")

        else:
            st.warning("Ce test nécessite une variable quantitative. Vérifiez le type des colonnes dans l’onglet Données.")

    # ---------- 2 groupes ----------
    elif test.startswith("2 groupes"):
        if quanti and categ:
            v = st.selectbox("Variable quantitative", quanti)
            groupes_disponibles = [c for c in categ if c != v]
            if not groupes_disponibles:
                st.warning("Choisissez une colonne différente de la variable quantitative pour former les groupes.")
                st.stop()
            g = st.selectbox("Variable de groupe", groupes_disponibles)
            mods = df[g].dropna().unique().tolist()
            if len(mods) < 2:
                st.warning("Il faut au moins 2 modalités.")
            else:
                m1 = st.selectbox("Groupe 1", mods)
                m2 = st.selectbox("Groupe 2", [m for m in mods if m != m1])
                alt = ALT[st.selectbox("Hypothèse alternative", list(ALT))]
                x1 = df.loc[df[g] == m1, v].dropna()
                x2 = df.loc[df[g] == m2, v].dropna()
                if len(x1) < 2 or len(x2) < 2:
                    st.warning("Au moins 2 observations par groupe.")
                else:
                    sens = {"two-sided": "les moyennes diffèrent",
                            "less": "la moyenne du groupe 1 est inférieure à celle du groupe 2",
                            "greater": "la moyenne du groupe 1 est supérieure à celle du groupe 2"}[alt]
                    hyp(f"les moyennes de {m1} et {m2} sont égales", sens)
                    ts = stats.ttest_ind(x1, x2, equal_var=True, alternative=alt)
                    tw = stats.ttest_ind(x1, x2, equal_var=False, alternative=alt)
                    mw = stats.mannwhitneyu(x1, x2, alternative=alt)
                    ks = stats.ks_2samp(x1, x2)
                    lev = stats.levene(x1, x2)
                    sp = np.sqrt(((len(x1) - 1) * x1.var() + (len(x2) - 1) * x2.var())
                                 / (len(x1) + len(x2) - 2))
                    d = (x1.mean() - x2.mean()) / sp if sp > 0 else np.nan
                    st.dataframe(pd.DataFrame({"n": [len(x1), len(x2)],
                                               "Moyenne": [x1.mean(), x2.mean()],
                                               "Médiane": [x1.median(), x2.median()],
                                               "Écart-type": [x1.std(), x2.std()]},
                                              index=[m1, m2]).round(3))
                    resultats = pd.DataFrame({
                        "Statistique": [ts[0], tw[0], mw[0], ks[0]],
                        "p-value": [ts[1], tw[1], mw[1], ks[1]]},
                        index=["t de Student (variances égales)", "t de Welch",
                               "Mann-Whitney U", "Kolmogorov-Smirnov (2 éch.)"])
                    resultats["p-value"] = resultats["p-value"].map(afficher_p)
                    st.dataframe(resultats.round(4))
                    st.write(f"Levene (égalité des variances) : p = **{lev[1]:.4f}** → "
                             + ("utilise **Welch**." if lev[1] < alpha else "**Student** est valable."))
                    st.write(f"Taille d'effet (d de Cohen) : **{d:.3f}** → effet *{force_cohen(d)}*.")
                    verdict(tw[1], alpha, "Les deux groupes diffèrent significativement.",
                            "Pas de différence significative entre les groupes.")
                    show(px.box(df[df[g].isin([m1, m2])].assign(**{g: df[g].astype(str)}),
                                x=g, y=v, points="all"))

        else:
            st.warning("Ce test nécessite une variable quantitative et une variable de groupe.")

    # ---------- Apparié ----------
    elif test.startswith("Test apparié"):
        if len(quanti) >= 2:
            a = st.selectbox("Mesure 1 (avant)", quanti, key="pa")
            b = st.selectbox("Mesure 2 (après)", [q for q in quanti if q != a], key="pb")
            alt = ALT[st.selectbox("Hypothèse alternative", list(ALT))]
            d = df[[a, b]].dropna()
            if len(d) < 2:
                st.warning("Il faut au moins deux lignes complètes contenant les deux mesures.")
                st.stop()
            sens = {"two-sided": "la moyenne de la mesure 1 diffère de celle de la mesure 2",
                    "less": "la mesure 1 est en moyenne inférieure à la mesure 2",
                    "greater": "la mesure 1 est en moyenne supérieure à la mesure 2"}[alt]
            hyp("la différence moyenne entre les deux mesures est nulle", sens)
            t, p = stats.ttest_rel(d[a], d[b], alternative=alt)
            try:
                w, pw = stats.wilcoxon(d[a], d[b], alternative=alt)
            except ValueError:
                w, pw = np.nan, np.nan
            resultats = pd.DataFrame({"Statistique": [t, w], "p-value": [p, pw]},
                                     index=["t apparié", "Wilcoxon"])
            resultats["p-value"] = resultats["p-value"].map(afficher_p)
            st.dataframe(resultats.round(4))
            st.write(f"Différence moyenne : **{(d[a] - d[b]).mean():.3f}** (n = {len(d)})")
            verdict(p, alpha, "Les deux mesures diffèrent significativement.",
                    "Pas de différence significative entre les deux mesures.")
            show(px.histogram(d[a] - d[b], nbins=30, title="Distribution des différences"))

        else:
            st.warning("Le test apparié nécessite au moins deux variables quantitatives mesurées sur les mêmes lignes.")

    # ---------- ANOVA ----------
    elif test.startswith("ANOVA /"):
        if quanti and categ:
            v = st.selectbox("Variable quantitative", quanti)
            groupes_disponibles = [c for c in categ if c != v]
            if not groupes_disponibles:
                st.warning("Choisissez une colonne de groupe différente de la variable quantitative.")
                st.stop()
            g = st.selectbox("Variable de groupe", groupes_disponibles)
            grp = {k: s.dropna() for k, s in df.groupby(g)[v]}
            grp = {k: s for k, s in grp.items() if len(s) >= 2}
            if len(grp) < 3:
                st.warning("Il faut au moins 3 groupes avec 2 observations.")
            else:
                hyp("Toutes les moyennes de groupes sont égales", "au moins une moyenne diffère")
                valeurs_groupes = list(grp.values())
                valeurs_completes = np.concatenate([s.to_numpy(dtype=float) for s in valeurs_groupes])
                if np.unique(valeurs_completes).size < 2:
                    st.warning(
                        "Toutes les observations ont la même valeur. Les tests ANOVA et "
                        "Kruskal-Wallis ne peuvent pas distinguer les groupes dans cette situation. "
                        "Vérifiez la variable choisie ou la qualité des données."
                    )
                    st.stop()
                h, ph = stats.kruskal(*valeurs_groupes)
                lev = stats.levene(*grp.values())
                variances_homogenes = lev[1] >= alpha
                if variances_homogenes:
                    f_, pf = stats.f_oneway(*valeurs_groupes)
                    nom_anova = "ANOVA classique (F)"
                else:
                    resultat_welch = anova_oneway(valeurs_groupes, use_var="unequal")
                    f_, pf = resultat_welch.statistic, resultat_welch.pvalue
                    nom_anova = "ANOVA de Welch (variances inégales)"
                tout = np.concatenate([s.values for s in grp.values()])
                ssb = sum(len(s) * (s.mean() - tout.mean()) ** 2 for s in grp.values())
                variance_totale = ((tout - tout.mean()) ** 2).sum()
                eta = ssb / variance_totale if variance_totale > 0 else np.nan
                st.dataframe(pd.DataFrame({
                    "n": {k: len(s) for k, s in grp.items()},
                    "Moyenne": {k: s.mean() for k, s in grp.items()},
                    "Écart-type": {k: s.std() for k, s in grp.items()}}).round(3))
                resultats = pd.DataFrame({"Statistique": [f_, h], "p-value": [pf, ph]},
                                         index=[nom_anova, "Kruskal-Wallis (H)"])
                resultats["p-value"] = resultats["p-value"].map(afficher_p)
                st.dataframe(resultats.round(4))
                st.write(f"Levene : p = **{lev[1]:.4f}**. "
                         + ("Variances différentes : l’ANOVA de Welch est utilisée pour comparer les moyennes."
                            if lev[1] < alpha else "Les variances ne diffèrent pas significativement."))
                st.write(f"Êta carré : **{eta:.3f}** (part de variance expliquée par le groupe).")
                verdict(pf, alpha, "Au moins un groupe diffère des autres : examinez les comparaisons "
                        "deux à deux ci-dessous.", "Pas de différence significative entre les groupes.")
                if pf < alpha:
                    noms = list(grp.keys())
                    if variances_homogenes:
                        # Tukey compare les moyennes après une ANOVA classique significative.
                        tk = stats.tukey_hsd(*grp.values())
                        L = [{"Groupe A": noms[i], "Groupe B": noms[j],
                              "Différence moyenne": round(float(tk.statistic[i, j]), 3),
                              "p-value ajustée (Tukey)": round(float(tk.pvalue[i, j]), 4),
                              "Différence détectée": "Oui" if tk.pvalue[i, j] < alpha else "Non"}
                             for i in range(len(noms)) for j in range(i + 1, len(noms))]
                        st.markdown("**Comparaisons deux à deux (Tukey)**")
                        st.caption("Tukey compare les moyennes et corrige les comparaisons multiples.")
                        st.dataframe(pd.DataFrame(L))
                    else:
                        # Après Welch, comparer les moyennes par paires avec correction Bonferroni.
                        npaires = len(noms) * (len(noms) - 1) // 2
                        L = []
                        for i in range(len(noms)):
                            for j in range(i + 1, len(noms)):
                                res_pair = stats.ttest_ind(
                                    grp[noms[i]], grp[noms[j]], equal_var=False
                                )
                                p_ajustee = min(1.0, float(res_pair.pvalue) * npaires)
                                L.append({"Groupe A": noms[i], "Groupe B": noms[j],
                                          "Différence moyenne": round(float(grp[noms[i]].mean() - grp[noms[j]].mean()), 3),
                                          "p-value ajustée (Welch, Bonferroni)": round(p_ajustee, 4),
                                          "Différence détectée": "Oui" if p_ajustee < alpha else "Non"})
                        st.markdown("**Comparaisons deux à deux (Welch)**")
                        st.caption("Tests t de Welch avec correction de Bonferroni, cohérents avec l’ANOVA de Welch.")
                        st.dataframe(pd.DataFrame(L))
                elif ph < alpha:
                    st.info("Le test de Kruskal-Wallis est significatif, mais le test principal de comparaison des moyennes ne l’est pas. Examinez les distributions et utilisez un post-test fondé sur les rangs si cette hypothèse est votre question principale.")
                show(px.box(df.assign(**{g: df[g].astype(str)}), x=g, y=v))

        else:
            st.warning("La comparaison nécessite une variable quantitative et une variable de groupe.")

    # ---------- Variances ----------
    elif test.startswith("Égalité"):
        if quanti and categ:
            v = st.selectbox("Variable quantitative", quanti)
            groupes_disponibles = [c for c in categ if c != v]
            if not groupes_disponibles:
                st.warning("Choisissez une colonne de groupe différente de la variable quantitative.")
                st.stop()
            g = st.selectbox("Variable de groupe", groupes_disponibles)
            grp = [s.dropna() for _, s in df.groupby(g)[v] if s.notna().sum() >= 2]
            if len(grp) < 2:
                st.warning("Il faut au moins 2 groupes.")
            else:
                hyp("les variances des groupes sont égales", "au moins une variance diffère")
                le, ba, fl = stats.levene(*grp), stats.bartlett(*grp), stats.fligner(*grp)
                st.dataframe(pd.DataFrame({"Statistique": [le[0], ba[0], fl[0]],
                                           "p-value": [le[1], ba[1], fl[1]]},
                                          index=["Levene (robuste)", "Bartlett (suppose normalité)",
                                                 "Fligner-Killeen (non paramétrique)"]).round(4))
                verdict(le[1], alpha, "Variances différentes (hétéroscédasticité).",
                        "Variances homogènes.")

        else:
            st.warning("Ce test nécessite une variable quantitative et une variable de groupe.")

    # ---------- ANOVA 2 facteurs ----------
    elif test.startswith("ANOVA à 2"):
        if quanti and len(categ) >= 2:
            v = st.selectbox("Variable quantitative", quanti)
            facteurs = [c for c in categ if c != v]
            if len(facteurs) < 2:
                st.warning("Il faut deux facteurs distincts de la variable à expliquer. Vérifiez les types de colonnes.")
                st.stop()
            a = st.selectbox("Facteur A", facteurs, key="f2a")
            b = st.selectbox("Facteur B", [c for c in facteurs if c != a], key="f2b")
            inter = st.checkbox("Inclure l'interaction A × B", value=True)
            d = df[[v, a, b]].dropna().copy()
            d.columns = ["valeur_cible", "facteur_a", "facteur_b"]
            d["facteur_a"] = d["facteur_a"].astype(str)
            d["facteur_b"] = d["facteur_b"].astype(str)
            if len(d) < 3 or d["facteur_a"].nunique() < 2 or d["facteur_b"].nunique() < 2:
                st.warning("Il faut au moins trois lignes complètes et deux modalités observées pour chacun des facteurs.")
                st.stop()
            b_par_a = d.groupby("facteur_a", observed=True)["facteur_b"].nunique()
            a_par_b = d.groupby("facteur_b", observed=True)["facteur_a"].nunique()
            if b_par_a.max() == 1 or a_par_b.max() == 1:
                st.warning("Ces deux facteurs sont redondants : l’un détermine entièrement l’autre. Choisissez deux facteurs distincts pour interpréter une ANOVA à deux facteurs.")
                st.stop()
            try:
                formule = ("valeur_cible ~ C(facteur_a) * C(facteur_b)" if inter
                           else "valeur_cible ~ C(facteur_a) + C(facteur_b)")
                mod = smf.ols(formule, d).fit()
                tab = anova_lm(mod, typ=2)
                tab.index = [i.replace("C(facteur_a)", a).replace("C(facteur_b)", b) for i in tab.index]
                if "PR(>F)" in tab:
                    tab["PR(>F)"] = tab["PR(>F)"].map(afficher_p)
                st.dataframe(tab.round(4))
                st.caption("Chaque ligne teste l’effet d’un facteur (ou de l’interaction). Une p-valeur sous α signale un effet statistiquement significatif. Une interaction significative signifie que l’effet d’un facteur varie selon l’autre.")
                show(px.box(d, x="facteur_a", y="valeur_cible", color="facteur_b",
                            labels={"facteur_a": a, "valeur_cible": v, "facteur_b": b}))
            except Exception as e:
                st.error(f"Calcul impossible : {e}")

        else:
            st.warning("L’ANOVA à deux facteurs nécessite une variable quantitative et deux variables de groupe.")

    # ---------- Friedman ----------
    elif test.startswith("Friedman"):
        if len(quanti) >= 3:
            cols = st.multiselect("Au moins 3 mesures", quanti, default=quanti[:3])
            if len(cols) >= 3:
                d = df[cols].dropna()
                if len(d) < 2:
                    st.warning("Il faut au moins deux lignes complètes avec toutes les mesures sélectionnées.")
                    st.stop()
                if any(d[c].nunique() < 2 for c in cols):
                    st.warning("Au moins une mesure est constante ; le test de Friedman n’est pas interprétable.")
                    st.stop()
                hyp("les distributions des mesures sont identiques", "au moins une diffère")
                s, p = stats.friedmanchisquare(*[d[c] for c in cols])
                st.metric("Statistique de Friedman", f"{s:.3f}")
                verdict(p, alpha, "Au moins une mesure diffère.", "Pas de différence significative.")
                show(px.box(d.melt(var_name="Mesure", value_name="Valeur"), x="Mesure", y="Valeur"))

        else:
            st.warning("Le test de Friedman nécessite au moins trois variables quantitatives mesurées sur les mêmes lignes.")

    # ---------- Khi-deux indépendance ----------
    elif test.startswith("Khi-deux d'indé"):
        if len(categ) >= 2:
            a = st.selectbox("Variable 1", categ, key="k1")
            b = st.selectbox("Variable 2", [q for q in categ if q != a], key="k2")
            table = pd.crosstab(df[a], df[b])
            st.dataframe(table)
            if table.shape[0] < 2 or table.shape[1] < 2:
                st.warning("Chaque variable doit avoir au moins 2 modalités.")
            else:
                hyp("les deux variables sont indépendantes", "elles sont liées")
                chi2, p, ddl, att = chi2_contingency(table)
                v = cramer_v(table)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Khi2", f"{chi2:.3f}")
                c2.metric("p-value", afficher_p(p))
                c3.metric("ddl", ddl)
                c4.metric("V de Cramér", f"{v:.3f}")
                verdict(p, alpha, f"Les variables sont liées (force *{force_cramer(v)}*).",
                        "Pas de lien démontré entre les variables.")
                if (att < 5).any():
                    st.warning("Certains effectifs théoriques sont inférieurs à 5 : l’approximation du khi-deux peut être imprécise. Pour un tableau 2 × 2, consultez aussi Fisher.")
                if table.shape == (2, 2):
                    odds, pf = fisher_exact(table)
                    st.write(f"Test exact de Fisher : p = **{pf:.4f}**, odds ratio = **{odds:.3f}**")
                with st.expander("Résidus standardisés (|valeur| > 2 : cellule qui s'écarte)"):
                    st.dataframe(((table - att) / np.sqrt(att)).round(2))
                show(px.imshow(table, text_auto=True, color_continuous_scale="Purples",
                               title="Tableau de contingence"))

        else:
            st.warning("Le khi-deux d’indépendance nécessite deux variables catégorielles.")

    # ---------- Khi-deux adéquation ----------
    elif test.startswith("Khi-deux d'adé"):
        if categ:
            col = st.selectbox("Variable", categ)
            obs = df[col].value_counts()
            if len(obs) < 2:
                st.warning("Il faut au moins deux modalités observées pour comparer une répartition.")
                st.stop()
            obs = obs.sort_index()
            attendu = np.full(len(obs), obs.sum() / len(obs))
            if (attendu < 5).any():
                st.warning("L’effectif attendu par modalité est inférieur à 5 : le khi-deux peut être imprécis.")
            hyp("toutes les modalités sont équiréparties", "la répartition est inégale")
            s, p = stats.chisquare(obs, f_exp=attendu)
            st.dataframe(obs.rename("Effectif"))
            c1, c2 = st.columns(2)
            c1.metric("Khi2", f"{s:.3f}")
            c2.metric("p-value", f"{p:.4f}")
            verdict(p, alpha, "Les modalités ne sont pas équiréparties.", "Répartition compatible avec l'équirépartition.")

        else:
            st.warning("Le khi-deux d’adéquation nécessite une variable catégorielle.")

    # ---------- Proportion ----------
    elif test.startswith("Test de proportion"):
        if categ:
            col = st.selectbox("Variable", categ)
            modalites = df[col].dropna().unique().tolist()
            if not modalites:
                st.warning("Cette variable ne contient aucune valeur disponible.")
                st.stop()
            mod = st.selectbox("Modalité d'intérêt", modalites)
            p0 = st.number_input("Proportion de référence p0", 0.0, 1.0, 0.5, 0.01)
            alt = ALT[st.selectbox("Hypothèse alternative", list(ALT))]
            x = df[col].dropna()
            k, n = int((x == mod).sum()), len(x)
            if n == 0:
                st.warning("Aucune valeur disponible pour cette variable.")
                st.stop()
            sens = {"two-sided": f"la proportion de « {mod} » diffère de {p0}",
                    "less": f"la proportion de « {mod} » est inférieure à {p0}",
                    "greater": f"la proportion de « {mod} » est supérieure à {p0}"}[alt]
            hyp(f"la proportion de « {mod} » = {p0}", sens)
            res = stats.binomtest(k, n, p0, alternative=alt)
            ci = res.proportion_ci(confidence_level=1 - alpha)
            c1, c2, c3 = st.columns(3)
            c1.metric("Proportion observée", f"{k / n:.3f}")
            c2.metric("p-value", afficher_p(res.pvalue))
            c3.metric(f"IC {100 * (1 - alpha):.0f} %", f"[{ci.low:.3f} ; {ci.high:.3f}]")
            verdict(res.pvalue, alpha, "La proportion diffère de p0.", "Compatible avec p0.")

        else:
            st.warning("Le test de proportion nécessite une variable catégorielle.")

    # ---------- Corrélation ----------
    else:
        if len(quanti) >= 2:
            a = st.selectbox("Variable X", quanti, key="cx")
            b = st.selectbox("Variable Y", [q for q in quanti if q != a], key="cy")
            meth = st.radio("Méthode", ["Pearson", "Spearman", "Kendall"], horizontal=True)
            d = df[[a, b]].dropna()
            if len(d) < 3:
                st.warning("Il faut au moins trois lignes complètes pour estimer une corrélation.")
                st.stop()
            if d[a].nunique() < 2 or d[b].nunique() < 2:
                st.warning("Une corrélation ne peut pas être calculée si l’une des variables est constante.")
                st.stop()
            f = {"Pearson": stats.pearsonr, "Spearman": stats.spearmanr,
                 "Kendall": stats.kendalltau}[meth]
            hyp("la corrélation est nulle", "la corrélation est non nulle")
            r, p = f(d[a], d[b])
            c1, c2, c3 = st.columns(3)
            c1.metric("r", f"{r:.3f}")
            c2.metric("p-value", f"{p:.4f}")
            c3.metric("r²", f"{r ** 2:.3f}")
            verdict(p, alpha, f"Lien {force_corr(r)} ({'positif' if r > 0 else 'négatif'}).",
                    "Pas de corrélation démontrée.")
            try:
                show(px.scatter(d, x=a, y=b, trendline="ols", opacity=.8))
            except Exception:
                show(px.scatter(d, x=a, y=b, opacity=.8))

        else:
            st.warning("Le test de corrélation nécessite au moins deux variables quantitatives.")

# =====================================================
# RÉGRESSION STATISTIQUE (statsmodels)
# =====================================================
elif page == P_REG:
    entete("📉 Régression", "Modéliser une relation et examiner ses incertitudes",
           "La régression linéaire prédit une valeur numérique ; la régression logistique estime une probabilité de classe.")
    t1, t2 = st.tabs(["📉 Régression linéaire (OLS)", "🎯 Régression logistique"])

    def matrice(d, X):
        # Ne encode que les variables non numériques (textes/catégorielles)
        # Les variables quantitatives sont utilisées telles quelles
        X_list = []
        for col in X:
            if col in d.select_dtypes(include="number").columns:
                X_list.append(col)  # Variable quantitative : telle quelle
            else:
                X_list.append(col)  # Sera encodée plus bas si nécessaire
        # On sépare les quanti et les quali pour le get_dummies
        X_quanti = [c for c in X_list if c in d.select_dtypes(include="number").columns]
        X_quali = [c for c in X_list if c not in d.select_dtypes(include="number").columns]
        Xm_quali = pd.get_dummies(d[X_quali], drop_first=True, dtype=float).astype(float) if X_quali else pd.DataFrame()
        Xm = sm.add_constant(pd.concat([d[X_quanti].astype(float), Xm_quali], axis=1), has_constant="add")
        return Xm

    with t1:
        if len(quanti) < 2:
            st.warning("Il faut au moins 2 variables quantitatives.")
        else:
            y = st.selectbox("Variable à expliquer (Y)", quanti, key="oy")
            dispo = [c for c in df.columns if c != y and c not in dates]
            X = st.multiselect("Variables explicatives", dispo, default=[c for c in quanti if c != y][:3], key="ox")
            if X and st.button("Lancer l'OLS"):
                d = df[[y] + X].dropna()
                try:
                    Xm = matrice(d, X)
                    mod = sm.OLS(d[y].astype(float), Xm).fit()
                    ic = mod.conf_int()
                    tab = pd.DataFrame({"Coefficient": mod.params, "Err. std": mod.bse,
                                        "t": mod.tvalues, "p-value": mod.pvalues,
                                        "IC bas": ic[0], "IC haut": ic[1]})
                    tab["Signif."] = np.where(tab["p-value"] < .001, "***",
                                      np.where(tab["p-value"] < .01, "**",
                                      np.where(tab["p-value"] < .05, "*", "")))
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("R²", f"{mod.rsquared:.3f}")
                    c2.metric("R² ajusté", f"{mod.rsquared_adj:.3f}")
                    c3.metric("p (test F global)", f"{mod.f_pvalue:.4g}")
                    c4.metric("n", int(mod.nobs))
                    st.markdown(interp_r2(mod.rsquared_adj))
                    st.dataframe(tab.round(4))
                    st.caption("Un coefficient avec p < α est significativement différent de 0. "
                               "*, **, *** : p < 0,05 / 0,01 / 0,001. Le R² ajusté pénalise "
                               "le nombre de variables : utilise-le pour comparer des modèles.")
                    st.write(f"AIC = {mod.aic:.1f} | BIC = {mod.bic:.1f} (plus petit = meilleur).")

                    st.markdown("#### Diagnostics des résidus")
                    res, fit = mod.resid, mod.fittedvalues
                    c1, c2 = st.columns(2)
                    with c1:
                        fig = px.scatter(x=fit, y=res, labels={"x": "Valeurs prédites", "y": "Résidus"},
                                         title="Résidus vs prédits (doit être sans forme)")
                        fig.add_hline(y=0, line_color="red", line_dash="dash")
                        show(fig)
                    with c2:
                        (osm, osr), (pente, orig, _) = stats.probplot(res, dist="norm")
                        fig = go.Figure()
                        fig.add_scatter(x=osm, y=osr, mode="markers", name="Résidus")
                        fig.add_scatter(x=osm, y=pente * osm + orig, mode="lines", name="Normale",
                                        line=dict(color="red"))
                        fig.update_layout(title="Q-Q plot des résidus")
                        show(fig)
                    bp = het_breuschpagan(res, Xm)[1]
                    dw = durbin_watson(res)
                    sw = stats.shapiro(res.sample(5000, random_state=0) if len(res) > 5000 else res)[1]
                    diag = pd.DataFrame({
                        "Valeur": [bp, dw, sw],
                        "Lecture": [
                            "p ≥ α : variance constante ✓" if bp >= alpha else "p < α : hétéroscédasticité ✗",
                            "≈ 2 : pas d'autocorrélation ✓" if 1.5 <= dw <= 2.5 else "loin de 2 : autocorrélation ✗",
                            "p ≥ α : résidus normaux ✓" if sw >= alpha else "p < α : résidus non normaux ✗"]},
                        index=["Breusch-Pagan (p)", "Durbin-Watson", "Shapiro résidus (p)"])
                    st.dataframe(diag)
                    if Xm.shape[1] > 2:
                        vif = pd.Series([variance_inflation_factor(Xm.values, i)
                                         for i in range(1, Xm.shape[1])],
                                        index=Xm.columns[1:], name="VIF")
                        st.markdown("**Multicolinéarité (VIF)** : < 5 correct, > 10 problématique.")
                        st.dataframe(vif.round(2))
                except Exception as e:
                    st.error(f"Impossible d'ajuster le modèle : {e}")

    with t2:
        binaires = [c for c in df.columns if df[c].nunique() == 2]
        if not binaires:
            st.warning("Il faut une variable cible à exactement 2 modalités.")
        else:
            y = st.selectbox("Variable binaire (Y)", binaires, key="ly")
            pos = st.selectbox("Classe « positive » (1)", sorted(df[y].dropna().unique().tolist(), key=str))
            dispo = [c for c in df.columns if c != y and c not in dates]
            X = st.multiselect("Variables explicatives", dispo, default=[c for c in quanti if c != y][:3], key="lx")
            if X and st.button("Lancer la logistique"):
                d = df[[y] + X].dropna()
                try:
                    yy = (d[y] == pos).astype(int)
                    Xm = matrice(d, X)
                    mod = sm.Logit(yy, Xm).fit(disp=0)
                    ic = mod.conf_int()
                    tab = pd.DataFrame({"Coefficient": mod.params, "Odds ratio": np.exp(mod.params),
                                        "OR IC bas": np.exp(ic[0]), "OR IC haut": np.exp(ic[1]),
                                        "p-value": mod.pvalues})
                    pred = mod.predict(Xm)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Pseudo R² (McFadden)", f"{mod.prsquared:.3f}")
                    c2.metric("AUC", f"{roc_auc_score(yy, pred):.3f}")
                    c3.metric("Accuracy (seuil 0,5)", f"{accuracy_score(yy, pred > .5):.3f}")
                    st.dataframe(tab.round(4))
                    st.caption("Odds ratio > 1 : la variable augmente la probabilité de la classe positive ; "
                               "< 1 : elle la diminue ; = 1 : aucun effet. Un OR dont l'IC contient 1 "
                               "n'est pas significatif. AUC : 0,5 = hasard, 0,7-0,8 correct, > 0,8 bon.")
                except Exception as e:
                    st.error(f"Impossible d'ajuster le modèle (séparation parfaite ou variables colinéaires ?) : {e}")

# =====================================================
# MODÈLES SUPERVISÉS
# =====================================================
elif page == P_SUP:
    entete("🤖 Modèles supervisés",
           "Comparer des modèles de prédiction et évaluer leur fiabilité",
           "Indiquez la variable à prédire, comparez les modèles, puis vérifiez leurs performances sur des données de test.")
    with st.expander("📖 Guide : comprendre l’apprentissage supervisé"):
        st.markdown("""L’apprentissage supervisé consiste à apprendre à partir d’exemples qui contiennent déjà la réponse attendue. Le modèle repère une relation entre les variables explicatives (**X**) et la variable cible (**Y**), puis utilise cette relation pour produire des prédictions.

**Deux types de problèmes**
- **Classification** : prédire une catégorie, par exemple « fidèle / à risque » ou « spam / non spam ».
- **Régression** : prédire une valeur numérique, par exemple un prix, une consommation ou un chiffre d’affaires.

**Comment évaluer un modèle ?**
- Les données d’**entraînement** servent à apprendre ; les données de **test** servent à vérifier le modèle sur des exemples qu’il n’a pas vus.
- Le **surapprentissage** apparaît quand le modèle réussit très bien sur l’entraînement, mais moins bien sur le test.
- Le **sous-apprentissage** apparaît quand les résultats sont faibles sur les deux ensembles.
- La **validation croisée** répète l’évaluation sur plusieurs découpages pour obtenir une estimation plus stable.
- L’**optimisation** compare différents réglages du modèle afin de trouver ceux qui fonctionnent le mieux.

Un bon score ne garantit pas à lui seul une bonne prédiction dans la réalité : vérifiez la qualité des données, le score de test et les erreurs par classe.""")

    st.markdown("#### 1. Configuration")
    c1, c2 = st.columns(2)
    cible = c1.selectbox("Variable cible (à prédire)", df.columns)
    defaut = "Régression" if cible in quanti and df[cible].nunique() > 15 else "Classification"
    tache = c2.radio("Type de problème", ["Régression", "Classification"],
                     index=0 if defaut == "Régression" else 1, horizontal=True)
    dispo = [c for c in df.columns if c != cible and c not in dates]
    features = st.multiselect("Variables explicatives", dispo, default=dispo)
    catalogue = REG if tache == "Régression" else CLF
    modeles = st.multiselect("Modèles à comparer", list(catalogue), default=list(catalogue)[:3])

    c1, c2, c3 = st.columns(3)
    taille = c1.slider("Part du jeu de test", 0.1, 0.5, 0.2, 0.05)
    graine = c2.number_input("Graine aléatoire", 0, 9999, 42)
    cv = c3.slider("Plis de validation croisée", 2, 10, 3)

    c1, c2, c3 = st.columns(3)
    optimiser = c1.checkbox("🎯 Optimiser les hyperparamètres", value=False)
    methode_opt = c2.selectbox("Méthode", ["Grid Search (exhaustif)", "Random Search (rapide)"],
                               index=1, disabled=not optimiser)
    n_iter = c3.slider("Essais (Random Search)", 5, 50, 10, disabled=not optimiser)
    scorings = (["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"]
                if tache == "Régression" else ["f1_weighted", "accuracy", "balanced_accuracy"])
    scoring = st.selectbox("Critère utilisé pour la CV et l'optimisation", scorings)
    if optimiser:
        st.caption("⏱️ L'optimisation peut prendre plusieurs minutes avec beaucoup de lignes "
                   "ou de modèles. Commence avec 2 ou 3 modèles.")

    if st.button("🚀 Entraîner les modèles"):
        if not features or not modeles:
            st.error("Choisis au moins une variable explicative et un modèle.")
            st.stop()
        if tache == "Régression" and cible not in quanti:
            st.error("La cible doit être numérique pour une régression.")
            st.stop()
        d = df[features + [cible]].dropna(subset=[cible])
        # Note : les valeurs manquantes des features sont gérées par la pipeline
        # d'imputation (médiane pour les quanti, mode pour les quali) qui s'exécute
        # plus tard dans chaque modèle. On ne supprime donc que les lignes où la cible
        # est manquante pour conserver un maximum de données d'entraînement.
        if len(d) < 20:
            st.error("Pas assez de lignes (minimum 20).")
            st.stop()
        X, y = d[features].copy(), d[cible]
        num = [c for c in features if c in quanti]
        cat = [c for c in features if c not in quanti]
        for c in cat:
            X[c] = X[c].astype("string")
            if X[c].nunique() > 50:
                st.warning(f"« {c} » a {X[c].nunique()} modalités (identifiant ?). "
                           "Les modalités rares seront regroupées.")
        if tache == "Classification":
            y = y.astype(str)
            if y.nunique() > 30:
                st.warning("Plus de 30 classes : vérifie que c'est bien une classification.")
        strat = y if (tache == "Classification" and y.value_counts().min() >= 2) else None
        try:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=taille,
                                                  random_state=int(graine), stratify=strat)
        except ValueError as e:
            st.error(f"Impossible de séparer ces données: {e}")
            st.stop()
        cv_eff = cv
        if tache == "Classification":
            cv_eff = min(cv, int(ytr.value_counts().min()))
        if cv_eff < 2:
            st.warning("Classe trop rare pour la validation croisée : CV désactivée.")
            cv_eff = None
        if scoring == "roc_auc":
                    st.info("⚠️ Le critère **ROC-AUC** n'est pas disponible pour l'optimisation "
                            "directe dans ce contexte. Le critère a été automatiquement remplacé par **F1 pondéré** "
                            "(plus adapté aux problèmes de classification multi-classes). "
                            "Vous pouvez tout de même évaluer le modèle via la courbe ROC manuellement.")
                    scoring = "f1_weighted"

        resultats, pipes, preds, params = [], {}, {}, {}
        barre = st.progress(0.0, text="Entraînement…")
        for i, nom_m in enumerate(modeles):
            barre.progress(i / len(modeles), text=f"Entraînement : {nom_m}")
            t0 = time.time()
            base = Pipeline([("prep", preprocesseur(num, cat, dense=nom_m in DENSE_MODELS)),
                             ("model", clone(catalogue[nom_m]))])
            try:
                cv_mean = cv_std = np.nan
                if optimiser and cv_eff and nom_m in GRILLES:
                    grille = {f"model__{k}": v for k, v in GRILLES[nom_m].items()}
                    if methode_opt.startswith("Grid"):
                        search = GridSearchCV(base, grille, cv=cv_eff, scoring=scoring, n_jobs=N_JOBS, pre_dispatch=N_JOBS)
                    else:
                        n_comb = prod(len(v) for v in grille.values())
                        search = RandomizedSearchCV(base, grille, n_iter=min(n_iter, n_comb),
                                                    cv=cv_eff, scoring=scoring, n_jobs=N_JOBS, pre_dispatch=N_JOBS,
                                                    random_state=int(graine))
                    search.fit(Xtr, ytr)
                    pipe = search.best_estimator_
                    cv_mean = search.best_score_
                    cv_std = search.cv_results_["std_test_score"][search.best_index_]
                    params[nom_m] = {k.replace("model__", ""): v
                                     for k, v in search.best_params_.items()}
                else:
                    pipe = base.fit(Xtr, ytr)
                    if cv_eff:
                        s = cross_val_score(base, Xtr, ytr, cv=cv_eff, scoring=scoring, n_jobs=N_JOBS)
                        cv_mean, cv_std = s.mean(), s.std()
                ptr, pte = pipe.predict(Xtr), pipe.predict(Xte)
                if tache == "Régression":
                    tr, te = r2_score(ytr, ptr), r2_score(yte, pte)
                    m = {"RMSE": np.sqrt(mean_squared_error(yte, pte)),
                         "MAE": mean_absolute_error(yte, pte)}
                else:
                    tr = f1_score(ytr, ptr, average="weighted", zero_division=0)
                    te = f1_score(yte, pte, average="weighted", zero_division=0)
                    m = {"Accuracy": accuracy_score(yte, pte),
                         "Précision": precision_score(yte, pte, average="weighted", zero_division=0),
                         "Rappel": recall_score(yte, pte, average="weighted", zero_division=0)}
                    if y.nunique() == 2 and hasattr(pipe, "predict_proba"):
                        try:
                            m["AUC"] = roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1])
                        except Exception:
                            pass
                resultats.append({"Modèle": nom_m, "Train": tr, "Test": te, "Écart": tr - te,
                                  "CV moyenne": cv_mean, "CV écart-type": cv_std,
                                  "Diagnostic": diagnostic(tr, te, tache), **m,
                                  "Temps (s)": time.time() - t0})
                pipes[nom_m], preds[nom_m] = pipe, pte
            except Exception as e:
                st.warning(f"{nom_m} : échec ({e})")
        barre.empty()
        if resultats:
            st.session_state.res = dict(
                tache=tache, table=pd.DataFrame(resultats).set_index("Modèle"),
                pipes=pipes, preds=preds, params=params, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte,
                features=features, num=num, cat=cat, cible=cible, scoring=scoring,
                cv=cv_eff, baseline=(yte.value_counts(normalize=True).max()
                                     if tache == "Classification" else None))
        else:
            st.error("Aucun modèle n'a pu être entraîné.")

    R = st.session_state.get("res")
    if R is not None and R["cible"] in df.columns and all(f in df.columns for f in R["features"]):
        tache = R["tache"]
        nom_metrique = "R²" if tache == "Régression" else "F1 pondéré"
        st.markdown("#### 2. Résultats comparés")
        table = R["table"].sort_values("Test", ascending=False)
        st.dataframe(table.round(4))
        st.caption(f"Train / Test = {nom_metrique}. « CV moyenne » utilise le critère : {R['scoring']} "
                   "(les critères *neg_* sont des erreurs multipliées par -1 : plus proche de 0 = mieux).")
        st.success(f"🏆 Meilleur modèle sur le test ({nom_metrique}) : **{table.index[0]}**")
        g = table.reset_index().melt(id_vars="Modèle", value_vars=["Train", "Test"],
                                     var_name="Jeu", value_name=nom_metrique)
        show(px.bar(g, x="Modèle", y=nom_metrique, color="Jeu", barmode="group",
                    title=f"{nom_metrique} : entraînement vs test (grand écart = surapprentissage)"))

        st.markdown("#### 3. Analyse détaillée d'un modèle")
        choisi = st.selectbox("Modèle", list(R["pipes"]),
                              index=list(R["pipes"]).index(table.index[0]))
        pipe, pred = R["pipes"][choisi], R["preds"][choisi]
        yte, Xte, Xtr, ytr = R["yte"], R["Xte"], R["Xtr"], R["ytr"]
        ligne = R["table"].loc[choisi]

        st.markdown("##### 🩺 Interprétation")
        c1, c2, c3 = st.columns(3)
        c1.metric(f"{nom_metrique} entraînement", f"{ligne['Train']:.3f}")
        c2.metric(f"{nom_metrique} test", f"{ligne['Test']:.3f}")
        c3.metric("Écart", f"{ligne['Écart']:.3f}")
        st.markdown(interp_r2(ligne["Test"]) if tache == "Régression" else interp_f1(ligne["Test"]))
        st.markdown(f"**Diagnostic : {ligne['Diagnostic']}**")
        st.markdown(conseil(ligne["Diagnostic"]))
        if tache == "Classification" and R["baseline"] is not None:
            acc = ligne.get("Accuracy", np.nan)
            if pd.notna(acc) and acc <= R["baseline"] + .02:
                st.warning(f"Le modèle ne fait pas mieux que prédire toujours la classe majoritaire "
                           f"({R['baseline']:.1%} d'accuracy). Les classes sont peut-être déséquilibrées.")
        if tache == "Régression" and ligne["Test"] > .98:
            st.warning("Score quasi parfait : vérifie qu'aucune variable explicative ne contient déjà la réponse.")
        if pd.notna(ligne["CV moyenne"]):
            st.write(f"Validation croisée ({R['cv']} plis) : **{ligne['CV moyenne']:.3f} ± "
                     f"{ligne['CV écart-type']:.3f}**. Un écart-type élevé signifie un modèle instable.")
        if choisi in R["params"]:
            st.markdown("**Meilleurs hyperparamètres trouvés :**")
            st.json({k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                     for k, v in R["params"][choisi].items()})

        if tache == "Régression":
            c1, c2 = st.columns(2)
            with c1:
                fig = px.scatter(x=yte, y=pred, labels={"x": "Réel", "y": "Prédit"},
                                 title="Réel vs prédit (sur la diagonale = parfait)", opacity=.7)
                mn, mx = float(min(yte.min(), pred.min())), float(max(yte.max(), pred.max()))
                fig.add_shape(type="line", x0=mn, y0=mn, x1=mx, y1=mx,
                              line=dict(color="red", dash="dash"))
                show(fig)
            with c2:
                show(px.histogram(x=yte - pred, nbins=30, title="Résidus (idéal : centrés sur 0)",
                                  labels={"x": "Résidu"}))
        else:
            labels = sorted(pd.Series(yte).unique().tolist())
            cm = confusion_matrix(yte, pred, labels=labels)
            c1, c2 = st.columns(2)
            with c1:
                show(px.imshow(cm, x=labels, y=labels, text_auto=True,
                               color_continuous_scale="Purples",
                               labels=dict(x="Prédit", y="Réel"), title="Matrice de confusion"))
            with c2:
                if len(labels) == 2 and hasattr(pipe, "predict_proba"):
                    fpr, tpr, _ = roc_curve(yte, pipe.predict_proba(Xte)[:, 1],
                                            pos_label=pipe.classes_[1])
                    fig = go.Figure()
                    fig.add_scatter(x=fpr, y=tpr, mode="lines", name="ROC")
                    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines",
                                    line=dict(dash="dash"), name="Hasard")
                    fig.update_layout(title="Courbe ROC", xaxis_title="FPR", yaxis_title="TPR")
                    show(fig)
                else:
                    st.info("La courbe ROC est disponible pour 2 classes.")
            rep = pd.DataFrame(classification_report(yte, pred, output_dict=True,
                                                     zero_division=0)).T
            st.markdown("**Rapport par classe**")
            st.dataframe(rep.round(3))

        with st.expander("📉 Courbe d'apprentissage (diagnostic sur/sous-apprentissage)"):
            st.caption("Montre le score en fonction du nombre de données d'entraînement. "
                       "Deux courbes qui convergent à un score bas → sous-apprentissage. "
                       "Grand écart persistant → surapprentissage (plus de données peut aider).")
            if st.button("Tracer la courbe d'apprentissage"):
                sc_lc = "r2" if tache == "Régression" else "f1_weighted"
                try:
                    cv_lc = min(5, R["cv"] or 3)
                    tailles, trs, vas = learning_curve(clone(pipe), Xtr, ytr, cv=cv_lc,
                                                       scoring=sc_lc, n_jobs=N_JOBS,
                                                       train_sizes=np.linspace(.2, 1, 5))
                    fig = go.Figure()
                    for nom_c, arr, coul in (("Entraînement", trs, "#35C6B0"),
                                             ("Validation", vas, "#8DA3B5")):
                        fig.add_scatter(x=tailles, y=arr.mean(1), mode="lines+markers",
                                        name=nom_c, line=dict(color=coul))
                        fig.add_scatter(x=np.r_[tailles, tailles[::-1]],
                                        y=np.r_[arr.mean(1) + arr.std(1),
                                                (arr.mean(1) - arr.std(1))[::-1]],
                                        fill="toself", fillcolor="rgba(53,198,176,.14)",
                                        line=dict(width=0), showlegend=False, hoverinfo="skip")
                    fig.update_layout(title="Courbe d'apprentissage",
                                      xaxis_title="Taille de l'échantillon d'entraînement",
                                      yaxis_title=nom_metrique)
                    show(fig)
                    fin_tr, fin_va = trs.mean(1)[-1], vas.mean(1)[-1]
                    if fin_tr - fin_va > .15:
                        st.warning("Écart important à la fin : **surapprentissage**.")
                    elif fin_va < (.5 if tache == "Régression" else .6):
                        st.warning("Score de validation faible : **sous-apprentissage**.")
                    else:
                        st.success("Les courbes sont proches et le score est correct : bon équilibre.")
                    if vas.mean(1)[-1] - vas.mean(1)[-2] > .02:
                        st.info("La courbe de validation monte encore : plus de données améliorerait le modèle.")
                except Exception as e:
                    st.error(f"Impossible de tracer : {e}")

        with st.expander("🔁 Détail de la validation croisée (score par pli)"):
            if R["cv"] and st.button("Calculer les scores par pli"):
                s = cross_val_score(clone(pipe), Xtr, ytr, cv=R["cv"], scoring=R["scoring"], n_jobs=N_JOBS)
                dfp = pd.DataFrame({"Pli": [f"Pli {i + 1}" for i in range(len(s))], "Score": s})
                fig = px.bar(dfp, x="Pli", y="Score", title=f"Scores par pli ({R['scoring']})")
                fig.add_hline(y=s.mean(), line_dash="dash", line_color="red",
                              annotation_text=f"moyenne = {s.mean():.3f}")
                show(fig)
                st.write(f"Moyenne **{s.mean():.3f}**, écart-type **{s.std():.3f}**. "
                         "Des plis très différents = modèle instable ou données hétérogènes.")

        with st.expander("📌 Importance des variables (permutation)"):
            if st.button("Calculer l'importance"):
                sc = "r2" if tache == "Régression" else "f1_weighted"
                imp = permutation_importance(pipe, Xte, yte, n_repeats=5, random_state=0,
                                             scoring=sc, n_jobs=N_JOBS)
                di = pd.DataFrame({"Variable": Xte.columns, "Importance": imp.importances_mean,
                                   "Écart-type": imp.importances_std}).sort_values("Importance")
                show(px.bar(di, x="Importance", y="Variable", orientation="h", error_x="Écart-type",
                            title="Baisse du score quand la variable est mélangée"))
                st.caption("Plus la baisse est grande, plus la variable est utile au modèle.")

        with st.expander("🔮 Faire une prédiction"):
            with st.form("pred"):
                vals, cols = {}, st.columns(3)
                for i, f in enumerate(R["features"]):
                    with cols[i % 3]:
                        if f in R["num"]:
                            s = df[f].dropna()
                            vals[f] = st.number_input(f, value=float(s.median()) if len(s) else 0.0)
                        else:
                            options = sorted(df[f].dropna().astype(str).unique())[:200]
                            vals[f] = st.selectbox(f, options) if options else None
                ok = st.form_submit_button("Prédire")
            if ok:
                ligne_p = pd.DataFrame([vals])
                r = pipe.predict(ligne_p)[0]
                st.success(f"Prédiction de **{R['cible']}** : **{r}**")
                if tache == "Classification" and hasattr(pipe, "predict_proba"):
                    st.dataframe(pd.DataFrame({"Classe": pipe.classes_,
                                               "Probabilité": pipe.predict_proba(ligne_p)[0].round(4)}))

        st.download_button("⬇️ Télécharger le modèle (.pkl)", pickle.dumps(pipe),
                           f"modele_{choisi.replace(' ', '_')}.pkl")

# =====================================================
# NON SUPERVISÉ
# =====================================================
elif page == P_NSUP:
    entete("🧭 Modèle non supervisé", "Découvrir des groupes et des structures sans variable cible",
           "Utilisez le clustering pour créer des groupes, l’ACP pour résumer les variables et les outils d’anomalies pour repérer des cas atypiques.")
    if len(quanti) < 2:
        st.warning("Il faut au moins 2 variables quantitatives.")
        st.stop()
    t1, t2, t3 = st.tabs(["🧩 Regroupement (clustering)", "🧭 Réduction (ACP)", "🚨 Anomalies"])

    with t1:
        vars_ = st.multiselect("Variables", quanti, default=quanti[:6], key="cv")
        methode = st.selectbox("Algorithme", ["K-Means", "Classification hiérarchique (CAH)",
                                              "DBSCAN", "Mélange gaussien (GMM)"])
        if len(vars_) >= 2:
            X = df[vars_].dropna()
            if len(X) < 10:
                st.warning("Pas assez de lignes.")
                st.stop()
            Xs = standardiser(X)
            labels = None
            if methode == "K-Means":
                kmax = st.slider("k maximum (coude / silhouette)", 3, 12, 8)
                X_eval = Xs if len(Xs) <= 5000 else Xs[np.linspace(0, len(Xs) - 1, 5000, dtype=int)]
                if len(Xs) > len(X_eval):
                    st.caption("Courbes estimées sur 5 000 lignes pour accélérer; le clustering final utilise toutes les lignes.")
                ks, inertie, sil = kmeans_profiles(X_eval, kmax)
                c1, c2 = st.columns(2)
                with c1:
                    show(px.line(x=ks, y=inertie, markers=True, title="Méthode du coude",
                                 labels={"x": "k", "y": "Inertie"}))
                with c2:
                    show(px.line(x=ks, y=sil, markers=True, title="Score de silhouette (plus haut = mieux)",
                                 labels={"x": "k", "y": "Silhouette"}))
                k = st.slider("Nombre de clusters", 2, 12, int(ks[int(np.argmax(sil))]))
                labels = KMeans(k, n_init=5, random_state=0).fit_predict(Xs)
            elif methode.startswith("Classification"):
                k = st.slider("Nombre de clusters", 2, 12, 3)
                lien = st.selectbox("Lien", ["ward", "complete", "average", "single"])
                if len(X) > 3000:
                    st.warning("Pour garder l'application réactive, la CAH est limitée à 3 000 lignes. Filtre le jeu de données puis réessaie.")
                    labels = None
                else:
                    labels = AgglomerativeClustering(n_clusters=k, linkage=lien).fit_predict(Xs)
            elif methode == "DBSCAN":
                eps = st.slider("eps (rayon)", 0.1, 5.0, 0.8, 0.1)
                ms = st.slider("Points minimum", 2, 30, 5)
                if len(Xs) > 5000:
                    st.warning("DBSCAN est limité à 5 000 lignes pour éviter un calcul mémoire très lent. Filtre le jeu de données puis réessaie.")
                    labels = None
                else:
                    labels = DBSCAN(eps=eps, min_samples=ms).fit_predict(Xs)
                    st.write(f"Points de bruit (cluster -1) : **{int((labels == -1).sum())}**")
            else:
                kmax = st.slider("k maximum (BIC)", 3, 10, 6)
                X_eval = Xs if len(Xs) <= 5000 else Xs[np.linspace(0, len(Xs) - 1, 5000, dtype=int)]
                if len(Xs) > len(X_eval):
                    st.caption("Le critère BIC est estimé sur un échantillon de 5 000 lignes; le modèle final utilise toutes les lignes.")
                bics = gmm_bic_profile(X_eval, kmax)
                show(px.line(x=list(range(1, kmax + 1)), y=bics, markers=True,
                             title="BIC (plus bas = mieux)", labels={"x": "k", "y": "BIC"}))
                k = st.slider("Nombre de composantes", 1, 10, int(np.argmin(bics)) + 1)
                labels = GaussianMixture(k, random_state=0).fit_predict(Xs)

            if labels is not None:
                nb_cl = len(set(labels) - {-1})
                c1, c2 = st.columns(2)
                c1.metric("Clusters trouvés", nb_cl)
                if nb_cl > 1:
                    s = silhouette_score(Xs, labels, sample_size=min(2000, len(Xs)), random_state=0)
                    c2.metric("Silhouette", f"{s:.3f}")
                    st.caption("Silhouette : > 0,5 structure claire ; 0,25-0,5 structure moyenne ; < 0,25 faible.")
                proj = PCA(2).fit_transform(Xs)
                dfp = pd.DataFrame({"PC1": proj[:, 0], "PC2": proj[:, 1], "Cluster": labels.astype(str)})
                show(px.scatter(dfp, x="PC1", y="PC2", color="Cluster", opacity=.8,
                                title="Clusters projetés sur les 2 premières composantes"))
                st.markdown("**Profil moyen des clusters**")
                st.dataframe(X.assign(Cluster=labels).groupby("Cluster").mean().round(3))
                st.dataframe(pd.Series(labels).value_counts().rename("Effectif"))
                if st.button("➕ Ajouter la colonne « cluster » au jeu de données"):
                    s = pd.Series(labels, index=X.index)
                    st.session_state.pop("res", None)
                    st.session_state.df["cluster"] = s.reindex(df.index).astype("Int64").astype(str)
                    st.success("Colonne ajoutée : utilisable dans les autres pages.")

    with t2:
        vars_ = st.multiselect("Variables", quanti, default=quanti[:6], key="av")
        if len(vars_) >= 2:
            X = df[vars_].dropna()
            Xs = standardiser(X)
            n = st.slider("Nombre de composantes", 2, min(len(vars_), 10), min(len(vars_), 5))
            pca = PCA(n_components=n).fit(Xs)
            ev = pca.explained_variance_ratio_ * 100
            noms = [f"PC{i + 1}" for i in range(n)]
            c1, c2 = st.columns(2)
            with c1:
                st.dataframe(pd.DataFrame({"Variance expliquée (%)": ev.round(2),
                                           "Cumulée (%)": np.cumsum(ev).round(2)}, index=noms))
                st.caption("Règle pratique : garde assez de composantes pour atteindre 70-80 % cumulé.")
            with c2:
                fig = px.bar(x=noms, y=ev, labels={"x": "", "y": "%"}, title="Variance expliquée")
                fig.add_scatter(x=noms, y=np.cumsum(ev), mode="lines+markers", name="Cumulée")
                show(fig)
            scores = pca.transform(Xs)
            coul = st.selectbox("Colorer les individus par", ["Aucune"] + categ, key="ac")
            dfs = pd.DataFrame(scores[:, :2], columns=["PC1", "PC2"], index=X.index)
            if coul != "Aucune":
                dfs[coul] = df.loc[X.index, coul].astype(str)
            show(px.scatter(dfs, x="PC1", y="PC2", color=None if coul == "Aucune" else coul,
                            opacity=.8, title="Individus sur le plan factoriel"))
            charges = pca.components_.T * np.sqrt(pca.explained_variance_)
            fig = go.Figure()
            t = np.linspace(0, 2 * np.pi, 100)
            fig.add_scatter(x=np.cos(t), y=np.sin(t), mode="lines", line=dict(color="gray"),
                            showlegend=False)
            for i, v in enumerate(vars_):
                fig.add_scatter(x=[0, charges[i, 0]], y=[0, charges[i, 1]], mode="lines+text",
                                text=["", v], textposition="top center", name=v, showlegend=False)
            fig.update_layout(title="Cercle des corrélations (PC1 / PC2)",
                              xaxis=dict(range=[-1.1, 1.1]),
                              yaxis=dict(range=[-1.1, 1.1], scaleanchor="x"))
            show(fig)
            st.markdown("**Corrélations variables × composantes**")
            st.dataframe(pd.DataFrame(charges, index=vars_, columns=noms).round(3))

    with t3:
        vars_ = st.multiselect("Variables", quanti, default=quanti[:6], key="iv")
        contam = st.slider("Proportion d'anomalies attendue", 0.01, 0.30, 0.05, 0.01)
        if len(vars_) >= 2:
            X = df[vars_].dropna()
            Xs = standardiser(X)
            iso = IsolationForest(contamination=contam, random_state=0).fit(Xs)
            etiquette = np.where(iso.predict(Xs) == -1, "Anomalie", "Normal")
            proj = PCA(2).fit_transform(Xs)
            dfp = pd.DataFrame({"PC1": proj[:, 0], "PC2": proj[:, 1], "Statut": etiquette})
            st.metric("Anomalies détectées", int((etiquette == "Anomalie").sum()))
            show(px.scatter(dfp, x="PC1", y="PC2", color="Statut", opacity=.8,
                            color_discrete_map={"Normal": "#4F8A8B", "Anomalie": "#E07A5F"},
                            title="Isolation Forest"))
            st.dataframe(X[etiquette == "Anomalie"])

# =====================================================
# AIDE
# =====================================================
elif page == P_AIDE:
    entete(
        "📚 Aide",
        "Un guide simple pour comprendre vos analyses",
        "Suivez les étapes dans l’ordre ; vous pouvez revenir à cette page à tout moment.",
    )

    st.info("**En bref :** importez vos données, vérifiez leur qualité, posez une question précise, puis choisissez l’analyse adaptée.")

    st.markdown("### 1. Le parcours conseillé")
    st.markdown("""
1. **Données — Importer et vérifier**  
   Chargez un fichier CSV ou Excel, ou choisissez un exemple. Vérifiez que chaque colonne contient bien le type de donnée attendu.
2. **Préparation — Corriger**  
   Repérez les valeurs manquantes ou incorrectes, puis nettoyez vos données. Gardez une copie de votre fichier d’origine.
3. **Tableau de bord — Faire un contrôle rapide**  
   Regardez le nombre de lignes et de colonnes, les doublons et les valeurs absentes.
4. **Exploration — Comprendre les données**  
   Consultez les résumés et les graphiques pour repérer les tendances, les écarts ou les valeurs inhabituelles.
5. **Tests statistiques ou Régression — Répondre à une question**  
   Comparez des groupes ou mesurez une relation. Choisissez le test selon le type de données et votre question.
6. **Modèles — Faire des prédictions ou repérer des groupes**  
   Choisissez un modèle adapté, puis examinez ses résultats et ses erreurs.
7. **Export — Conserver les résultats**  
   Téléchargez les données préparées ou les résultats utiles.
""")

    st.markdown("### 2. Reconnaître le type de variable")
    st.markdown("""
| Type | Ce que cela représente | Exemples |
|---|---|---|
| **Quantitative** | Une mesure ou un nombre | âge, poids, revenu, durée |
| **Qualitative** | Une catégorie ou un groupe | ville, produit, couleur, statut |
| **Date** | Un jour ou un moment | date de vente, mois, heure |

Une colonne de nombres n’est pas toujours une mesure : un code postal ou un numéro de client sert souvent d’identifiant. Ne calculez pas une moyenne de ces codes.
""")

    st.markdown("### 3. Lire un test statistique")
    st.markdown("""
- **H0 (hypothèse de départ)** : il n’y a pas de différence ou de lien détectable.
- **H1 (hypothèse étudiée)** : il existe une différence ou un lien.
- **α (seuil)** : la limite choisie avant le test, souvent **0,05**.
- **p-valeur** : indique si le résultat observé serait inhabituel si H0 était vraie.

**Comment lire le résultat :**
- Si **p < α**, le résultat est dit *statistiquement significatif* : les données apportent un argument contre H0.
- Si **p ≥ α**, les données ne suffisent pas à écarter H0. Cela ne prouve pas que les groupes sont identiques.

La p-valeur ne mesure ni l’importance de la différence ni une relation de cause à effet. Regardez aussi les moyennes, les graphiques, la taille de l’effet et le nombre d’observations.
""")
    with st.expander("Exemple : comparer deux groupes"):
        st.markdown("""
Vous voulez savoir si le **revenu moyen** diffère entre deux services :
1. Choisissez **2 groupes indépendants** dans « Tests statistiques ».
2. Sélectionnez *revenu* comme variable quantitative et *service* comme variable de groupe.
3. Comparez les moyennes et la p-valeur au seuil α affiché dans la barre latérale.
4. Si le résultat est significatif, vérifiez aussi l’écart entre les moyennes : une petite différence peut être significative sans être importante en pratique.

Pour des mesures prises **sur les mêmes personnes** (par exemple avant et après une formation), utilisez le test apparié.
""")

    st.markdown("### 4. Comprendre les modèles prédictifs")
    st.markdown("""
- **Cible** : la valeur ou la catégorie que vous souhaitez prédire.
- **Variables explicatives** : les informations utilisées par le modèle pour faire sa prédiction.
- **Entraînement** : partie des données qui sert à apprendre au modèle.
- **Test** : partie gardée à l’écart pour vérifier ses prédictions sur des données qu’il n’a pas utilisées pour apprendre.
- **Surapprentissage** : le modèle fonctionne très bien sur les données d’entraînement, mais moins bien sur de nouvelles données.

Pour une **valeur numérique** (ex. un prix), consultez l’erreur MAE ou RMSE : plus elle est faible, plus les prédictions sont proches, dans l’unité de la cible. Pour une **catégorie** (ex. oui/non), l’exactitude indique la part de prédictions correctes ; si les catégories sont déséquilibrées, examinez aussi la précision, le rappel et le F1.
""")

    st.markdown("### 5. Petit glossaire")
    st.markdown("""
| Terme | Explication simple |
|---|---|
| **Moyenne** | Somme des valeurs divisée par leur nombre ; elle peut être tirée par une valeur extrême. |
| **Médiane** | Valeur du milieu quand les données sont rangées ; elle résiste mieux aux valeurs extrêmes. |
| **Écart-type** | Indique si les valeurs sont proches de la moyenne ou très dispersées. |
| **Corrélation** | Indique si deux mesures varient ensemble. Une corrélation ne prouve pas que l’une cause l’autre. |
| **R²** | Part des variations de la cible expliquée par un modèle de régression ; un R² élevé ne garantit pas de bonnes prédictions futures. |
| **Validation croisée** | Répète l’évaluation sur plusieurs découpages des données pour mieux estimer la stabilité d’un modèle. |
""")
    st.warning("**À retenir :** vérifiez toujours la qualité et le sens de vos données. Un test ou un modèle aide à répondre à une question ; il ne remplace pas l’interprétation du contexte.")
# =====================================================
# EXPORT
# =====================================================
elif page == P_EXPORT:
    entete("💾 Export", "Télécharger les données et les résultats",
           "Exportez le jeu de données actuellement affiché ou les résumés et résultats de modèles disponibles.")
    st.write(f"Données actuelles : **{df.shape[0]} lignes × {df.shape[1]} colonnes**")
    st.download_button("⬇️ CSV", csv_bytes(df),
                       "donnees_nettoyees.csv", "text/csv")
    st.download_button("⬇️ Excel", excel_bytes(df), "donnees_nettoyees.xlsx")
    if quanti:
        st.download_button("⬇️ Résumé statistique (CSV)",
                           numeric_summary(df[quanti]).round(4).to_csv().encode("utf-8"),
                           "resume_statistique.csv", "text/csv")
    R = st.session_state.get("res")
    if R is not None:
        st.download_button("⬇️ Comparaison des modèles (CSV)",
                           R["table"].round(4).to_csv().encode("utf-8"),
                           "comparaison_modeles.csv", "text/csv")
