"""
Partie Machine Learning du projet ActuarAI.

Améliorations méthodologiques (pre-processing et post-processing actuariel) :
1. Normalisation par le montant de rente A : toutes les grandeurs (primes et
   réserves) étant strictement proportionnelles à A, les modèles apprennent la
   valeur unitaire (y / A) sans utiliser A en entrée, puis la prédiction est
   remultipliée par A. Cela élimine un facteur x40 d'échelle et réduit la
   dimension de l'espace d'apprentissage.
2. Sélection de variables dédiée par type de cible :
   - Les primes (t = 0) n'utilisent pas la variable temporelle `t` (bruit pur).
   - Les réserves utilisent `t`, des variables métier dérivées (`age_t`,
     `duree_restante`, `primes_restantes`) ainsi que les indicateurs de bord
     (`est_t0`, `est_fin`).
3. Conditions aux limites actuarielles : à t = 0 (principe d'équivalence pour
   la réserve annuelle) et à t >= m' + n (fin de contrat), les réserves nulles
   sont garanties.
4. Optimisation L-BFGS pour le réseau de neurones (MLPRegressor) avec tol=1e-3
   et régularisation L2, adaptée aux petits jeux de données tabulaires
   (N <= 200), et validation croisée avec mélange explicite (`KFold(shuffle=True)`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_val_score,
    learning_curve,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

CIBLES = ["prime_unique", "prime_annuelle", "reserve_annuelle", "reserve_unique"]
CIBLES_PRIMES = {"prime_unique", "prime_annuelle"}


# --------------------------------------------------------------------------
# Pre-processing / Feature Engineering actuariel
# --------------------------------------------------------------------------
def preparer_features(df: pd.DataFrame, cible: str) -> pd.DataFrame:
    """Construit la matrice de variables explicatives adaptée à `cible`.

    - Retire `A` (absorbé par la normalisation de la cible y / A).
    - Retire `t` pour les primes (indépendantes de la date d'évaluation).
    - Ajoute des variables actuarielles dérivées et indicateurs de bord
      pour les réserves.
    """
    X = pd.DataFrame(index=df.index)
    X["x"] = df["x"]
    X["m"] = df["m"]
    X["n"] = df["n"]
    X["i"] = df["i"]
    X["mp"] = df["mp"]
    X["generation"] = df["generation"]

    if cible not in CIBLES_PRIMES:
        t = df["t"]
        X["t"] = t
        X["age_t"] = df["x"] + t
        X["duree_restante"] = np.maximum(0, df["mp"] + df["n"] - t)
        X["primes_restantes"] = np.maximum(0, df["m"] - t)
        X["est_t0"] = (t == 0).astype(float)
        X["est_fin"] = (t >= df["mp"] + df["n"]).astype(float)

    return X


# --------------------------------------------------------------------------
# Déclaration des candidats (architecture ouverte)
# --------------------------------------------------------------------------
@dataclass
class Candidat:
    """Un algorithme candidat + sa grille d'hyperparamètres (vide = pas de recherche)."""
    nom: str
    estimateur: BaseEstimator
    grille: dict[str, list] = field(default_factory=dict)


def candidats_par_defaut() -> list[Candidat]:
    """Liste des algorithmes comparés par défaut."""
    return [
        Candidat(
            "ArbreDecision",
            DecisionTreeRegressor(random_state=0),
            {
                "model__max_depth": [3, 5, 8, None],
                "model__min_samples_leaf": [1, 2, 4],
            },
        ),
        Candidat(
            "RandomForest",
            RandomForestRegressor(random_state=0),
            {
                "model__n_estimators": [100, 300],
                "model__max_depth": [None, 8, 12],
                "model__min_samples_leaf": [1, 2, 4],
            },
        ),
        Candidat(
            "GradientBoosting",
            GradientBoostingRegressor(random_state=0),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [2, 3],
                "model__learning_rate": [0.05, 0.1],
            },
        ),
        Candidat(
            "KNN",
            KNeighborsRegressor(),
            {
                "model__n_neighbors": [3, 5, 8, 12],
                "model__weights": ["uniform", "distance"],
            },
        ),
        Candidat("RegressionLineaire", LinearRegression()),
        Candidat(
            "ReseauNeurones",
            # L-BFGS avec tol=1e-3 et régularisation L2 pour convergence rapide sans warning
            MLPRegressor(solver="lbfgs", random_state=0, max_iter=5000, tol=1e-3),
            {
                "model__hidden_layer_sizes": [(32,), (64, 32)],
                "model__alpha": [1e-2, 1e-1, 1.0],
            },
        ),
    ]


def _pipeline(estimateur: BaseEstimator) -> Pipeline:
    """Standardisation + modèle."""
    return Pipeline([("scaler", StandardScaler()), ("model", estimateur)])


def _nb_folds(n_train: int, cv_max: int = 5) -> int:
    """Nombre de folds adapté à un petit dataset (N <= 200)."""
    return max(2, min(cv_max, n_train // 5))


# --------------------------------------------------------------------------
# Entraînement d'une cible
# --------------------------------------------------------------------------
@dataclass
class ResultatCandidat:
    nom: str
    pipeline: Pipeline                 # pipeline entraîné sur y / A
    meilleurs_parametres: dict
    cv_rmse: float                     # exprimé en € (échelle réelle)
    cv_r2: float
    test_rmse: float                   # exprimé en € (échelle réelle)
    test_mae: float                    # exprimé en € (échelle réelle)
    test_r2: float


@dataclass
class ResultatCible:
    cible: str
    candidats: dict[str, ResultatCandidat]
    meilleur: str
    n_train: int
    n_test: int
    nb_folds: int
    features_utilisees: list[str]

    @property
    def pipeline(self) -> Pipeline:
        """Pipeline final retenu (prédit la valeur unitaire pour A = 1)."""
        return self.candidats[self.meilleur].pipeline


def entraine_cible(
    df: pd.DataFrame,
    cible: str,
    candidats: list[Candidat] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> ResultatCible:
    """Entraîne et compare tous les candidats pour une cible, retient le meilleur.

    L'apprentissage s'effectue sur la cible unitaire `y / A`. Les scores de test
    et d'erreur sont reconvertis en euros réels (après multiplication par A)
    pour garantir une comparaison directe et honnête.
    """
    candidats = candidats if candidats is not None else candidats_par_defaut()
    X = preparer_features(df, cible)
    y_unitaire = df[cible] / df["A"]
    A_serie = df["A"]

    X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
        X, y_unitaire, A_serie, test_size=test_size, random_state=random_state
    )

    cv_splits = _nb_folds(len(X_train))
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    A_moyen_train = float(A_train.mean())

    resultats: dict[str, ResultatCandidat] = {}
    for cand in candidats:
        pipe = _pipeline(clone(cand.estimateur))
        if cand.grille:
            recherche = GridSearchCV(
                pipe,
                cand.grille,
                cv=kf,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )
            recherche.fit(X_train, y_train)
            meilleur_pipe = recherche.best_estimator_
            meilleurs_params = recherche.best_params_
            cv_rmse_unitaire = -recherche.best_score_
        else:
            meilleur_pipe = clone(pipe).fit(X_train, y_train)
            meilleurs_params = {}
            cv_rmse_unitaire = -cross_val_score(
                pipe, X_train, y_train, cv=kf, scoring="neg_root_mean_squared_error"
            ).mean()

        cv_r2 = cross_val_score(meilleur_pipe, X_train, y_train, cv=kf, scoring="r2").mean()

        # Prédiction sur le jeu de test reconvertie en € réels
        y_pred_euros = meilleur_pipe.predict(X_test) * A_test.to_numpy()
        y_test_euros = y_test.to_numpy() * A_test.to_numpy()

        resultats[cand.nom] = ResultatCandidat(
            nom=cand.nom,
            pipeline=meilleur_pipe,
            meilleurs_parametres=meilleurs_params,
            cv_rmse=float(cv_rmse_unitaire * A_moyen_train),
            cv_r2=float(cv_r2),
            test_rmse=float(root_mean_squared_error(y_test_euros, y_pred_euros)),
            test_mae=float(mean_absolute_error(y_test_euros, y_pred_euros)),
            test_r2=float(r2_score(y_test_euros, y_pred_euros)),
        )

    meilleur = min(resultats, key=lambda nom: resultats[nom].cv_rmse)
    return ResultatCible(
        cible=cible,
        candidats=resultats,
        meilleur=meilleur,
        n_train=len(X_train),
        n_test=len(X_test),
        nb_folds=cv_splits,
        features_utilisees=list(X.columns),
    )


def entraine_tout(
    df: pd.DataFrame,
    cibles: list[str] = CIBLES,
    candidats: list[Candidat] | None = None,
    **kwargs: Any,
) -> dict[str, ResultatCible]:
    """Entraîne les 4 cibles (ou un sous-ensemble)."""
    return {
        cible: entraine_cible(df, cible, candidats=candidats, **kwargs)
        for cible in cibles
    }


# --------------------------------------------------------------------------
# Prédiction (avec conditions aux limites actuarielles)
# --------------------------------------------------------------------------
def _appliquer_conditions_limites(
    cible: str, valeur: float, t: int, mp: int, n: int
) -> float:
    """Impose les propriétés mathématiques exactes aux bornes du contrat."""
    if cible == "reserve_annuelle" and (t <= 0 or t >= mp + n):
        return 0.0
    if cible == "reserve_unique" and t >= mp + n:
        return 0.0
    return max(0.0, valeur)


def predire_tout(
    resultats: dict[str, ResultatCible], params: dict
) -> dict[str, float]:
    """Prédit les 4 grandeurs en € par ML pour un jeu de paramètres."""
    df_params = pd.DataFrame([params])
    A = float(params["A"])
    t = int(params.get("t", 0))
    mp = int(params["mp"])
    n = int(params["n"])

    predictions = {}
    for cible, res in resultats.items():
        X_ligne = preparer_features(df_params, cible)[res.features_utilisees]
        val_unitaire = float(res.pipeline.predict(X_ligne)[0])
        val_euros = val_unitaire * A
        predictions[cible] = _appliquer_conditions_limites(cible, val_euros, t, mp, n)
    return predictions


def predire_profil_reserve(
    resultat: ResultatCible, params: dict, t_max: int
) -> np.ndarray:
    """Prédit par ML la courbe de réserve en € pour t = 0..t_max."""
    df_lignes = pd.DataFrame([{**params, "t": t} for t in range(t_max + 1)])
    X_lignes = preparer_features(df_lignes, resultat.cible)[resultat.features_utilisees]
    preds = resultat.pipeline.predict(X_lignes) * float(params["A"])

    mp = int(params["mp"])
    n = int(params["n"])
    return np.array([
        _appliquer_conditions_limites(resultat.cible, float(val), t, mp, n)
        for t, val in enumerate(preds)
    ])


# --------------------------------------------------------------------------
# Tableaux et courbes pour le rapport / l'UI
# --------------------------------------------------------------------------
def tableau_comparatif(resultats: dict[str, ResultatCible]) -> pd.DataFrame:
    """Tableau comparatif complet par (cible, modèle)."""
    lignes = []
    for cible, res in resultats.items():
        for nom, cand in res.candidats.items():
            lignes.append({
                "cible": cible,
                "modele": nom,
                "retenu": nom == res.meilleur,
                "cv_rmse": cand.cv_rmse,
                "cv_r2": cand.cv_r2,
                "test_rmse": cand.test_rmse,
                "test_mae": cand.test_mae,
                "test_r2": cand.test_r2,
                "hyperparametres": cand.meilleurs_parametres,
            })
    return pd.DataFrame(lignes)


def scores_resume(resultats: dict[str, ResultatCible]) -> dict[str, dict]:
    """Résumé compact pour affichage direct dans l'interface utilisateur."""
    resume = {}
    for cible, res in resultats.items():
        meilleur = res.candidats[res.meilleur]
        resume[cible] = {
            "modele": res.meilleur,
            "cv_rmse": meilleur.cv_rmse,
            "cv_r2": meilleur.cv_r2,
            "test_rmse": meilleur.test_rmse,
            "test_r2": meilleur.test_r2,
            "n_train": res.n_train,
            "n_test": res.n_test,
        }
    return resume


def importance_variables(resultat: ResultatCible) -> pd.Series | None:
    """Importance de chaque variable pour le modèle retenu (ou pour le meilleur
    candidat à base d'arbres si le modèle retenu n'expose pas `.feature_importances_`).
    """
    modele = resultat.pipeline.named_steps["model"]
    if not hasattr(modele, "feature_importances_"):
        arbres = [
            cand for cand in resultat.candidats.values()
            if hasattr(cand.pipeline.named_steps["model"], "feature_importances_")
        ]
        if not arbres:
            return None
        meilleur_arbre = min(arbres, key=lambda c: c.cv_rmse)
        modele = meilleur_arbre.pipeline.named_steps["model"]

    return pd.Series(
        modele.feature_importances_, index=resultat.features_utilisees
    ).sort_values(ascending=False)


def importance_variables_tout(resultats: dict[str, ResultatCible]) -> pd.DataFrame:
    """Tableau (cible x variable) des importances."""
    colonnes = {cible: importance_variables(res) for cible, res in resultats.items()}
    colonnes = {c: s for c, s in colonnes.items() if s is not None}
    return pd.DataFrame(colonnes).T


def courbe_apprentissage(
    pipeline: Pipeline,
    df: pd.DataFrame,
    cible: str,
    train_sizes: np.ndarray = np.linspace(0.3, 1.0, 6),
    cv: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Courbe d'apprentissage (RMSE train/validation en €) selon la taille du train."""
    X = preparer_features(df, cible)
    y_unitaire = df[cible] / df["A"]
    A_moyen = float(df["A"].mean())

    cv_eff = _nb_folds(len(X), cv)
    kf = KFold(n_splits=cv_eff, shuffle=True, random_state=random_state)

    tailles, scores_train, scores_val = learning_curve(
        clone(pipeline),
        X,
        y_unitaire,
        train_sizes=train_sizes,
        cv=kf,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    return pd.DataFrame({
        "taille_train": tailles,
        "rmse_train_moy": -scores_train.mean(axis=1) * A_moyen,
        "rmse_train_std": scores_train.std(axis=1) * A_moyen,
        "rmse_val_moy": -scores_val.mean(axis=1) * A_moyen,
        "rmse_val_std": scores_val.std(axis=1) * A_moyen,
    })


def etude_taille_dataset(
    generer_dataset,
    N_valeurs: list[int],
    cible: str = "prime_unique",
    candidat: Candidat | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Mesure les scores en fonction de la taille N du dataset généré."""
    candidat = candidat or Candidat("RandomForest", RandomForestRegressor(random_state=0))
    lignes = []
    for N in N_valeurs:
        df = generer_dataset(N, seed=seed)
        res = entraine_cible(df, cible, candidats=[candidat], random_state=seed)
        cand = res.candidats[candidat.nom]
        lignes.append({
            "N": N,
            "n_train": res.n_train,
            "n_test": res.n_test,
            "cv_rmse": cand.cv_rmse,
            "cv_r2": cand.cv_r2,
            "test_r2": cand.test_r2,
        })
    return pd.DataFrame(lignes)


# --------------------------------------------------------------------------
# Auto-contrôles
# --------------------------------------------------------------------------
if __name__ == "__main__":
    import actuarial
    import dataset

    df = dataset.generer_dataset(200, seed=42)
    print(f"Dataset : {len(df)} lignes\n")

    resultats = entraine_tout(df)

    print("=== Comparaison des modèles (toutes cibles) ===")
    tab = tableau_comparatif(resultats).drop(columns="hyperparametres")
    print(tab.sort_values(["cible", "cv_rmse"]).to_string(index=False))

    print("\n=== Modèle retenu par cible ===")
    for cible, info in scores_resume(resultats).items():
        print(
            f"  {cible:18s} -> {info['modele']:18s} "
            f"(CV RMSE={info['cv_rmse']:.3f}, CV R2={info['cv_r2']:.3f}, "
            f"test R2={info['test_r2']:.3f}, n_train={info['n_train']}, n_test={info['n_test']})"
        )

    exemple = dict(x=40, m=5, n=20, i=0.015, A=1000, mp=5, generation=1986, t=0)
    print(f"\n=== Prédiction ML vs actuariel pour {exemple} ===")
    pu, pa = actuarial.prix(
        exemple["x"], exemple["m"], exemple["n"], exemple["i"],
        exemple["A"], exemple["mp"], exemple["generation"]
    )
    va = actuarial.reserve(
        exemple["x"], exemple["m"], exemple["n"], exemple["i"],
        exemple["A"], exemple["mp"], exemple["generation"], exemple["t"], "annuelle"
    )
    vu = actuarial.reserve(
        exemple["x"], exemple["m"], exemple["n"], exemple["i"],
        exemple["A"], exemple["mp"], exemple["generation"], exemple["t"], "unique"
    )
    attendu = {
        "prime_unique": pu,
        "prime_annuelle": pa,
        "reserve_annuelle": va,
        "reserve_unique": vu,
    }
    pred = predire_tout(resultats, exemple)
    for cible in CIBLES:
        print(f"  {cible:18s} actuariel={attendu[cible]:10.2f}  ML={pred[cible]:10.2f}")

    print("\n=== Importance des variables (modèle à arbres associé) ===")
    for cible, imp in importance_variables_tout(resultats).iterrows():
        top3 = imp.dropna().sort_values(ascending=False).head(3)
        print(f"  {cible:18s} -> " + ", ".join(f"{var}={val:.2f}" for var, val in top3.items()))

    print("\n=== Étude de la taille du dataset (prime_unique, RandomForest simple) ===")
    etude = etude_taille_dataset(dataset.generer_dataset, [20, 50, 100, 150, 200])
    print(etude.to_string(index=False))
