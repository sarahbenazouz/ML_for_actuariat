"""Génère les figures et résultats chiffrés du rapport (partie dataset + ML).

Usage (depuis la racine du dépôt) :  python rapport/generer_figures.py
Sorties : rapport/figures/*.png et rapport/resultats.json
"""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import actuarial
import dataset
import ml

FIG = ROOT / "rapport" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLEU, ORANGE, GRIS, VERT = "#1F3A5F", "#E07B39", "#8A8F98", "#3B8E6B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 150})
NOMS = {"prime_unique": "Prime unique", "prime_annuelle": "Prime annuelle",
        "reserve_annuelle": "Réserve (prime annuelle)", "reserve_unique": "Réserve (prime unique)"}

df = dataset.generer_dataset(200, seed=42)
df_ref = dataset.generer_dataset(2000, seed=999)
out = {}

# ---------------- Dataset ----------------
desc = df.describe().T[["mean", "std", "min", "50%", "max"]]
out["dataset_describe"] = desc.round(3).reset_index().rename(columns={"index": "var"}).to_dict("records")

fig, ax = plt.subplots(2, 4, figsize=(10, 4.4))
for a, (c, titre) in zip(ax.ravel(), [("x", "Âge x"), ("m", "Nb primes m"), ("n", "Nb annuités n"),
                                      ("mp", "Différé m'"), ("i", "Taux i"), ("A", "Rente A"),
                                      ("generation", "Génération"), ("t", "Date t")]):
    vals = df[c]
    if c in ("generation", "t"):
        a.hist(vals, bins=12, color=BLEU)
    else:
        u = np.sort(vals.unique())
        cnt = vals.value_counts().reindex(u)
        a.bar(range(len(u)), cnt.values, color=BLEU)
        a.set_xticks(range(len(u)))
        a.set_xticklabels([f"{v:g}" for v in u], fontsize=7)
    a.set_title(titre, fontsize=9)
fig.suptitle("Dataset (N = 200) : distribution des paramètres", y=1.0)
fig.tight_layout(); fig.savefig(FIG / "dataset_parametres.png"); plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(10, 2.6))
for a, c in zip(ax, ml.CIBLES):
    v = df[c][df[c] > 0]
    a.hist(np.log10(v), bins=20, color=ORANGE)
    a.set_title(NOMS[c], fontsize=9); a.set_xlabel("log10(€)")
fig.tight_layout(); fig.savefig(FIG / "dataset_cibles.png"); plt.close(fig)
out["cibles_stats"] = {c: dict(moy=float(df[c].mean()), med=float(df[c].median()), max=float(df[c].max()),
                              part_nulles=float((df[c] == 0).mean())) for c in ml.CIBLES}

cols = ["x", "m", "n", "i", "A", "mp", "generation", "t"] + ml.CIBLES
corr = df[cols].corr(method="spearman")
fig, a = plt.subplots(figsize=(6.4, 5))
im = a.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
a.set_xticks(range(len(cols))); a.set_yticks(range(len(cols)))
a.set_xticklabels(cols, rotation=60, ha="right", fontsize=7); a.set_yticklabels(cols, fontsize=7)
a.grid(False)
for i in range(len(cols)):
    for j in range(len(cols)):
        a.text(j, i, f"{corr.values[i, j]:.1f}", ha="center", va="center", fontsize=5.5)
fig.colorbar(im, shrink=.8); a.set_title("Corrélations de Spearman")
fig.tight_layout(); fig.savefig(FIG / "dataset_correlations.png"); plt.close(fig)
out["corr_cibles"] = corr.loc[["x", "m", "n", "i", "A", "mp", "t"], ml.CIBLES].round(2).to_dict()

fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
ax[0].scatter(df["n"], df["prime_unique"] / df["A"], s=10, c=BLEU, alpha=.7)
ax[0].set_xlabel("n"); ax[0].set_ylabel("PU / A")
ax[1].scatter(df["x"] + df["mp"], df["prime_unique"] / df["A"], s=10, c=BLEU, alpha=.7)
ax[1].set_xlabel("âge de début de rente x + m'"); ax[1].set_ylabel("PU / A")
sc = ax[2].scatter(df["m"], df["prime_annuelle"] / df["A"], s=10, c=df["n"], cmap="viridis")
ax[2].set_xlabel("m"); ax[2].set_ylabel("P / A"); ax[2].set_yscale("log")
fig.colorbar(sc, ax=ax[2], label="n")
fig.tight_layout(); fig.savefig(FIG / "dataset_relations.png"); plt.close(fig)

# ---------------- ML ----------------
res = ml.entraine_tout(df)
tab = ml.tableau_comparatif(res)
out["tableau"] = tab.drop(columns="hyperparametres").round(4).to_dict("records")
out["hyperparams"] = {c: {"modele": r.meilleur, "params": {k: (list(v) if isinstance(v, tuple) else v)
                      for k, v in r.candidats[r.meilleur].meilleurs_parametres.items()}} for c, r in res.items()}
out["n_split"] = {"n_train": res["prime_unique"].n_train, "n_test": res["prime_unique"].n_test,
                  "folds": res["prime_unique"].nb_folds}
out["features"] = {c: r.features_utilisees for c, r in res.items()}
ev = ml.evaluer_hors_echantillon(res, df_ref)
out["hors_echantillon"] = ev.round(4).to_dict("records")

# comparaison R2 CV
modeles = list(res["prime_unique"].candidats)
fig, ax = plt.subplots(1, 4, figsize=(10, 2.8), sharey=True)
for a, c in zip(ax, ml.CIBLES):
    r2 = [res[c].candidats[m].cv_r2 for m in modeles]
    cols_ = [ORANGE if m == res[c].meilleur else BLEU for m in modeles]
    a.barh(modeles, np.clip(r2, 0, 1), color=cols_)
    a.set_xlim(0, 1); a.set_title(NOMS[c], fontsize=8.5); a.set_xlabel("R² (validation croisée)")
    for k, v in enumerate(r2):
        a.text(min(max(v, 0), .98) - .02, k, f"{v:.2f}", ha="right", va="center", color="white", fontsize=7)
ax[0].invert_yaxis()
fig.tight_layout(); fig.savefig(FIG / "ml_comparaison_modeles.png"); plt.close(fig)

# courbes d'apprentissage
fig, ax = plt.subplots(1, 4, figsize=(10, 2.8))
lc_out = {}
for a, c in zip(ax, ml.CIBLES):
    lc = ml.courbe_apprentissage(res[c].pipeline, df, c, train_sizes=np.linspace(0.2, 1.0, 7))
    a.plot(lc.taille_train, lc.rmse_train_moy, "o-", color=BLEU, label="train", ms=3)
    a.plot(lc.taille_train, lc.rmse_val_moy, "o-", color=ORANGE, label="validation", ms=3)
    a.fill_between(lc.taille_train, lc.rmse_val_moy - lc.rmse_val_std, lc.rmse_val_moy + lc.rmse_val_std,
                   color=ORANGE, alpha=.15)
    a.set_title(NOMS[c], fontsize=8.5); a.set_xlabel("taille du train"); a.set_yscale("log")
    lc_out[c] = lc.round(1).to_dict("records")
ax[0].set_ylabel("RMSE (€, A moyen)"); ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "ml_courbes_apprentissage.png"); plt.close(fig)
out["learning_curves"] = lc_out

# étude de N
Ns = [20, 50, 100, 150, 200]
etude = pd.concat([ml.etude_taille_dataset(dataset.generer_dataset, Ns, cible=c, df_ref=df_ref).assign(cible=c)
                   for c in ml.CIBLES])
out["etude_N"] = etude.round(4).to_dict("records")
fig, ax = plt.subplots(1, 2, figsize=(8, 2.9))
for c, col in zip(ml.CIBLES, [BLEU, ORANGE, VERT, GRIS]):
    e = etude[etude.cible == c]
    ax[0].plot(e.N, e.ref_r2, "o-", color=col, label=NOMS[c], ms=3)
    ax[1].plot(e.N, e.ref_err_rel * 100, "o-", color=col, ms=3)
ax[0].set_ylim(0.6, 1.0); ax[0].set_xlabel("N"); ax[0].set_ylabel("R² sur jeu indépendant"); ax[0].legend(fontsize=6.5)
ax[1].set_yscale("log"); ax[1].set_xlabel("N"); ax[1].set_ylabel("erreur relative médiane (%)")
fig.tight_layout(); fig.savefig(FIG / "ml_etude_N.png"); plt.close(fig)

# prédit vs réel sur jeu indépendant
fig, ax = plt.subplots(1, 4, figsize=(10, 2.9))
for a, c in zip(ax, ml.CIBLES):
    X = ml.preparer_features(df_ref, c)[res[c].features_utilisees]
    p = res[c].pipeline.predict(X) * df_ref["A"].to_numpy()
    a.scatter(df_ref[c], p, s=3, alpha=.3, color=BLEU)
    mx = max(df_ref[c].max(), p.max()); a.plot([0, mx], [0, mx], color=ORANGE, lw=1)
    a.set_title(NOMS[c], fontsize=8.5); a.set_xlabel("réel (€)")
ax[0].set_ylabel("prédit ML (€)")
fig.tight_layout(); fig.savefig(FIG / "ml_predit_vs_reel.png"); plt.close(fig)

# profil de réserve
ex = dict(x=40, m=10, n=20, i=0.015, A=1000, mp=10, generation=1986)
args = [ex[k] for k in ("x", "m", "n", "i", "A", "mp", "generation")]
tmax = ex["mp"] + ex["n"]
fig, ax = plt.subplots(1, 2, figsize=(8, 2.9))
for a, c, typ in zip(ax, ["reserve_annuelle", "reserve_unique"], ["annuelle", "unique"]):
    act = actuarial.reserves(*args, type_prime=typ)
    pu_ml = ml.predire_tout(res, {**ex, "t": 0})["prime_unique"]
    mlc = ml.predire_profil_reserve(res[c], ex, tmax, prime_unique_ml=pu_ml)
    a.plot(range(tmax + 1), act, color=BLEU, label="actuariel")
    a.plot(range(tmax + 1), mlc, "--", color=ORANGE, label="ML")
    a.set_title(NOMS[c], fontsize=9); a.set_xlabel("t (années)"); a.set_ylabel("€")
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "ml_profil_reserve.png"); plt.close(fig)

# exemple de prédiction
ex0 = {**ex, "t": 0}
act0 = {"prime_unique": actuarial.prix(*args)[0], "prime_annuelle": actuarial.prix(*args)[1],
        "reserve_annuelle": actuarial.reserve(*args, 0, "annuelle"), "reserve_unique": actuarial.reserve(*args, 0, "unique")}
exp_ = {**ex, "t": 12}
act12 = {"reserve_annuelle": actuarial.reserve(*args, 12, "annuelle"), "reserve_unique": actuarial.reserve(*args, 12, "unique")}
p0, p12 = ml.predire_tout(res, ex0), ml.predire_tout(res, exp_)
out["exemple"] = {"params": ex, "t0": {c: [act0[c], p0[c]] for c in ml.CIBLES},
                  "t12": {c: [act12[c], p12[c]] for c in act12}}

# importances
imp = ml.importance_variables_tout(res)
out["importances"] = {c: imp.loc[c].dropna().sort_values(ascending=False).head(5).round(3).to_dict() for c in imp.index}
json.dump(out, open(ROOT / "rapport" / "resultats.json", "w"), ensure_ascii=False, indent=1, default=float)
print("OK")
