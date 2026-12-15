# ActuarAI – ML for actuariat

Projet IMAFA 2026-2027 : tarification et réserves d'une **rente viagère à terme échu, temporaire (n annuités au plus) et différée (m' ans)**, avec la table de mortalité générationnelle **TGF05**. Le logiciel compare la **formule actuarielle exacte** à des **modèles de Machine Learning** entraînés sur un dataset généré aléatoirement.

## Contenu

| Fichier | Rôle |
|---|---|
| `app.py` | interface Streamlit (calcul actuariel, génération du dataset, estimations ML) |
| `actuarial.py` | formules : prime unique, prime annuelle, réserves |
| `dataset.py` | génération aléatoire du dataset (N de 1 à 200) |
| `ml.py` | partie Machine Learning : pré-traitement, 6 modèles comparés, réglage, scores, prédiction |
| `analysedataset.py` | statistiques et graphiques du dataset (lit `dataset.csv`) |
| `test_ml.py` | tests rapides de la partie ML |
| `rapport/generer_figures.py` | régénère les figures et chiffres du rapport (`rapport/figures/`, `rapport/resultats.json`) |
| `tgf05.csv` | table de mortalité TGF05 (colonnes `generation;age;lx`) |
| `guide_utilisateur.txt` | guide de lancement détaillé |

## Installation et lancement

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py       # ouvre http://localhost:8501
```

## Utilisation de l'interface

1. **Calcul actuariel** : saisir x, m', m, n, i, A et la génération dans la barre latérale ; lecture des primes et des réserves (curseur sur la date t).
2. **Génération du dataset** : choisir N (1 à 200), générer, télécharger en CSV.
3. **Estimations ML** (N ≥ 20) : entraîner et comparer les modèles, puis comparer prédictions ML et valeurs actuarielles, avec les scores (RMSE, MAE, R²). L'entraînement dure environ une minute pour N = 200.

## Partie Machine Learning (`ml.py`)

- **Cibles** : `prime_unique`, `prime_annuelle`, `reserve_annuelle`, `reserve_unique`.
- **Pré-traitement** : normalisation par la rente A (cible y/A), cible en log pour les primes, variables dérivées (âge atteint, durée restante, facteurs d'actualisation…), standardisation.
- **Modèles** : régression linéaire, arbre, forêt aléatoire, gradient boosting, k plus proches voisins, réseau de neurones (MLP). Réglage par `GridSearchCV` (validation croisée), choix par RMSE de validation croisée.
- **Contraintes actuarielles** : V₀ = 0 (prime annuelle), V₀ = prime unique (prime unique), V = 0 à partir de t = m'+n.
- **Résultats** (N = 200, jeu indépendant de 2000 contrats) : R² > 0,99 sur les primes, > 0,97 sur les réserves ; la réserve en prime annuelle est la cible la plus difficile (voir le rapport).

API principale : `entraine_tout(df)`, `predire_tout(resultats, params)`, `predire_profil_reserve`, `tableau_comparatif`, `scores_resume`, `courbe_apprentissage`, `etude_taille_dataset`, `evaluer_hors_echantillon`.

## Tests et vérifications

```bash
python actuarial.py     # auto-contrôles actuariels (V0 = 0, V_{m'+n} = 0, V0 = PU)
python test_ml.py       # tests de la partie ML
python ml.py            # comparaison complète des modèles (~1 min)
python rapport/generer_figures.py   # figures du rapport (~2 min)
```

## Hypothèses

- Rente de montant A versée aux dates m'+1, …, m'+n ; primes en début d'année aux dates 0, …, m−1.
- Contrainte du projet : m ≤ m'+1.
- La table TGF05 démarre en 1996 : un couple (x, génération) est valide si x ≥ 1996 − génération ; survie nulle au-delà de 120 ans.
