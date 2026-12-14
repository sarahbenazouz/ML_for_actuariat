import pandas as pd
import matplotlib.pyplot as plt
from dataset import X_VALS, M_VALS, MP_VALS, N_VALS, I_VALS, A_VALS
from actuarial import reserve


df = pd.read_csv("dataset.csv")

# statistiques descriptives

stats = df.describe().T
print(stats)
stats.to_csv("stats_descriptives.csv")

# distribution des paramètres

params = {"x": X_VALS, "m": M_VALS, "mp": MP_VALS,
          "n": N_VALS, "i": I_VALS, "A": A_VALS}

fig, axes = plt.subplots(2, 4, figsize=(16, 7))
axes = axes.flatten()

for ax, (nom, valeurs) in zip(axes, params.items()):
    comptes = df[nom].value_counts().reindex(valeurs, fill_value=0)
    ax.bar([str(v) for v in valeurs], comptes.values)
    ax.axhline(len(df) / len(valeurs), color="red", linestyle="--", label="tirage équitable")
    ax.set_title(nom)
    ax.set_ylabel("nombre de contrats")

axes[6].hist(df["generation"], bins=15)
axes[6].set_title("generation")
axes[6].set_ylabel("nombre de contrats")

axes[7].axis("off")
axes[0].legend()
plt.tight_layout()
plt.savefig("distribution_parametres.png", dpi=150)
plt.show()

# distribution des primes et des réserves 
cibles = ["prime_unique", "prime_annuelle", "reserve_unique", "reserve_annuelle"]

fig, axes = plt.subplots(1, 4, figsize=(16, 4))

for ax, nom in zip(axes, cibles):
    ax.hist(df[nom], bins=30)
    ax.axvline(df[nom].mean(), color="red", linestyle="--", label="moyenne")
    ax.axvline(df[nom].median(), color="green", linestyle="--", label="médiane")
    ax.set_title(nom)
    ax.set_xlabel("€")
    ax.set_ylabel("nombre de contrats")

axes[0].legend()
plt.tight_layout()
plt.savefig("distribution_primes_reserves.png", dpi=150)
plt.show()

# influence des paramètres sur la prime unique 
parametres = ["x", "m", "mp", "n", "i", "A"]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for ax, nom in zip(axes, parametres):
    valeurs = sorted(df[nom].unique())
    groupes = [df.loc[df[nom] == v, "prime_unique"] for v in valeurs]
    ax.boxplot(groupes)
    ax.set_xticks(range(1, len(valeurs) + 1), [str(v) for v in valeurs])
    ax.set_yscale("log")
    ax.set_title(f"prime_unique selon {nom}")
    ax.set_ylabel("prime unique (€, échelle log)")

plt.tight_layout()
plt.savefig("influence_parametres.png", dpi=150)
plt.show()

# Matrice de corrélation
colonnes = ["x", "m", "mp", "n", "i", "A", "generation", "t",
            "prime_unique", "prime_annuelle", "reserve_unique", "reserve_annuelle"]
corr = df[colonnes].corr()
print(corr.round(2))

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(colonnes)), colonnes, rotation=45, ha="right")
ax.set_yticks(range(len(colonnes)), colonnes)
for a in range(len(colonnes)):
    for b in range(len(colonnes)):
        ax.text(b, a, f"{corr.iloc[a, b]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im)
ax.set_title("Matrice de corrélation")
plt.tight_layout()
plt.savefig("correlation.png", dpi=150)
plt.show()

#  Étape 5 : réserves en fonction de t 


# Graphique 1a : réserve unique et réserve annuelle côte à côte
avancement = df["t"] / (df["mp"] + df["n"])

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
axes[0].scatter(avancement, df["reserve_unique"] / df["prime_unique"], s=12, color="tab:blue")
axes[0].set_title("Réserve unique")
axes[1].scatter(avancement, df["reserve_annuelle"] / df["prime_unique"], s=12, color="tab:orange")
axes[1].set_title("Réserve annuelle")
for ax in axes:
    ax.set_xlabel("avancement du contrat  t / (m' + n)")
axes[0].set_ylabel("réserve / prime unique")
plt.tight_layout()
plt.savefig("reserves_dataset_cote_a_cote.png", dpi=150)
plt.show()

# Graphique 1b : un seul graphique, transparence + cercles vides
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(avancement, df["reserve_annuelle"] / df["prime_unique"], s=20,
           color="tab:orange", alpha=0.5, label="réserve annuelle")
ax.scatter(avancement, df["reserve_unique"] / df["prime_unique"], s=45,
           facecolors="none", edgecolors="tab:blue", label="réserve unique")
ax.set_xlabel("avancement du contrat  t / (m' + n)")
ax.set_ylabel("réserve / prime unique")
ax.set_title("Réserves du dataset selon l'avancement du contrat")
ax.legend()
plt.tight_layout()
plt.savefig("reserves_dataset.png", dpi=150)
plt.show()

# Graphique 2 : évolution complète de la réserve pour 3 contrats du dataset
exemples = df[(df["mp"] >= 10) & (df["m"] >= 5)].head(3)

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, (_, c) in zip(axes, exemples.iterrows()):
    p = dict(x=int(c["x"]), m=int(c["m"]), n=int(c["n"]), i=float(c["i"]),
             A=int(c["A"]), mp=int(c["mp"]), generation=int(c["generation"]))
    dates = range(0, p["mp"] + p["n"] + 1)
    ax.plot(dates, [reserve(**p, t=t, type_prime="unique") for t in dates], label="réserve unique")
    ax.plot(dates, [reserve(**p, t=t, type_prime="annuelle") for t in dates], label="réserve annuelle")
    ax.axvline(p["mp"], color="gray", linestyle="--", label="fin du différé")
    ax.set_title(f"x={p['x']}, m={p['m']}, m'={p['mp']}, n={p['n']}, A={p['A']}")
    ax.set_xlabel("t (années)")
    ax.set_ylabel("réserve (€)")
axes[0].legend()
plt.tight_layout()
plt.savefig("reserves_exemples.png", dpi=150)
plt.show()