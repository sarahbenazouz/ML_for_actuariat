from __future__ import annotations

import random

import pandas as pd

from actuarial import combinaison_valide, generations_possibles, prix, reserve

X_VALS  = [20, 30, 40, 50, 60]
M_VALS  = [1, 5, 10, 20, 30, 40]
MP_VALS = [0, 1, 5, 10, 20, 30, 40]
N_VALS  = [1, 5, 10, 20, 30, 40]
I_VALS  = [0, 0.005, 0.01, 0.015, 0.02, 0.025]
A_VALS  = [50, 100, 200, 400, 800, 1000, 2000]


def tirer_parametres(rng: random.Random) -> dict:
    """Tire un jeu de paramètres valide (rejet jusqu'à validité)."""
    while True:
        x, m, mp, n = (rng.choice(X_VALS), rng.choice(M_VALS),
                       rng.choice(MP_VALS), rng.choice(N_VALS))
        if not combinaison_valide(m, n, mp):
            continue
        g = rng.choice(list(generations_possibles(x)))
        return dict(x=x, m=m, n=n, i=rng.choice(I_VALS),
                    A=rng.choice(A_VALS), mp=mp, generation=g)


def generer_dataset(N: int, seed: int | None = None) -> pd.DataFrame:
    """N lignes : paramètres, primes et réserves (t tiré dans 0..m'+n)."""
    rng = random.Random(seed)
    lignes = []
    for _ in range(N):
        p = tirer_parametres(rng)
        pu, pa = prix(**p)
        t = rng.randint(0, p["mp"] + p["n"])
        lignes.append({
            **p,
            "t": t,
            "prime_unique": pu,
            "prime_annuelle": pa,
            "reserve_annuelle": reserve(**p, t=t, type_prime="annuelle"),
            "reserve_unique": reserve(**p, t=t, type_prime="unique"),
        })
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    df = generer_dataset(200, seed=42)
    print(df.describe().T)
