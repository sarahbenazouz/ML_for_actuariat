"""
Rente viagère PAYABLE A TERME ECHU (fin d'année), TEMPORAIRE (n annuités au plus)
et DIFFEREE (m' ans), tarifée avec la table de mortalité générationnelle TGF05.

Notations (celles de l'énoncé)
    x    âge à la souscription                 n    nombre d'annuités
    m    nombre de primes (début d'année,      i    taux technique (ex. 0.015)
         de 0 à m-1, tant que l'assuré vit)    A    montant de la rente annuelle
    mp   m' = différé (en années)              generation = année de naissance

    v = 1/(1+i)     kpx = probabilité de survie k ans à l'âge x
                        = l(x+k) / l(x)   (table TGF05 de la génération)

Formules
    Les annuités sont versées aux dates m'+1, m'+2, ..., m'+n (fin d'année).

    Prime unique    PU = A * Σ_{k=m'+1}^{m'+n} v^k * kpx

    Annuité de primes (début d'année, m paiements)
                    ä  = Σ_{k=0}^{m-1} v^k * kpx

    Prime annuelle  P  = PU / ä                       (principe d'équivalence)

    Réserve (méthode prospective) à la date t, 0 <= t <= m'+n, pour un assuré
    vivant à l'âge x+t, calculée APRES le versement éventuel de l'annuité due
    en t et AVANT le paiement de la prime due en t :
        VA_t (prestations futures) = A * Σ_{k=max(m'+1,t+1)}^{m'+n} v^(k-t) * (k-t)p(x+t)
        VP_t (primes futures)      = Σ_{j=0}^{m-t-1} v^j * jp(x+t)        (0 si t >= m)
        Réserve prime annuelle  = VA_t - P * VP_t
        Réserve prime unique    = VA_t
    (Au contraire, à t = 0 la réserve "prime annuelle" vaut 0 : équivalence.)

Table
    tgf05.csv (colonnes generation;age;lx), générations 1900-2005, âges 0-120.
    Pour une génération g < 1996 la table n'est définie qu'à partir de l'âge 1996-g,
    donc un couple (x, generation) n'est valide que si 1996 - x <= generation <= 2005.
    Au-delà de 120 ans, la probabilité de survie est nulle.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

AGE_MAX = 120
GEN_MIN, GEN_MAX = 1900, 2005
ANNEE_BASE = 1996                      # la table démarre en 1996
_RACINE = Path(__file__).resolve().parent
# La table est à la racine du dépôt (data/ est ignoré par git) ; data/ reste accepté.
CHEMIN_TABLE = next((p for p in (_RACINE / "tgf05.csv", _RACINE / "data" / "tgf05.csv") if p.exists()),
                    _RACINE / "tgf05.csv")


class Prix(NamedTuple):
    prime_unique: float
    prime_annuelle: float


# --------------------------------------------------------------------------
# Table de mortalité
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def charger_table(chemin: str | Path = CHEMIN_TABLE) -> np.ndarray:
    """Matrice lx[generation - 1900, age] (NaN là où la table n'est pas définie)."""
    df = pd.read_csv(chemin, sep=";")
    lx = np.full((GEN_MAX - GEN_MIN + 1, AGE_MAX + 1), np.nan)
    lx[df["generation"].to_numpy() - GEN_MIN, df["age"].to_numpy()] = df["lx"].to_numpy()
    return lx


def age_min(generation: int) -> int:
    """Plus petit âge défini dans la table pour cette génération."""
    return max(0, ANNEE_BASE - generation)


def generations_possibles(x: int) -> range:
    """Générations valides pour un âge x (utile au générateur de dataset)."""
    return range(max(GEN_MIN, ANNEE_BASE - x), GEN_MAX + 1)


def couple_valide(x: int, generation: int) -> bool:
    return GEN_MIN <= generation <= GEN_MAX and x >= age_min(generation) and x <= AGE_MAX


# --------------------------------------------------------------------------
# Survie
# --------------------------------------------------------------------------
def _survie_vecteur(age: int, generation: int, kmax: int) -> np.ndarray:
    """Vecteur [kpx pour k = 0..kmax] pour un assuré d'âge `age`."""
    s = np.zeros(kmax + 1)
    if age > AGE_MAX:
        return s
    lx = charger_table()[generation - GEN_MIN]
    if not lx[age] > 0:
        return s
    ages = age + np.arange(kmax + 1)
    ok = ages <= AGE_MAX
    s[ok] = lx[ages[ok]] / lx[age]
    return s


def kpx(x: int, k: int, generation: int) -> float:
    """Probabilité qu'un individu d'âge x (génération donnée) survive k ans."""
    _verifier_age_generation(x, generation)
    return float(_survie_vecteur(x, generation, k)[k])


def esperance_vie(x: int, generation: int) -> float:
    """Espérance de vie résiduelle (abrégée) : Σ_{k>=1} kpx."""
    _verifier_age_generation(x, generation)
    return float(_survie_vecteur(x, generation, AGE_MAX - x)[1:].sum())


def _somme_actualisee(age: int, generation: int, i: float, k_debut: int, k_fin: int) -> float:
    """Σ_{k=k_debut}^{k_fin} v^k * kp(age) ; 0 si la plage est vide."""
    if k_fin < k_debut:
        return 0.0
    v = 1.0 / (1.0 + i)
    k = np.arange(k_debut, k_fin + 1)
    s = _survie_vecteur(age, generation, k_fin)
    return float(np.sum(v ** k * s[k]))

def combinaison_valide(m: int, n: int, mp: int) -> bool:
    """Règle du projet : les primes ne dépassent pas le différé, m <= m' + 1."""
    return m >= 1 and n >= 1 and mp >= 0 and m <= mp + 1
# --------------------------------------------------------------------------
# Validation des paramètres
# --------------------------------------------------------------------------
def _verifier_age_generation(x: int, generation: int) -> None:
    if not GEN_MIN <= generation <= GEN_MAX:
        raise ValueError(f"génération {generation} hors table ({GEN_MIN}-{GEN_MAX})")
    if not 0 <= x <= AGE_MAX:
        raise ValueError(f"âge {x} hors table (0-{AGE_MAX})")
    if x < age_min(generation):
        raise ValueError(
            f"couple (x={x}, génération={generation}) non défini dans la table : "
            f"il faut x >= {age_min(generation)} (soit génération >= {ANNEE_BASE - x})"
        )


def _verifier(x, m, n, i, A, mp, generation) -> None:
    _verifier_age_generation(x, generation)
    if not combinaison_valide(m, n, mp):
        raise ValueError(
            f"combinaison invalide (m={m}, n={n}, m'={mp}) : "
            "il faut m >= 1, n >= 1, m' >= 0 et m <= m' + 1"
        )
    if i <= -1:
        raise ValueError("taux technique i doit être > -1")
    if A < 0:
        raise ValueError("le montant de rente A doit être positif")


# --------------------------------------------------------------------------
# Primes
# --------------------------------------------------------------------------
def prime_unique(x, n, i, A, mp, generation) -> float:
    """PU = A * Σ_{k=m'+1}^{m'+n} v^k * kpx."""
    return A * _somme_actualisee(x, generation, i, mp + 1, mp + n)


def annuite_primes(x, m, i, generation) -> float:
    """ä = Σ_{k=0}^{m-1} v^k * kpx  (m primes payables en début d'année)."""
    return _somme_actualisee(x, generation, i, 0, m - 1)


def prix(x, m, n, i, A, mp, generation) -> Prix:
    """Prime unique et prime annuelle (payable m fois, début d'année).

    Renvoie un tuple nommé : `pu, p = prix(...)` ou `prix(...).prime_annuelle`.
    """
    _verifier(x, m, n, i, A, mp, generation)
    pu = prime_unique(x, n, i, A, mp, generation)
    p = pu / annuite_primes(x, m, i, generation)
    return Prix(pu, p)


# --------------------------------------------------------------------------
# Réserves
# --------------------------------------------------------------------------
def reserve(x, m, n, i, A, mp, generation, t, type_prime: str = "annuelle") -> float:
    """Réserve (prospective) à la date t, avant paiement de la prime due en t.

    type_prime : "annuelle" (m primes) ou "unique" (prime unique payée à l'émission).
    Vaut 0 pour t > m'+n (contrat terminé).
    """
    _verifier(x, m, n, i, A, mp, generation)
    if type_prime not in ("annuelle", "unique"):
        raise ValueError("type_prime doit valoir 'annuelle' ou 'unique'")
    if t < 0:
        raise ValueError("t doit être >= 0")
    if t > mp + n:
        return 0.0

    age_t = x + t
    # prestations futures : annuités aux dates k > t, ramenées à la date t
    k_debut = max(mp + 1 - t, 1)
    va = A * _somme_actualisee(age_t, generation, i, k_debut, mp + n - t)
    if type_prime == "unique":
        return va

    p = prix(x, m, n, i, A, mp, generation).prime_annuelle
    vp = _somme_actualisee(age_t, generation, i, 0, m - t - 1) if t < m else 0.0
    return va - p * vp


def reserves(x, m, n, i, A, mp, generation, type_prime: str = "annuelle") -> np.ndarray:
    """Réserves pour t = 0, 1, ..., m'+n."""
    return np.array([reserve(x, m, n, i, A, mp, generation, t, type_prime)
                     for t in range(mp + n + 1)])


# --------------------------------------------------------------------------
# Auto-contrôles
# --------------------------------------------------------------------------
if __name__ == "__main__":
    x, m, n, i, A, mp, g = 40, 2, 20, 0.015, 1000, 5, 1986
    pu, p = prix(x, m, n, i, A, mp, g)
    print(f"Cas test x={x} m={m} n={n} i={i} A={A} m'={mp} génération={g}")
    print(f"  prime unique   = {pu:.2f}")
    print(f"  prime annuelle = {p:.2f}   (ä = {annuite_primes(x, m, i, g):.4f})")
    print(f"  réserve t=0 (annuelle) = {reserve(x, m, n, i, A, mp, g, 0):.6f}  (attendu 0)")
    print(f"  réserve t=m'+n         = {reserve(x, m, n, i, A, mp, g, mp + n):.6f}  (attendu 0)")
    print(f"  réserve t=0 (unique)   = {reserve(x, m, n, i, A, mp, g, 0, 'unique'):.2f}  (= prime unique)")
    assert abs(reserve(x, m, n, i, A, mp, g, 0)) < 1e-8
    assert abs(reserve(x, m, n, i, A, mp, g, 0, "unique") - pu) < 1e-8
    assert abs(reserve(x, m, n, i, A, mp, g, mp + n)) < 1e-8
    print(f"  espérance de vie à 60 ans, génération 1966 : {esperance_vie(60, 1966):.2f} ans")
    for m_, mp_, n_ in [(10, 0, 5), (40, 5, 1)]:
        try:
            prix(40, m_, n_, 0.01, 100, mp_, 1986)
            raise AssertionError("combinaison invalide acceptée")
        except ValueError:
            pass
    print("Contrôles OK.")
