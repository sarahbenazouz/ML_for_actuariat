"""Tests rapides de la partie ML :  python -m pytest test_ml.py  (ou python test_ml.py)."""
import warnings
import numpy as np
import actuarial, dataset, ml
from ml import Candidat
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")
DF = dataset.generer_dataset(60, seed=1)
CAND = [Candidat("RegressionLineaire", LinearRegression())]


def test_features_primes_sans_t():
    assert "t" not in ml.preparer_features(DF, "prime_unique").columns
    assert "t" in ml.preparer_features(DF, "reserve_annuelle").columns


def test_entrainement_et_conditions_limites():
    res = ml.entraine_tout(DF, candidats=CAND, n_jobs=1)
    p = dict(x=40, m=5, n=10, i=0.01, A=100, mp=5, generation=1986)
    assert ml.predire_tout(res, {**p, "t": 0})["reserve_annuelle"] == 0.0
    assert ml.predire_tout(res, {**p, "t": 15})["reserve_unique"] == 0.0
    out = ml.predire_tout(res, {**p, "t": 0})
    assert out["reserve_unique"] == out["prime_unique"]      # V_0 = PU
    assert all(v >= 0 for v in out.values())


def test_proportionnalite_en_A():
    res = ml.entraine_tout(DF, cibles=["prime_unique"], candidats=CAND, n_jobs=1)
    p = dict(x=40, m=5, n=10, i=0.01, mp=5, generation=1986)
    a = ml.predire_tout(res, {**p, "A": 100})["prime_unique"]
    b = ml.predire_tout(res, {**p, "A": 400})["prime_unique"]
    assert abs(b / a - 4) < 1e-9


def test_parametres_invalides():
    res = ml.entraine_tout(DF, cibles=["prime_unique"], candidats=CAND, n_jobs=1)
    for bad in ({"x": 40}, dict(x=40, m=5, n=10, i=0.01, A=1, mp=5, generation=1986, t=-1)):
        try:
            ml.predire_tout(res, bad); raise AssertionError
        except ValueError:
            pass


def test_dataset_coherent_avec_actuariel():
    r = DF.iloc[0]
    pu, pa = actuarial.prix(int(r.x), int(r.m), int(r.n), r.i, r.A, int(r.mp), int(r.generation))
    assert np.isclose(pu, r.prime_unique) and np.isclose(pa, r.prime_annuelle)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("OK", k)
