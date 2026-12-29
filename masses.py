"""Reading the tables, the liquid-drop fit, features and models."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

SEED = 0
MAGIC = np.array([8, 20, 28, 50, 82, 126, 184])


def read_ame(path, year):
    """Return measured nuclei with Z, N >= 8. Energies in MeV."""
    # the binding energy column moved a little between the two tables
    b = slice(54, 67) if year == 2020 else slice(52, 63)
    rows = []
    for line in open(path).read().splitlines():
        try:
            N, Z, A = int(line[4:9]), int(line[9:14]), int(line[14:19])
        except ValueError:
            continue                      # header line
        text = line[b]
        if "#" in text or "*" in text:    # '#' = estimated, not measured
            continue
        if Z >= 8 and N >= 8:
            rows.append((Z, N, A, float(text) * A / 1000))
    return pd.DataFrame(rows, columns=["Z", "N", "A", "BE"])


# ---------- baseline: liquid drop ----------
def drop_terms(d):
    Z, N, A = (d[c].to_numpy(float) for c in "ZNA")
    pair = ((Z % 2 == 0) & (N % 2 == 0)) * 1.0 - ((Z % 2 == 1) & (N % 2 == 1))
    return np.column_stack([A, -A**(2/3), -Z*(Z-1)/A**(1/3),
                            -(N-Z)**2/A, pair/np.sqrt(A)])


def fit_drop(d):
    return np.linalg.lstsq(drop_terms(d), d["BE"], rcond=None)[0]


# ---------- ML on what the liquid drop gets wrong ----------
def features(d):
    Z, N = d["Z"].to_numpy(), d["N"].to_numpy()
    dist = lambda n: np.abs(n[:, None] - MAGIC).min(axis=1)
    return np.column_stack([Z, N, Z + N, N - Z, (N - Z) / (Z + N),
                            dist(Z), dist(N), Z % 2, N % 2]).astype(float)


def ridge():
    return make_pipeline(StandardScaler(), PolynomialFeatures(3),
                         StandardScaler(), RidgeCV(np.logspace(-3, 4, 15)))


def trees():
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                         min_samples_leaf=10, random_state=SEED)


class Model:
    """Liquid drop, plus an ML correction if one is given."""
    def __init__(self, ml=None):
        self.ml = ml

    def fit(self, d):
        self.coef = fit_drop(d)           # fitted on training nuclei only
        if self.ml is not None:
            self.ml.fit(features(d), d["BE"] - drop_terms(d) @ self.coef)
        return self

    def predict(self, d):
        out = drop_terms(d) @ self.coef
        return out if self.ml is None else out + self.ml.predict(features(d))


MODELS = {"liquid drop": lambda: Model(),
          "+ ridge": lambda: Model(ridge()),
          "+ boosted trees": lambda: Model(trees())}


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b))**2)))
