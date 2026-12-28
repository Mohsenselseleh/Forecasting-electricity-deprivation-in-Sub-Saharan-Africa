"""Model zoo with one interface: fit(df) / predict(df) on the supervised table.

All models predict the deprivation *level* D(i,t). Models with target="delta"
learn the annual change D(i,t) - D(i,t-1) and add it back to the lag, which
keeps tree ensembles from being capped at the training range.
"""
from __future__ import annotations

import copy
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C

warnings.filterwarnings("ignore", category=UserWarning)
LAG = f"lag_{C.TARGET}"


def clip(p):
    return np.clip(p, 0.0, 100.0)


class Base:
    name = "base"
    family = "baseline"
    target = "level"
    needs_seq = False

    def __init__(self, feats: list[str] | None = None, **params):
        self.feats = feats
        self.params = params

    def clone(self, **params):
        m = copy.copy(self)
        m.params = {**self.params, **params}
        return m

    # y in the model's own space
    def _y(self, df):
        return (df[C.TARGET] - df[LAG]) if self.target == "delta" else df[C.TARGET]

    def _out(self, df, raw):
        return clip(df[LAG].to_numpy() + raw if self.target == "delta" else raw)

    def fit(self, df: pd.DataFrame):
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


# ------------------------------------------------------------------ baselines
class Persistence(Base):
    name = "Persistence"

    def predict(self, df):
        return clip(df[LAG].to_numpy())


class Drift(Base):
    """Random walk with country drift: last value + mean of last <=5 observed changes."""

    name = "Drift"

    def predict(self, df):
        return clip(df[LAG].to_numpy() + df["drift"].to_numpy())


class HistTrend(Base):
    name = "Historical trend"

    def predict(self, df):
        return clip(df["trend_pred"].fillna(df[LAG]).to_numpy())


class AR1(Base):
    name = "AR(1)"
    family = "statistical"

    def fit(self, df):
        self.m = LinearRegression().fit(df[[LAG]], df[C.TARGET])
        return self

    def predict(self, df):
        return clip(self.m.predict(df[[LAG]]))


# ------------------------------------------------------------------ ML
class SkModel(Base):
    family = "ml"

    def build(self):
        raise NotImplementedError

    def fit(self, df):
        self.m = self.build().fit(df[self.feats], self._y(df))
        return self

    def predict(self, df):
        return self._out(df, self.m.predict(df[self.feats]))


class RidgeM(SkModel):
    name = "Ridge"
    family = "statistical"
    grid = {"alpha": list(np.logspace(-4, 5, 19))}

    def build(self):
        return make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=self.params.get("alpha", 1.0))
        )

    def coefficients(self) -> pd.Series:
        return pd.Series(self.m[-1].coef_, index=self.feats)


class RF(SkModel):
    name = "Random Forest"
    grid = {"max_depth": [4, 8, None], "min_samples_leaf": [1, 5, 10]}

    def build(self):
        p = {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 5, **self.params}
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(random_state=C.SEED, n_jobs=-1, **p),
        )


class XGB(SkModel):
    name = "XGBoost"
    grid = {"max_depth": [2, 4, 6], "learning_rate": [0.03, 0.1], "n_estimators": [300, 600]}

    def build(self):
        p = {
            "n_estimators": 300, "max_depth": 4, "learning_rate": 0.03,
            "subsample": 0.8, "colsample_bytree": 0.8, **self.params,
        }
        return xgb.XGBRegressor(random_state=C.SEED, n_jobs=4, verbosity=0, **p)

    def shap_values(self, df) -> np.ndarray:
        booster = self.m.get_booster()
        dm = xgb.DMatrix(df[self.feats])
        return booster.predict(dm, pred_contribs=True)[:, :-1]  # TreeSHAP; last col = bias


class LGBM(SkModel):
    name = "LightGBM"
    grid = {"num_leaves": [7, 15, 31], "learning_rate": [0.03, 0.1], "n_estimators": [300, 600]}

    def build(self):
        p = {"n_estimators": 300, "max_depth": 5, "num_leaves": 15, "learning_rate": 0.03, **self.params}
        return lgb.LGBMRegressor(random_state=C.SEED, verbose=-1, min_child_samples=10, **p)


class MLP(SkModel):
    name = "MLP"
    family = "neural"
    grid = {"hidden_layer_sizes": [(64, 32, 16), (32, 16)], "alpha": [1e-3, 1e-2, 1e-1]}
    n_seeds = 5

    def fit(self, df):
        X, y = df[self.feats], self._y(df).to_numpy()
        self.mu, self.sd = y.mean(), y.std() + 1e-9
        p = {"hidden_layer_sizes": (64, 32, 16), "alpha": 0.01, **self.params}
        self.ms = [
            make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(),
                MLPRegressor(activation="relu", solver="adam", max_iter=2000, early_stopping=True,
                             n_iter_no_change=30, random_state=C.SEED + s, **p),
            ).fit(X, (y - self.mu) / self.sd)
            for s in range(self.n_seeds)
        ]
        return self

    def predict(self, df):
        raw = np.mean([m.predict(df[self.feats]) for m in self.ms], axis=0) * self.sd + self.mu
        return self._out(df, raw)


# ------------------------------------------------------------------ LSTM
class _Net(torch.nn.Module):
    def __init__(self, n_in, units=32, dropout=0.2, dense=16):
        super().__init__()
        self.lstm = torch.nn.LSTM(n_in, units, batch_first=True)
        self.head = torch.nn.Sequential(
            torch.nn.Dropout(dropout), torch.nn.Linear(units, dense), torch.nn.ReLU(), torch.nn.Linear(dense, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class LSTM(Base):
    """3-year sequences of the 14 lagged predictors (manuscript spec), seed ensemble."""

    name = "LSTM"
    family = "neural"
    needs_seq = True
    n_seeds = 5

    def set_sequences(self, sup: pd.DataFrame, seq_idx: np.ndarray):
        """Give the model access to the full supervised table to assemble windows."""
        self.sup, self.seq_idx = sup, seq_idx
        self.row_of = pd.Series(np.arange(len(sup)), index=sup.index)
        return self

    def _seq(self, df):
        rows = self.seq_idx[self.row_of.loc[df.index].to_numpy()]
        ok = (rows >= 0).all(1)
        X = np.zeros((len(df), rows.shape[1], len(self.feats)), dtype=np.float32)
        Z = ((self.sup[self.feats] - self.x_mu) / self.x_sd).fillna(0.0).to_numpy(np.float32)
        X[ok] = Z[rows[ok]]
        return X, ok

    # epochs is tuned by expanding-window CV like every other model's hyperparameters
    # (see Benchmark.tune); without it a 150-epoch LSTM overfits ~800 sequences badly.
    grid = {"epochs": [5, 10, 20, 40, 80, 150]}

    def _train(self, df, checkpoints, on_checkpoint=None):
        # standardise with training-row statistics; missing values become 0 (= training mean)
        self.x_mu = df[self.feats].mean()
        self.x_sd = df[self.feats].std().replace(0, 1)
        X, ok = self._seq(df)
        y = self._y(df).to_numpy(np.float32)
        X, y = X[ok], y[ok]
        self.y_mu, self.y_sd = y.mean(), y.std() + 1e-6
        yt = torch.tensor((y - self.y_mu) / self.y_sd)
        Xt = torch.tensor(X)
        last = max(checkpoints)
        self.nets = []
        snapshots = {e: [] for e in checkpoints}
        for s in range(self.n_seeds):
            torch.manual_seed(C.SEED + s)
            net = _Net(X.shape[2], **{k: v for k, v in self.params.items() if k in ("units", "dropout", "dense")})
            opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
            gen = torch.Generator().manual_seed(C.SEED + s)
            for ep in range(1, last + 1):
                net.train()
                perm = torch.randperm(len(Xt), generator=gen)
                for b in range(0, len(Xt), 64):
                    i = perm[b : b + 64]
                    opt.zero_grad()
                    loss = torch.nn.functional.mse_loss(net(Xt[i]), yt[i])
                    loss.backward()
                    opt.step()
                if ep in snapshots and on_checkpoint is not None:
                    net.eval()
                    snapshots[ep].append(on_checkpoint(net))
            net.eval()
            self.nets.append(net)
        return snapshots

    def fit(self, df):
        self._train(df, [self.params.get("epochs", 40)])
        return self

    def cv_path(self, train, valid, checkpoints):
        """Validation predictions at several epoch counts from a single training run per seed."""
        Xv, okv = None, None

        def score(net):
            nonlocal Xv, okv
            if Xv is None:
                Xv, okv = self._seq(valid)
            with torch.no_grad():
                return net(torch.tensor(Xv)).numpy()

        snaps = self._train(train, checkpoints, score)
        out = {}
        for e, preds in snaps.items():
            raw = np.mean(preds, axis=0) * self.y_sd + self.y_mu
            p = self._out(valid, raw.astype(float))
            p[~okv] = clip(valid[LAG].to_numpy()[~okv])
            out[e] = p
        return out

    def predict(self, df):
        X, ok = self._seq(df)
        with torch.no_grad():
            raw = np.mean([n(torch.tensor(X)).numpy() for n in self.nets], axis=0) * self.y_sd + self.y_mu
        out = self._out(df, raw.astype(float))
        # rows without a full 3-year history fall back to persistence (flagged in `covered`)
        out[~ok] = clip(df[LAG].to_numpy()[~ok])
        return out

    def covered(self, df):
        return self._seq(df)[1]


def delta(cls):
    """Variant of a model class that learns annual changes instead of levels."""
    return type(cls.__name__ + "Delta", (cls,), {"name": cls.name + " (Δ)", "target": "delta"})


def zoo(feats: list[str]) -> list[Base]:
    """Every model in the benchmark, in reporting order."""
    out = [Persistence(), Drift(), HistTrend(), AR1(), RidgeM(feats), delta(RidgeM)(feats)]
    for cls in (RF, XGB, LGBM, MLP, LSTM):
        out += [cls(feats), delta(cls)(feats)]
    return out
