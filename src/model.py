"""Freight rate model: robust structured regression + boosted residual correction.

log(rate / mile) = distance curve + equipment + weight + market index + weekday
                 + linear trend + quarter-end ramp + geography            (ridge)
                 + small non-linear correction                            (boosting)

The calendar terms live only in the linear part, because the scoring period lies after
the training period and tree models cannot extrapolate. `quote_signal` is deliberately
unused: it tracks rate-per-mile but its sign flips between months (see README).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import COORDS, rpm_log

EPOCH = pd.Timestamp("2025-01-01")
TRIM = 0.25  # |log residual| above this is a corrupted label (a ~x2.5+ or /2.5+ error)
RAMP_COLS = slice(13, 16)  # position of the ramp block inside the design matrix
RAMPS = [(k, p) for p in (1, 2) for k in (20, 25, 30, 35, 40, 45, 50)]


def ramp(date: pd.Series, k: float, p: float) -> np.ndarray:
    """0 for most of the quarter, rising to 1 on its last day, then resetting."""
    left = (date.dt.normalize() + pd.offsets.QuarterEnd(0) - date).dt.days
    return np.clip(1 - left / k, 0, None).to_numpy() ** p


class FreightRateModel:
    def __init__(self, boost: bool = True, seed: int = 0):
        self.boost, self.seed = boost, seed

    # ---------- design matrix ----------
    def _geo(self, lat, lon) -> np.ndarray:
        """Smooth spatial basis. Lets a city never seen in training borrow from neighbours."""
        d2 = ((np.asarray(lat)[:, None] - self.centers_[None, :, 0]) / 4.0) ** 2
        d2 = d2 + ((np.asarray(lon)[:, None] - self.centers_[None, :, 1]) / 6.0) ** 2
        return np.exp(-d2 / 2)

    @staticmethod
    def _ramp_block(df: pd.DataFrame, shape) -> np.ndarray:
        """Quarter-end ramp, with separate extra slopes for reefer and flatbed."""
        q = ramp(df["date"], *shape)
        return np.column_stack([q, q * df["equipment"].eq("Reefer"), q * df["equipment"].eq("Flatbed")])

    def _design(self, df: pd.DataFrame, ramp_shape) -> tuple[np.ndarray, np.ndarray]:
        z = np.log(df["distance"].to_numpy() / 1000)
        w = df["weight"].to_numpy() / 1e4 - 3
        mi = df["market_index"].to_numpy() - 1
        reefer = df["equipment"].eq("Reefer").to_numpy(float)
        flat = df["equipment"].eq("Flatbed").to_numpy(float)
        t = (df["date"] - EPOCH).dt.days.to_numpy() / 365
        dow = df["date"].dt.dayofweek.to_numpy()
        main = [np.ones(len(df)), z, z**2, z**3, 100 / df["distance"].to_numpy(),
                reefer, flat, w, w**2, w**3, mi, mi * z, t, *self._ramp_block(df, ramp_shape).T]
        main += [(dow == k).astype(float) for k in range(1, 7)]
        # Pickup and delivery effects are the same function of the city, so they share weights.
        geo = self._geo(df["pickup_lat"], df["pickup_lon"]) + self._geo(df["delivery_lat"], df["delivery_lon"])
        city = np.stack([df["pickup"].eq(c).to_numpy(float) + df["delivery"].eq(c).to_numpy(float)
                         for c in self.cities_], axis=1)
        X = np.column_stack(main + [geo, city])
        penalty = np.r_[np.full(len(main), 1e-3), np.full(geo.shape[1], 1.0), np.full(city.shape[1], 10.0)]
        return X, penalty

    # ---------- fitting ----------
    @staticmethod
    def _robust_ridge(X, y, penalty):
        keep = np.abs(y - np.median(y)) < 1.0
        for _ in range(8):
            A = X[keep]
            beta = np.linalg.solve(A.T @ A + np.diag(penalty), A.T @ y[keep])
            resid = y - X @ beta
            new = np.abs(resid) < TRIM
            if (new == keep).all():
                break
            keep = new
        return beta, resid, keep

    def fit(self, df: pd.DataFrame) -> "FreightRateModel":
        y = rpm_log(df).to_numpy()
        self.cities_ = sorted(set(df["pickup"]) | set(df["delivery"]))
        lat, lon = np.meshgrid(np.arange(26, 46, 4.0), np.arange(-122, -68, 6.0))
        self.centers_ = np.column_stack([lat.ravel(), lon.ravel()])

        best = None
        X, pen = self._design(df, RAMPS[0])
        for shape in RAMPS:  # ramp shape is chosen on the training rows only
            X[:, RAMP_COLS] = self._ramp_block(df, shape)
            beta, resid, keep = self._robust_ridge(X, y, pen)
            loss = (np.minimum(np.abs(resid), TRIM) ** 2).sum()
            if best is None or loss < best[0]:
                best = (loss, shape, beta, resid, keep)
        _, self.ramp_, self.beta_, resid, self.keep_ = best

        if self.boost:
            self.gbm_ = HistGradientBoostingRegressor(
                learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=100,
                l2_regularization=10, random_state=self.seed)
            self.gbm_.fit(self._static(df)[self.keep_], resid[self.keep_])
        return self

    @staticmethod
    def _static(df: pd.DataFrame) -> pd.DataFrame:
        """Residual-model inputs: load attributes only, nothing that encodes the date."""
        return df[["distance", "weight", *COORDS]].assign(
            reefer=df["equipment"].eq("Reefer"), flatbed=df["equipment"].eq("Flatbed")).astype(float)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X, _ = self._design(df, self.ramp_)
        log_rpm = X @ self.beta_
        if self.boost:
            log_rpm = log_rpm + self.gbm_.predict(self._static(df))
        return np.exp(log_rpm) * df["distance"].to_numpy()
