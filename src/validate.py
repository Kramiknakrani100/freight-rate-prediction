"""Backtests that imitate the real task: predict the two months after training ends.

    python -m src.validate
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import COORDS, ROOT, clean, daily_market_index, load, rpm_log
from .model import FreightRateModel

FOLDS = [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]
N_COLD = 8  # validation.csv has 8 cities that never occur in training


class PlainGBM:
    """Reference: generic boosted trees with calendar features."""

    def __init__(self, signal: bool):
        self.signal = signal

    def _x(self, df):
        x = df[["distance", "weight", "market_index", *COORDS]].copy()
        x["equipment"] = df["equipment"].map({"Dry Van": 0, "Reefer": 1, "Flatbed": 2})
        x["doy"], x["dow"], x["day"] = df["date"].dt.dayofyear, df["date"].dt.dayofweek, df["date"].dt.day
        if self.signal:
            x["quote_signal"] = df["quote_signal"]
        return x

    def fit(self, df):
        self.m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=500, learning_rate=0.06, random_state=0)
        self.m.fit(self._x(df), rpm_log(df))
        return self

    def predict(self, df):
        return np.exp(self.m.predict(self._x(df))) * df["distance"].to_numpy()


class MedianRPM:
    """Reference: median rate per mile by equipment and distance band."""

    BINS = [0, 100, 150, 250, 400, 600, 1000, 1500, 2000, 2500, 1e9]

    def _key(self, df):
        return df["equipment"] + pd.cut(df["distance"], self.BINS, labels=False).astype(str)

    def fit(self, df):
        self.t = (df["posted_rate"] / df["distance"]).groupby(self._key(df)).median()
        return self

    def predict(self, df):
        return (self._key(df).map(self.t) * df["distance"]).to_numpy()


MODELS = {
    "Median $/mile table": MedianRPM,
    "GBM + quote_signal": lambda: PlainGBM(True),
    "GBM, no quote_signal": lambda: PlainGBM(False),
    "Structured ridge": lambda: FreightRateModel(boost=False),
    "Structured ridge + GBM (final)": FreightRateModel,
}


def metrics(y, p) -> dict:
    e, ape = p - y, np.abs(p / y - 1)
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e**2).mean()), "MAPE%": 100 * ape.mean(),
            "MdAPE%": 100 * np.median(ape), "bias%": 100 * np.median(p / y - 1)}


def prepare(train, test, market):
    """The weight median comes from the training side of the split only."""
    med = train["weight"].abs().median()
    return clean(train, market, med), clean(test, market, med)


def run(tag, fold, train, test, market) -> list[dict]:
    tr, te = prepare(train, test, market)
    y = te["posted_rate"].to_numpy()
    return [{"scheme": tag, "fold": fold, "model": name, "n": len(te), **metrics(y, make().fit(tr).predict(te))}
            for name, make in MODELS.items()]


def splits(df):
    cities = np.array(sorted(df["pickup"].unique()))
    for i, (start, end) in enumerate(FOLDS):
        train = df[df["date"] < start]
        test = df[(df["date"] >= start) & (df["date"] < end)]
        yield "forward", start[:7], train, test
        # Cold start: remove 8 cities from training, score only future loads touching them.
        cold = set(np.random.default_rng(i).choice(cities, N_COLD, replace=False))
        hit = lambda f: f["pickup"].isin(cold) | f["delivery"].isin(cold)
        yield "forward, unseen cities", start[:7], train[~hit(train)], test[hit(test)]
    # Shown only as a contrast: a shuffled split hides both drift and the quote_signal flip.
    idx = np.random.default_rng(0).permutation(len(df))
    cut = int(0.8 * len(df))
    yield "random 80/20 (contrast)", "-", df.iloc[idx[:cut]], df.iloc[idx[cut:]]


def main() -> None:
    df = load("train_test.csv")
    market = daily_market_index(df)
    with parallel_config(backend="loky", inner_max_num_threads=2):  # avoid oversubscribing the CPU
        jobs = Parallel(n_jobs=4)(delayed(run)(*s, market) for s in splits(df))
    res = pd.DataFrame([row for job in jobs for row in job])
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "backtest_results.csv", index=False, float_format="%.4f")
    cols = ["MAE", "RMSE", "MAPE%", "MdAPE%", "bias%"]
    print(res.round(3).to_string(index=False))
    print(res.groupby(["scheme", "model"], sort=False)[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
