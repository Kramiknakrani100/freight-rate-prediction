"""Loading and cleaning. Nothing here looks at the target except `rpm_log`."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, parse_dates=["date"])


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Mean market_index per date. It is a covariate, so unlabeled rows may contribute."""
    stacked = pd.concat([f[["date", "market_index"]] for f in frames])
    return stacked.groupby("date")["market_index"].mean()


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lon) per city; every city has a single fixed coordinate in the data."""
    parts = []
    for f in frames:
        for side in ("pickup", "delivery"):
            part = f[[side, f"{side}_lat", f"{side}_lon"]].drop_duplicates()
            parts.append(part.set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def clean(df: pd.DataFrame, market: pd.Series, median_weight: float) -> pd.DataFrame:
    """Repair features. Never drops a row, so it is safe for the scoring files."""
    out = df.copy()
    # Negative weights are sign errors: |weight| has the same distribution and the
    # same effect on price as the ordinary positive weights.
    out["weight"] = out["weight"].abs().fillna(median_weight)
    if "market_index" not in out:
        out["market_index"] = np.nan
    out["market_index"] = out["market_index"].fillna(out["date"].map(market))
    if out["market_index"].isna().any():
        raise ValueError("no market_index available for some dates")
    return out


def rpm_log(df: pd.DataFrame) -> pd.Series:
    """Model target: log of posted rate per mile."""
    return np.log(df["posted_rate"] / df["distance"])
