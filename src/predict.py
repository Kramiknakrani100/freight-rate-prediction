"""Train on all labeled data, then write both submission files.

    python -m src.predict
"""
from __future__ import annotations

import pandas as pd

from .data import DATA, ROOT, city_coordinates, clean, daily_market_index, load
from .model import FreightRateModel


def main() -> None:
    train, valid = load("train_test.csv"), load("validation.csv")
    market = daily_market_index(train, valid)
    median_weight = train["weight"].abs().median()
    model = FreightRateModel().fit(clean(train, market, median_weight))
    print(f"ramp shape (days, power): {model.ramp_}; trimmed labels: {(~model.keep_).sum()} of {len(train)}")

    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    pred = pd.Series(model.predict(clean(valid, market, median_weight)), index=valid["load_id"])
    template["predicted_rate"] = template["load_id"].map(pred).round(2)
    assert template["predicted_rate"].notna().all()
    template.to_csv(ROOT / "validation_predictions.csv", index=False)

    # The December sheet has no coordinates or market_index: look up the city coordinates,
    # and let clean() fill market_index with that day's mean over the validation loads.
    path = DATA / "december_chart_inputs.csv"
    sheet = pd.read_csv(path)
    dec = sheet.assign(date=pd.to_datetime(sheet["date"]))
    coords = city_coordinates(train, valid)
    for side in ("pickup", "delivery"):
        dec[f"{side}_lat"] = dec[side].map(coords["lat"])
        dec[f"{side}_lon"] = dec[side].map(coords["lon"])
    sheet["predicted_rate"] = model.predict(clean(dec, market, median_weight)).round(2)
    sheet.to_csv(path, index=False)
    print("Wrote validation_predictions.csv and data/december_chart_inputs.csv")


if __name__ == "__main__":
    main()
