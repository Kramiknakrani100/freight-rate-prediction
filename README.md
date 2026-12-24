# Freight rate prediction

Predicts `posted_rate` for 12,000 November and December 2025 loads from ten months of labeled loads.
The original task text is in [docs/ASSESSMENT_README.md](docs/ASSESSMENT_README.md).

## Run

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

python -m src.validate   # backtests -> reports/backtest_results.csv
python -m src.predict    # trains on all labels -> validation_predictions.csv, data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m src.report     # figures and reports/report.pdf
```

## Results

Average of three forward folds, each scored on the two months after its training data:

| Model | MAE | MAPE | Median APE |
|---|---|---|---|
| Median $/mile table | $157 | 6.77% | 4.12% |
| Gradient boosting with `quote_signal` | $144 | 6.09% | 2.52% |
| Gradient boosting without it | $128 | 5.44% | 2.82% |
| **Final: structured ridge + boosted correction** | **$90** | **3.90%** | **1.33%** |

On loads touching cities removed from training, the final model has a MAE of $95 and a median APE of 1.33%.

## Main decisions

- **Forward-in-time validation.** The scoring loads come after the labeled ones, so a random split would mislead.
- **`quote_signal` is excluded.** Its correlation with rate per mile flips sign between months and is about zero in the scoring period.
- **Calendar effects are explicit.** Rates follow a trend and climb towards each quarter end. Trees cannot extrapolate either into December.
- **Unseen cities use a spatial surface.** Eight scoring cities never appear in training and borrow from their neighbours.
- **Corrupted labels are trimmed in training only.** About 1.4% of rates are roughly 2.5 to 6 times too high or too low.

## Layout

| Path | Purpose |
|---|---|
| `src/data.py` | Loading and cleaning |
| `src/model.py` | The model |
| `src/validate.py` | Backtests and reference models |
| `src/predict.py` | Final training and submission files |
| `src/report.py` | Figures and PDF report |
| `score.py` | Provided scorer, unchanged |
