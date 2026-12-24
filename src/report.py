"""Draw the exploration figures and assemble reports/report.pdf.

    python -m src.report        (after src.validate, src.predict and score.py)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .data import ROOT, clean, daily_market_index, load, rpm_log
from .model import FreightRateModel

OUT = ROOT / "reports"
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 10.5})


def figures(train, valid, market) -> dict:
    med = train["weight"].abs().median()
    tr, va = clean(train, market, med), clean(valid, market, med)
    model = FreightRateModel(boost=False).fit(tr)
    keep, y = model.keep_, rpm_log(tr).to_numpy()

    # quote_signal against the model's rate-per-mile estimate, which exists for unlabeled months too
    corr = {}
    for d in (tr, va):
        est = pd.Series(np.log(model.predict(d) / d["distance"]), index=d.index)
        for m, g in d.groupby(d["date"].dt.month):
            corr[m] = g["quote_signal"].corr(est[g.index])
    fig, ax = plt.subplots(figsize=(7.2, 2.5), dpi=200)
    ax.bar(list(corr), list(corr.values()), color=BLUE, width=0.6)
    for m, c in corr.items():
        ax.annotate(f"{c:+.2f}", (m, c), xytext=(0, 3 if c >= 0 else -10), textcoords="offset points", ha="center", fontsize=8)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvspan(10.5, 12.5, color=GRID, alpha=0.5, lw=0, zorder=0)
    ax.text(11.5, 0.75, "scoring period", ha="center", color=MUTED)
    ax.set(ylim=(-1.2, 1.2), xticks=range(1, 13), ylabel="correlation",
           title="quote_signal vs. estimated rate per mile, by month of 2025")
    ax.set_xticklabels("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
    fig.tight_layout(); fig.savefig(OUT / "fig_quote_signal.png"); plt.close(fig)

    # Daily rate level after removing every load attribute, market index and weekday
    X, _ = model._design(tr, model.ramp_)
    resid = y - X @ model.beta_
    calendar = X[:, 12:14] @ model.beta_[12:14]  # trend + ramp
    daily = pd.DataFrame({"d": tr["date"], "v": calendar + resid, "f": calendar})[keep].groupby("d").mean()
    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=200)
    ax.plot(daily.index, 100 * daily["v"], ".", color=MUTED, ms=3.5, label="daily average of loads")
    ax.plot(daily.index, 100 * daily["f"], color=BLUE, lw=2, label="model: trend + quarter-end ramp")
    ax.set(ylabel="effect on rate (%)", title="What remains after load attributes, market index and weekday")
    ax.grid(axis="y", color=GRID, lw=0.7); ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig_calendar.png"); plt.close(fig)
    return {"corr": corr, "trimmed": int((~keep).sum()), "ramp": model.ramp_}


def table(rows, widths, bold_last=False):
    t = Table(rows, colWidths=[w * cm for w in widths])
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK)),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID))]))
    if bold_last:
        t.setStyle(TableStyle([("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold")]))
    return t


def main() -> None:
    train, valid = load("train_test.csv"), load("validation.csv")
    info = figures(train, valid, daily_market_index(train, valid))
    res = pd.read_csv(OUT / "backtest_results.csv")
    mean = res.groupby(["scheme", "model"], sort=False)[["MAE", "RMSE", "MAPE%", "MdAPE%"]].mean()
    fwd, cold, rnd = (mean.loc[s] for s in ("forward", "forward, unseen cities", "random 80/20 (contrast)"))
    final = "Structured ridge + GBM (final)"
    new = set(valid["pickup"]) | set(valid["delivery"])
    new -= set(train["pickup"]) | set(train["delivery"])
    n_new = (valid["pickup"].isin(new) | valid["delivery"].isin(new)).sum()

    st = getSampleStyleSheet()
    st["BodyText"].fontSize, st["BodyText"].leading = 9.5, 13
    P = lambda s: Paragraph(s, st["BodyText"])
    H = lambda s: Paragraph(s, st["Heading2"])
    B = lambda s: Paragraph(s, st["BodyText"], bulletText="\u2022")
    pic = lambda p, w, r: Image(str(p), width=w * cm, height=w * r * cm)

    head = ["Model", "MAE $", "RMSE $", "MAPE %", "Median APE %", "MAE $, unseen cities", "MAE $, random split"]
    rows = [[Paragraph(f"<b>{h}</b>", st["BodyText"]) for h in head]]
    for m in fwd.index:
        f = fwd.loc[m]
        rows.append([m, f"{f['MAE']:.0f}", f"{f['RMSE']:.0f}", f"{f['MAPE%']:.2f}", f"{f['MdAPE%']:.2f}",
                     f"{cold.loc[m, 'MAE']:.0f}", f"{rnd.loc[m, 'MAE']:.0f}"])
    folds = res[(res["model"] == final) & (res["scheme"] == "forward")]
    frows = [["Train on", "Test on", "Loads", "MAE $", "MAPE %", "Median APE %", "Median bias %"]]
    for (a, b), (_, r) in zip([("Jan-Apr", "May-Jun"), ("Jan-Jun", "Jul-Aug"), ("Jan-Aug", "Sep-Oct")], folds.iterrows()):
        frows.append([a, b, f"{r['n']:,}", f"{r['MAE']:.0f}", f"{r['MAPE%']:.2f}", f"{r['MdAPE%']:.2f}", f"{r['bias%']:+.2f}"])

    f, plain = fwd.loc[final], fwd.loc["GBM, no quote_signal"]
    story = [
        Paragraph("Freight rate prediction: validation report", st["Title"]),
        P(f"The final model predicts the two months after its training data with a median error of "
          f"<b>{f['MdAPE%']:.1f}%</b> and a mean absolute error of <b>${f['MAE']:.0f}</b> per load, against "
          f"${plain['MAE']:.0f} for a standard gradient-boosting model. It is a regression on log rate per mile "
          f"with explicit calendar terms, plus a small boosted correction."),
        H("1. How the data was split"),
        P("The labeled data covers January to October 2025 and the loads to score fall in November and December. "
          "The split therefore has to test forecasting, so I used three expanding-window folds. Each trains on the "
          "past and is scored on the next two months, the same horizon as the real task."),
        table(frows, [2.6, 2.6, 2, 2, 2.2, 2.8, 2.8]), Spacer(1, 6),
        P(f"The scoring file also contains {len(new)} cities that never appear in training, touching {n_new:,} of its "
          f"{len(valid):,} loads. Each fold is repeated with {len(new)} random cities removed from training and scored only on "
          "loads touching them. Weight imputation, outlier trimming and the ramp shape are fitted on the training side "
          "only. Test folds keep every row, including corrupted labels."),
        H("2. Results"),
        table(rows, [5.0, 1.6, 1.7, 1.8, 2.1, 2.5, 2.4], bold_last=True), Spacer(1, 6),
        P("The first four columns average the three forward folds. The last column shows why a shuffled split would mislead: "
          "it ranks the model using <font face='Courier'>quote_signal</font> first, although that column makes real "
          "forecasts worse. RMSE is similar for all models because about 1.4% of labels are corrupted and dominate it."),
        H("3. Data-quality findings"),
        KeepTogether([B(f"<b>quote_signal is unreliable and was excluded.</b> It follows rate per mile almost perfectly, but the sign "
          f"flips between months, and in August it carries nothing. In November and December its correlation with "
          f"estimated rates is {info['corr'][11]:+.2f} and {info['corr'][12]:+.2f}, so it offers no usable information there."),
        pic(OUT / "fig_quote_signal.png", 15.5, 2.5 / 7.2)]),
        B(f"<b>Corrupted rates.</b> {info['trimmed']} training labels ({100 * info['trimmed'] / len(train):.1f}%) sit far from an otherwise "
          "tight fit, at roughly 2.5 to 6 times too high or too low. They are trimmed from fitting, never from evaluation."),
        B(f"<b>Negative weights.</b> {(train['weight'] < 0).sum()} training and {(valid['weight'] < 0).sum()} scoring rows. Their absolute "
          "values match normal weights in distribution and price effect, so I treat them as sign errors."),
        B(f"<b>Missing values.</b> Weight ({train['weight'].isna().sum()} training, {valid['weight'].isna().sum()} scoring rows) takes the "
          f"training median. Market index ({train['market_index'].isna().sum()} and {valid['market_index'].isna().sum()} rows) takes the "
          "average of the other loads on the same day."),
        H("4. Why this model"),
        KeepTogether([P("After removing load attributes, market index and weekday, the daily rate level follows a steady upward trend and "
          "climbs over the last weeks of each quarter before resetting. Trees cannot extend a trend or recognise that "
          "December closes a quarter, so these effects are explicit regression terms. The ramp is allowed to differ by "
          "equipment because it is strongest for flatbeds."),
        pic(OUT / "fig_calendar.png", 15.5, 2.6 / 7.2)]),
        P("City effects are nearly identical for pickup and delivery and vary smoothly on the map. Sharing one spatial "
          "surface between both ends lets the model price unseen cities from their neighbours. The boosted "
          "correction sees load attributes only and adds a small gain."),
        KeepTogether([H("5. December prediction chart"),
        pic(ROOT / "scorer_results" / "candidate_december.png", 16.5, 640 / 1920),
        P("The load is fixed and only the date changes. The weekly wave comes from the market index and weekday, and the "
          "overall climb from the quarter-end ramp and trend. The December sheet has no market index, so each day uses the "
          "average of that date's loads in <font face='Courier'>validation.csv</font>.")]),
        H("6. Limitations"),
        B("The Q4 ramp is assumed to resemble the three observed ones. Holiday effects cannot be learned from "
          "January to October data and are not modelled."),
        B("The model structure was chosen after exploring all ten labeled months, so the backtest errors are "
          "probably slightly optimistic. The parameters themselves were fitted on past data only."),
        B("Corrupted labels cannot be predicted from the features. If the scoring labels contain them at the same rate, "
          "they will dominate RMSE and inflate MAE and MAPE."),
    ]
    SimpleDocTemplate(str(OUT / "report.pdf"), pagesize=A4, leftMargin=1.9 * cm, rightMargin=1.9 * cm,
                      topMargin=1.5 * cm, bottomMargin=1.5 * cm, title="Freight rate prediction: validation report").build(story)
    print("Wrote reports/report.pdf")


if __name__ == "__main__":
    main()
