"""Train on all of January-October, save the model, write both prediction files.

    python src/predict.py
"""
from __future__ import annotations

import joblib
import pandas as pd

from features import DATA, ROOT, build_features, load_train
from model import RateModel
from validate import best_params

# Final choices, made on January-August in validate.py.
FINAL = dict(kind="blend", calendar="hold")
MODEL_PATH = ROOT / "models" / "rate_model.joblib"


def december_features(chart: pd.DataFrame, train: pd.DataFrame, validation: pd.DataFrame):
    """The chart file has no coordinates or market_index, so add them.

    Coordinates come from the city's (constant) entry in the training data;
    market_index is the median over that day's validation loads.
    """
    out = chart.drop(columns="predicted_rate")
    for end in ("pickup", "delivery"):
        cities = train.drop_duplicates(end).set_index(end)
        for axis in ("lat", "lon"):
            out[f"{end}_{axis}"] = out[end].map(cities[f"{end}_{axis}"])
    daily = validation.groupby("date")["market_index"].median()
    out["market_index"] = pd.to_datetime(out["date"]).map(daily)
    return build_features(out)


def main() -> None:
    train = load_train()
    validation = build_features(pd.read_csv(DATA / "validation.csv"))
    model = RateModel(params=best_params(), **FINAL).fit(train)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)

    predicted = pd.Series(model.predict(validation), index=validation["load_id"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    template["predicted_rate"] = template["load_id"].map(predicted).round(2)
    template.to_csv(ROOT / "validation_predictions.csv", index=False)

    path = DATA / "december_chart_inputs.csv"
    chart = pd.read_csv(path)
    chart["predicted_rate"] = model.predict(december_features(chart, train, validation)).round(2)
    chart.to_csv(path, index=False)

    c = model.calendar_
    print(f"market_index slope {c.market_slope_:.3f}, quarter-end ramp {c.ramp_:.3f}, "
          f"trend per year {c.trend_per_year_:.3f}")
    print(template["predicted_rate"].describe().round(2).to_string())
    print(chart[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
