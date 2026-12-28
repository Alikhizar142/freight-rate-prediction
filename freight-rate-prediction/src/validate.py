"""Validation. Each stage writes results/<stage>.csv.

    python src/validate.py rolling   # model and calendar choices, future months
    python src/validate.py tune      # random search on the rolling splits
    python src/validate.py signal    # is quote_signal safe to use?
    python src/validate.py kfold     # shuffled and city-grouped 5-fold
    python src/validate.py holdout   # Sep-Oct, run once choices are final

Everything except `holdout` sees January-August only.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold, ParameterSampler

from features import DATA, RESULTS, TypicalRate, build_features, load_train
from model import Baseline, RateModel

ROLLING = [(4, (5, 6)), (6, (7, 8))]  # train through month, test months
JOBS = 3  # parallel fits; keep low, each worker holds a copy of the data


def best_params() -> dict:
    path = RESULTS / "best_params.json"
    return json.loads(path.read_text()) if path.exists() else {}


def candidates() -> dict:
    p = best_params()
    return {
        "Baseline: median by band": Baseline(),
        "Ridge, no calendar": RateModel("ridge", calendar=None),
        "Boosting, no calendar": RateModel("boosting", p, calendar=None),
        "Ridge, trend held": RateModel("ridge"),
        "Ridge, trend extended": RateModel("ridge", calendar="linear"),
        "Boosting, trend held": RateModel("boosting", p),
        "Boosting, trend extended": RateModel("boosting", p, calendar="linear"),
        "Blend, trend held": RateModel("blend", p),
        "Blend, trend extended": RateModel("blend", p, calendar="linear"),
        "Boosting + quote_signal": RateModel("boosting", p, extra=["quote_signal"]),
    }


def score(model, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Dollar and percentage errors, with and without corrupted test rates."""
    predicted = model.fit(train).predict(test)
    actual = test["posted_rate"].to_numpy()
    error = np.abs(predicted - actual)
    ok = TypicalRate().fit(train).is_believable(test)
    return {
        "mae_clean": error[ok].mean(),
        "rmse_clean": np.sqrt((error[ok] ** 2).mean()),
        "mape_clean": (error / actual)[ok].mean(),
        "median_ape": np.median((error / actual)[ok]),
        "bias": np.median((predicted / actual)[ok]) - 1,
        "mae_all": error.mean(),
        "rmse_all": np.sqrt((error**2).mean()),
    }


def run(jobs) -> pd.DataFrame:
    """jobs: iterable of (labels, model, train, test)."""
    rows = Parallel(n_jobs=JOBS)(delayed(score)(m, a, b) for _, m, a, b in jobs)
    return pd.DataFrame([{**labels, **row} for (labels, *_), row in zip(jobs, rows)])


def rolling_splits(df):
    month = df["date"].dt.month
    for last, test_months in ROLLING:
        yield f"<= {last} -> {test_months}", df[month <= last], df[month.isin(test_months)]


def kfold_splits(df, k=5):
    for i, (a, b) in enumerate(KFold(k, shuffle=True, random_state=0).split(df)):
        yield "shuffled", i, df.iloc[a], df.iloc[b]
    # City-grouped: a test load touches a held-out city at either end, and no
    # training load touches any held-out city.
    cities = np.array(sorted(set(df["pickup"]) | set(df["delivery"])))
    for i, (_, held) in enumerate(KFold(k, shuffle=True, random_state=0).split(cities)):
        touches = df["pickup"].isin(cities[held]) | df["delivery"].isin(cities[held])
        yield "unseen cities", i, df[~touches], df[touches]


def rolling(df):
    out = run([({"model": n, "split": s}, m, a, b)
               for s, a, b in rolling_splits(df) for n, m in candidates().items()])
    out.to_csv(RESULTS / "rolling.csv", index=False)
    print(out.pivot(index="model", columns="split", values=["mae_clean", "median_ape", "bias"]).round(4))


def tune(df, n_iter=30):
    space = {
        "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1, 0.15],
        "max_iter": [200, 400, 700, 1000, 1500],
        "max_leaf_nodes": [8, 12, 16, 31, 63],
        "min_samples_leaf": [20, 50, 100, 200],
        "l2_regularization": [0, 0.1, 1, 10],
        "max_features": [0.5, 0.75, 1.0],
    }
    trials = [{}, *ParameterSampler(space, n_iter, random_state=0)]
    out = run([({"trial": i, "split": s, "params": json.dumps(p)}, RateModel("boosting", p), a, b)
               for i, p in enumerate(trials) for s, a, b in rolling_splits(df)])
    out.to_csv(RESULTS / "tune.csv", index=False)
    mean = out.groupby(["trial", "params"], as_index=False)[["mae_clean", "median_ape"]].mean()
    mean = mean.sort_values("mae_clean")
    print(mean.head(8).to_string(), "\ndefault:", mean[mean["trial"] == 0].to_string(header=False))
    choose(mean)


def choose(mean):
    """Simplest setting (fewest total leaves) within 1% of the best score."""
    near = mean[mean["mae_clean"] <= 1.01 * mean["mae_clean"].min()]
    parsed = near["params"].map(json.loads)
    leaves = parsed.map(lambda p: p.get("max_iter", 100) * p.get("max_leaf_nodes", 31))
    pick = near.loc[leaves.idxmin()]
    print("\nchosen:", pick.to_dict())
    (RESULTS / "best_params.json").write_text(pick["params"] + "\n")


def signal(df):
    """Is quote_signal safe? August is the labeled month that looks like Nov-Dec."""
    validation = build_features(pd.read_csv(DATA / "validation.csv"))
    both = pd.concat([df, validation])
    link = both.groupby(both["date"].dt.month).apply(
        lambda g: g["quote_signal"].corr(g["log_distance"], method="spearman"))
    print("correlation of quote_signal with distance by month\n", link.round(2).to_string())
    link.rename("corr_with_distance").to_csv(RESULTS / "signal_by_month.csv")
    month, models = df["date"].dt.month, candidates()
    names = ["Blend, trend held", "Boosting, trend held", "Boosting + quote_signal"]
    out = run([({"model": n, "test_month": m}, models[n], df[month < m], df[month == m])
               for m in (5, 6, 7, 8) for n in names])
    out.to_csv(RESULTS / "signal.csv", index=False)
    print(out.pivot(index="model", columns="test_month", values="mae_clean").round(2).to_string())


def kfold(df):
    names = ["Baseline: median by band", "Ridge, trend held", "Boosting, trend held",
             "Blend, trend held", "Boosting + quote_signal"]
    models = candidates()
    out = run([({"scheme": c, "fold": i, "model": n}, models[n], a, b)
               for c, i, a, b in kfold_splits(df) for n in names])
    out.to_csv(RESULTS / "kfold.csv", index=False)
    print(out.groupby(["scheme", "model"])[["mae_clean", "median_ape"]].agg(["mean", "std"]).round(4))


def holdout(df):
    month = df["date"].dt.month
    train, test = df[month <= 8], df[month >= 9]
    out = run([({"model": n}, m, train, test) for n, m in candidates().items()])
    out.to_csv(RESULTS / "holdout.csv", index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) == 2 else ""
    stages = {"rolling": rolling, "tune": tune, "signal": signal, "kfold": kfold, "holdout": holdout}
    if stage not in stages:
        sys.exit(__doc__)
    RESULTS.mkdir(exist_ok=True)
    data = load_train()
    if stage != "holdout":
        data = data[data["date"] < "2025-09-01"]
    stages[stage](data)
