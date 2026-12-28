"""The rate models: a boosted-tree or Ridge learner on log rate per mile."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    PolynomialFeatures,
    SplineTransformer,
    StandardScaler,
)

from features import COORDS, FEATURES, TypicalRate


def make_ridge(alpha: float = 1.0, extra: tuple[str, ...] = ()):
    """Smooth distance curve per equipment type, city effects, map surface."""
    distance_by_equipment = make_pipeline(
        ColumnTransformer(
            [
                ("curve", SplineTransformer(n_knots=8, include_bias=False), ["log_distance"]),
                ("flags", "passthrough", ["is_flatbed", "is_reefer"]),
            ]
        ),
        PolynomialFeatures(2, interaction_only=True, include_bias=False),
    )
    columns = [
        ("distance", distance_by_equipment, ["log_distance", "is_flatbed", "is_reefer"]),
        (
            "weight",
            make_pipeline(SimpleImputer(strategy="median"), SplineTransformer(n_knots=5)),
            ["weight_clean"],
        ),
        ("numeric", StandardScaler(), ["weight_missing", "road_ratio"]),
        ("map", SplineTransformer(n_knots=5), COORDS),
        ("cities", OneHotEncoder(handle_unknown="ignore"), ["pickup", "delivery"]),
    ]
    if extra:
        columns.append(
            ("extra", make_pipeline(SimpleImputer(), StandardScaler()), list(extra))
        )
    return make_pipeline(ColumnTransformer(columns), Ridge(alpha=alpha))


def make_boosting(**params):
    defaults = dict(loss="absolute_error", early_stopping=False, random_state=0)
    return HistGradientBoostingRegressor(**{**defaults, **params})


class CalendarEffect:
    """How the overall price level moves from day to day, in log space.

    log level = b * market_index + weekday + quarter-end ramp + trend

    * market_index: slope measured *within* days, so it cannot be confused with
      the trend (across days, both drift together).
    * quarter-end ramp: 0 outside Mar/Jun/Sep/Dec, else day / days in month.
    * trend: linear in time. trend="linear" extrapolates it past the training
      period; trend="hold" freezes it at its value on the last training day.
    """

    def __init__(self, trend="hold"):
        self.trend = trend

    def _design(self, dates: pd.Series) -> np.ndarray:
        years = (dates - self.start_).dt.days.to_numpy() / 365.0
        if self.trend == "hold":
            years = np.minimum(years, (self.end_ - self.start_).days / 365.0)
        ramp = np.where(dates.dt.month % 3 == 0, dates.dt.day / dates.dt.days_in_month, 0.0)
        weekdays = (dates.dt.dayofweek.to_numpy()[:, None] == np.arange(7)).astype(float)
        return np.column_stack([weekdays, ramp, years])

    def fit(self, df: pd.DataFrame, residual: np.ndarray) -> "CalendarEffect":
        self.start_, self.end_ = df["date"].min(), df["date"].max()
        r = pd.Series(residual, index=df.index)
        x = df["market_index"] - df.groupby("date")["market_index"].transform("mean")
        y = r - r.groupby(df["date"]).transform("mean")
        self.market_slope_ = float((x * y).sum() / (x**2).sum())
        rest = (r - self.market_slope_ * df["market_index"]).to_numpy()
        self.coef_ = np.linalg.lstsq(self._design(df["date"]), rest, rcond=None)[0]
        self.ramp_, self.trend_per_year_ = self.coef_[7], self.coef_[8]
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (
            self.market_slope_ * df["market_index"].to_numpy()
            + self._design(df["date"]) @ self.coef_
        )


class RateModel:
    """Predicts dollars per load.

    1. Drop training rows whose rate per mile is not believable.
    2. Estimate the calendar effect on residuals of a Ridge fit and remove it,
       so the learner sees every load at one common price level.
    3. Fit the learner on the adjusted log rate per mile.
    4. Predict: learner + calendar effect for the load's date.

    kind: "ridge", "boosting" or "blend" (mean of both in log space).
    calendar: "hold", "linear" or None (no calendar handling).
    """

    def __init__(self, kind="blend", params=None, alpha=1.0, calendar="hold", extra=()):
        self.kind = kind
        self.params = params or {}
        self.alpha = alpha
        self.calendar = calendar
        self.extra = tuple(extra)

    def fit(self, df: pd.DataFrame) -> "RateModel":
        df = df[TypicalRate().fit(df).is_believable(df)]
        y = df["log_rpm"].to_numpy()
        self.calendar_ = None
        if self.calendar is not None:
            residual = y - make_ridge(self.alpha).fit(df, y).predict(df)
            self.calendar_ = CalendarEffect(self.calendar).fit(df, residual)
            y = y - self.calendar_.predict(df)
        self.learners_ = []
        if self.kind in ("ridge", "blend"):
            self.learners_.append(make_ridge(self.alpha, self.extra).fit(df, y))
        if self.kind in ("boosting", "blend"):
            self.columns_ = [*FEATURES, *self.extra]
            self.learners_.append(make_boosting(**self.params).fit(df[self.columns_], y))
        return self

    def predict_log_rpm(self, df: pd.DataFrame) -> np.ndarray:
        parts = [
            m.predict(df[self.columns_])
            if isinstance(m, HistGradientBoostingRegressor)
            else m.predict(df)
            for m in self.learners_
        ]
        out = np.mean(parts, axis=0)
        return out if self.calendar_ is None else out + self.calendar_.predict(df)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log_rpm(df)) * df["distance"].to_numpy()


class Baseline(TypicalRate):
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log_rpm(df)) * df["distance"].to_numpy()
