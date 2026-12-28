"""Cleaning and feature engineering shared by training and prediction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
NUMERIC = ["log_distance", "weight_clean", "weight_missing", "road_ratio", *COORDS]
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
FEATURES = [*NUMERIC, "is_flatbed", "is_reefer"]

# A posted rate more than exp(0.5) = 1.65x away from the usual rate per mile
# for its equipment and distance is treated as corrupted.
OUTLIER_LOG_GAP = 0.5
DISTANCE_EDGES = [0, 100, 150, 200, 300, 400, 550, 750, 1000, 1400, 2000, 2700, np.inf]


def haversine_miles(df: pd.DataFrame) -> np.ndarray:
    lat1, lon1, lat2, lon2 = np.radians(df[COORDS].to_numpy(dtype=float)).T
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise features only: nothing here is learned from the data.

    quote_signal is deliberately not in FEATURES (see README).
    market_index is used by the calendar step in model.py.
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["log_distance"] = np.log(out["distance"])
    # Negative weights price like their positive counterparts: a sign error.
    out["weight_clean"] = out["weight"].abs()
    out["weight_missing"] = out["weight"].isna().astype(int)
    # Road miles / straight-line miles, clipped because a few city pairs have
    # near-identical coordinates and give ratios as high as 78.
    out["road_ratio"] = (out["distance"] / haversine_miles(out).clip(1)).clip(1.0, 2.0)
    out["is_flatbed"] = (out["equipment"] == "Flatbed").astype(int)
    out["is_reefer"] = (out["equipment"] == "Reefer").astype(int)
    # Missing market_index: the median of the other loads on the same day.
    if "market_index" in out:
        daily = out.groupby("date")["market_index"].transform("median")
        out["market_index"] = out["market_index"].fillna(daily)
    if "posted_rate" in out:
        out["log_rpm"] = np.log(out["posted_rate"] / out["distance"])
    return out


def load_train() -> pd.DataFrame:
    return build_features(pd.read_csv(DATA / "train_test.csv"))


class TypicalRate:
    """Median log rate per mile by equipment and distance band.

    Doubles as the simple baseline and as the outlier reference.
    """

    def fit(self, df: pd.DataFrame) -> "TypicalRate":
        self.table_ = df.groupby([df["equipment"], self._band(df)])["log_rpm"].median()
        self.fallback_ = df["log_rpm"].median()
        return self

    @staticmethod
    def _band(df: pd.DataFrame) -> pd.Series:
        return pd.cut(df["distance"], DISTANCE_EDGES, labels=False).rename("band")

    def predict_log_rpm(self, df: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([df["equipment"], self._band(df)])
        return self.table_.reindex(keys).fillna(self.fallback_).to_numpy()

    def is_believable(self, df: pd.DataFrame) -> np.ndarray:
        gap = df["log_rpm"].to_numpy() - self.predict_log_rpm(df)
        return np.abs(gap) < OUTLIER_LOG_GAP
