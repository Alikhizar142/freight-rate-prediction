import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from features import TypicalRate, build_features, load_train  # noqa: E402
from model import RateModel  # noqa: E402
from validate import kfold_splits  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return load_train()


@pytest.fixture(scope="module")
def sample(df):
    return df.sample(6000, random_state=0)


def test_cleaning(df):
    assert (df["weight_clean"].dropna() > 0).all()
    assert df["weight_missing"].sum() == df["weight"].isna().sum() > 0
    assert df["market_index"].notna().all()
    assert df["road_ratio"].between(1, 2).all()


def test_only_corrupted_rates_are_dropped(df):
    dropped = 1 - TypicalRate().fit(df).is_believable(df).mean()
    assert 0.01 < dropped < 0.02


def test_unseen_city_splits_do_not_leak(df):
    for scheme, _, train, test in kfold_splits(df):
        if scheme == "unseen cities":
            seen = set(train["pickup"]) | set(train["delivery"])
            assert not (test["pickup"].isin(seen) & test["delivery"].isin(seen)).any()


def test_model_ignores_quote_signal_and_prices_new_cities(sample):
    model = RateModel("blend", {"max_iter": 50}).fit(sample)
    rows = sample.head(50)
    changed = rows.assign(quote_signal=99.0)
    np.testing.assert_allclose(model.predict(rows), model.predict(changed))
    new_city = model.predict(rows.assign(pickup="Nowhere"))
    assert np.isfinite(new_city).all() and (new_city > 0).all()


def test_calendar_recovers_a_known_effect(sample):
    fake = sample.copy()
    ramp = np.where(fake["date"].dt.month % 3 == 0,
                    fake["date"].dt.day / fake["date"].dt.days_in_month, 0)
    fake["log_rpm"] = 0.7 + 0.2 * fake["market_index"] + 0.05 * ramp
    calendar = RateModel("ridge").fit(fake).calendar_
    assert calendar.market_slope_ == pytest.approx(0.2, abs=0.01)
    assert calendar.ramp_ == pytest.approx(0.05, abs=0.005)


def test_build_features_works_without_target_or_market_index(df):
    raw = df[["pickup", "delivery", "pickup_lat", "pickup_lon", "delivery_lat",
              "delivery_lon", "distance", "equipment", "weight", "date"]].head()
    assert "log_rpm" not in build_features(pd.DataFrame(raw))
