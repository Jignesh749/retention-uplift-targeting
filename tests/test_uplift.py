import numpy as np
import pandas as pd

from uplift.data import generate
from uplift.models import auuc, campaign_profit, churn_risk_model, qini, x_learner


def test_randomisation_is_balanced():
    df = generate(20_000)
    assert abs(df.treated.mean() - 0.5) < 0.02
    assert abs(df.groupby("treated").tenure_months.mean().diff().iloc[-1]) < 1.5


def test_sleeping_dogs_exist():
    df = generate(20_000)
    assert (df.true_uplift < -0.01).mean() > 0.05


def test_qini_perfect_vs_random():
    df = generate(20_000)
    rng = np.random.default_rng(0)
    assert auuc(qini(df, df.true_uplift.to_numpy())) > auuc(qini(df, rng.random(len(df)))) + 50


def test_uplift_beats_churn_risk_targeting():
    df = generate(30_000)
    tr, te = df.iloc[:18_000], df.iloc[18_000:].reset_index(drop=True)
    up = campaign_profit(te, x_learner(tr)(te), 0.2, 600, 40)
    risk = campaign_profit(te, churn_risk_model(tr)(te), 0.2, 600, 40)
    assert up["net_profit"] > risk["net_profit"]
    assert up["sleeping_dogs_contacted"] < risk["sleeping_dogs_contacted"]


def test_campaign_profit_math():
    df = pd.DataFrame({"true_uplift": [0.5, 0.1, -0.2]})
    r = campaign_profit(df, np.array([3, 2, 1]), 2 / 3, clv=100, offer_cost=10)
    assert r["contacted"] == 2 and r["net_profit"] == 60 - 20


def test_x_learner_is_reproducible():
    df = generate(24_000)
    tr, te = df.iloc[:16_000], df.iloc[16_000:]
    np.testing.assert_array_equal(x_learner(tr)(te), x_learner(tr)(te))
