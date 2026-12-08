"""Synthetic telecom customers from a randomised retention-offer pilot.

Half of the customers received a retention offer (randomised A/B test). The
true effect of the offer varies by customer, producing the four classic
segments: persuadables (offer prevents churn), sure things (stay anyway),
lost causes (leave anyway) and sleeping dogs (the contact itself reminds
them to shop around and *increases* churn — common for customers on
contract or who rarely engage)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n: int = 40_000, seed: int = 13) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "tenure_months": rng.integers(1, 96, n),
        "monthly_bill": np.round(rng.gamma(4, 18, n) + 25, 2),
        "on_contract": rng.binomial(1, 0.45, n),
        "support_calls_90d": rng.poisson(0.8, n),
        "data_overage_90d": rng.binomial(1, 0.2, n),
        "competitor_offer_area": rng.binomial(1, 0.3, n),
        "app_logins_30d": rng.poisson(6, n),
        "bundle": rng.binomial(1, 0.35, n),
        "age": rng.integers(18, 85, n),
    })
    # baseline churn propensity (no offer)
    base = (-2.2 - 0.018 * df.tenure_months + 0.009 * df.monthly_bill + 0.45 * df.support_calls_90d
            + 0.6 * df.data_overage_90d + 0.7 * df.competitor_offer_area - 0.08 * df.app_logins_30d
            - 0.5 * df.bundle - 0.5 * df.on_contract)
    # heterogeneous treatment effect on the logit scale (negative = offer reduces churn)
    effect = (-0.9 * df.data_overage_90d - 0.7 * (df.support_calls_90d >= 2) - 0.5 * df.competitor_offer_area * (df.tenure_months > 24)
              + 0.9 * df.on_contract * (df.app_logins_30d < 3)          # sleeping dogs
              + 0.3 * (df.monthly_bill > 120)                           # high spenders resent "discount" outreach
              + 0.05 * rng.normal(size=n))
    df["treated"] = rng.binomial(1, 0.5, n)
    p0, p1 = _sigmoid(base), _sigmoid(base + effect)
    df["churned"] = rng.binomial(1, np.where(df.treated == 1, p1, p0))
    df["true_uplift"] = p0 - p1            # reduction in churn probability caused by the offer
    df["true_p_churn_no_offer"] = p0
    return df
