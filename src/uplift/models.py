"""Uplift learners and evaluation (Qini / incremental profit) that only use
observable data — the true effect is never seen by the models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

FEATURES = ["tenure_months", "monthly_bill", "on_contract", "support_calls_90d", "data_overage_90d",
            "competitor_offer_area", "app_logins_30d", "bundle", "age"]


def _clf(seed=0):
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=80, random_state=seed)


def churn_risk_model(train: pd.DataFrame):
    """The conventional approach: predict who will churn (on the untreated group) and target the riskiest."""
    c = train[train.treated == 0]
    m = _clf().fit(c[FEATURES], c.churned)
    return lambda X: m.predict_proba(X[FEATURES])[:, 1]


def t_learner(train: pd.DataFrame):
    m0 = _clf(1).fit(train.loc[train.treated == 0, FEATURES], train.loc[train.treated == 0, "churned"])
    m1 = _clf(2).fit(train.loc[train.treated == 1, FEATURES], train.loc[train.treated == 1, "churned"])
    return lambda X: m0.predict_proba(X[FEATURES])[:, 1] - m1.predict_proba(X[FEATURES])[:, 1]


def x_learner(train: pd.DataFrame, propensity: float = 0.5):
    """Künzel et al. (2019): impute individual effects with the opposite arm's model, then regress them."""
    t, c = train[train.treated == 1], train[train.treated == 0]
    m0 = _clf(1).fit(c[FEATURES], c.churned)
    m1 = _clf(2).fit(t[FEATURES], t.churned)
    d1 = m0.predict_proba(t[FEATURES])[:, 1] - t.churned          # uplift = churn reduction
    d0 = c.churned - m1.predict_proba(c[FEATURES])[:, 1]
    # random_state matters: with >10k rows early stopping is on and draws a random
    # validation split, so an unseeded regressor gives different targeting every run.
    reg = lambda seed: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                     min_samples_leaf=80, random_state=seed)
    tau1, tau0 = reg(3).fit(t[FEATURES], d1), reg(4).fit(c[FEATURES], d0)
    return lambda X: propensity * tau0.predict(X[FEATURES]) + (1 - propensity) * tau1.predict(X[FEATURES])


def qini(df: pd.DataFrame, score: np.ndarray, bins: int = 20) -> pd.DataFrame:
    """Cumulative incremental customers retained when targeting the top-k by score,
    estimated from the randomised test set (treated vs control churn rates)."""
    d = df.assign(s=score).sort_values("s", ascending=False).reset_index(drop=True)
    rows = []
    n_t_all, n_c_all = d.treated.sum(), (1 - d.treated).sum()
    for k in np.linspace(0, len(d), bins + 1).astype(int):
        top = d.iloc[:k]
        nt, nc = top.treated.sum(), (1 - top.treated).sum()
        if nt == 0 or nc == 0:
            rows.append({"frac": k / len(d), "incremental": 0.0})
            continue
        churn_t = top.loc[top.treated == 1, "churned"].sum() / nt
        churn_c = top.loc[top.treated == 0, "churned"].sum() / nc
        rows.append({"frac": k / len(d), "incremental": (churn_c - churn_t) * k})
    return pd.DataFrame(rows)


def auuc(curve: pd.DataFrame) -> float:
    """Area between the Qini curve and random targeting (normalised by population)."""
    rand = curve.incremental.iloc[-1] * curve.frac
    return float(np.trapezoid(curve.incremental - rand, curve.frac))


def campaign_profit(df: pd.DataFrame, score: np.ndarray, budget_frac: float, clv: float, offer_cost: float) -> dict:
    """Evaluate a targeting rule with the *true* effects (available only in simulation)
    so the comparison is exact rather than estimated."""
    k = int(budget_frac * len(df))
    top = df.assign(s=score).nlargest(k, "s")
    saved = top.true_uplift.sum()
    return {"contacted": k, "customers_saved": round(saved, 1), "sleeping_dogs_contacted": int((top.true_uplift < -0.01).sum()),
            "net_profit": round(saved * clv - k * offer_cost, 0)}


def estimated_campaign_profit(df: pd.DataFrame, scores: dict[str, np.ndarray], budget_frac: float, clv: float,
                              offer_cost: float, n_boot: int = 1000, seed: int = 0,
                              baseline: str | None = None) -> dict:
    """Profit of contacting the top `budget_frac` by each score, estimated the way it
    would be on real campaign data: from observed churn of treated vs control
    customers inside each selected group of the randomised test set (no true effects).

    Returns point estimates with percentile bootstrap 95% intervals. Resamples are
    shared across policies, so `vs_<baseline>` gives a paired interval for the
    profit difference, which is much tighter than comparing two separate intervals."""
    y, t = df.churned.to_numpy(float), df.treated.to_numpy(float)
    n, k = len(df), int(budget_frac * len(df))
    masks = {}
    for name, s in scores.items():
        m = np.zeros(n)
        m[np.argsort(-np.asarray(s), kind="stable")[:k]] = 1.0
        masks[name] = m
    rng = np.random.default_rng(seed)
    W = np.empty((n_boot + 1, n), dtype=np.float32)
    W[0] = 1.0                                  # row 0 = the observed sample
    for b in range(1, n_boot + 1):
        W[b] = np.bincount(rng.integers(0, n, n), minlength=n)

    def profit(m):
        ct, nt = W @ (m * t * y), W @ (m * t)
        cc, nc = W @ (m * (1 - t) * y), W @ (m * (1 - t))
        with np.errstate(invalid="ignore", divide="ignore"):  # a resample can leave an arm empty
            return k * (cc / nc - ct / nt) * clv - k * offer_cost

    est = {name: profit(m) for name, m in masks.items()}
    ci = lambda v: [round(float(x), 0) for x in np.nanpercentile(v[1:], [2.5, 97.5])]
    out = {name: {"est_net_profit": round(float(v[0]), 0), "ci95": ci(v)} for name, v in est.items()}
    if baseline is not None:
        for name, v in est.items():
            if name != baseline:
                d = v - est[baseline]
                out[name][f"vs_{baseline}"] = {"diff": round(float(d[0]), 0), "ci95": ci(d),
                                               "share_of_resamples_better": round(float(np.nanmean(d[1:] > 0)), 3)}
    return out
