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


def test_estimated_profit_tracks_truth_and_is_paired():
    from uplift.models import estimated_campaign_profit
    df = generate(30_000)
    tr, te = df.iloc[:18_000], df.iloc[18_000:].reset_index(drop=True)
    scores = {"oracle": te.true_uplift.to_numpy(), "churn_risk": churn_risk_model(tr)(te)}
    est = estimated_campaign_profit(te, scores, 0.2, 600, 40, n_boot=300, baseline="churn_risk")
    for name, s in scores.items():
        true = campaign_profit(te, s, 0.2, 600, 40)["net_profit"]
        lo, hi = est[name]["ci95"]
        assert lo < est[name]["est_net_profit"] < hi
        assert lo < true < hi  # observed-data interval covers the simulated truth
    # even a perfect ranking is not separable from churn-risk targeting with certainty
    # on 12k test customers: the paired interval is wide but centred above zero
    d = est["oracle"]["vs_churn_risk"]
    assert d["diff"] > 0 and d["ci95"][0] < d["diff"] < d["ci95"][1] and d["share_of_resamples_better"] > 0.8


def test_estimated_profit_math():
    from uplift.models import estimated_campaign_profit
    # top half: 2 control customers both churn, 2 treated customers none churn -> 2 saved
    df = pd.DataFrame({"treated": [0, 0, 1, 1, 0, 1, 0, 1], "churned": [1, 1, 0, 0, 0, 0, 1, 1]})
    r = estimated_campaign_profit(df, {"s": np.array([8, 7, 6, 5, 4, 3, 2, 1])}, 0.5, clv=100, offer_cost=10, n_boot=50)
    assert r["s"]["est_net_profit"] == 4 * 1.0 * 100 - 4 * 10


def test_guardrailed_selection_respects_constraints_and_is_optimal():
    import itertools
    from uplift.models import guardrailed_selection, max_rate_gap
    rng = np.random.default_rng(5)
    s = rng.normal(0.05, 0.1, 12)
    g = np.array([0] * 6 + [1] * 6)
    s[g == 1] += 0.08  # group 1 looks better, so an unconstrained top-k over-serves it
    k, clv, cost, gap = 6, 600, 40, 1 / 6 + 1e-9
    m = guardrailed_selection(s, k, clv, cost, groups=g, max_rate_gap=gap, grid=600)
    assert m.sum() <= k and (s[m] * clv > cost).all() and max_rate_gap(m, g) <= gap
    best = 0.0
    for r in range(k + 1):
        for c in itertools.combinations(range(12), r):
            c = list(c)
            mm = np.zeros(12, bool)
            mm[c] = True
            if (s[c] * clv > cost).all() and max_rate_gap(mm, g) <= gap:
                best = max(best, s[c].sum())
    assert np.isclose(s[m].sum(), best)


def test_unconstrained_guardrail_is_top_k_of_eligible():
    from uplift.models import guardrailed_selection
    s = np.array([0.2, -0.1, 0.05, 0.3, 0.06, 0.01])
    m = guardrailed_selection(s, 2, clv=600, offer_cost=40)
    assert m.tolist() == [True, False, False, True, False, False]
    m = guardrailed_selection(s, 10, clv=600, offer_cost=40)  # only 4 clear break-even (> 0.0667)
    assert m.tolist() == [True, False, False, True, False, False]


def test_estimated_profit_accepts_masks():
    from uplift.models import estimated_campaign_profit
    df = generate(5_000)
    s = df.true_uplift.to_numpy()
    k = int(0.2 * len(df))
    mask = np.zeros(len(df), bool)
    mask[np.argsort(-s, kind="stable")[:k]] = True
    r = estimated_campaign_profit(df, {"ranked": s}, 0.2, 600, 40, n_boot=50, selections={"mask": mask})
    assert r["ranked"] == r["mask"]
