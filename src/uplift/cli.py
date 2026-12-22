"""Compare churn-risk targeting with uplift targeting on a randomised pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import generate
from .models import (auuc, campaign_profit, churn_risk_model, estimated_campaign_profit, qini, t_learner,
                     x_learner)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=40_000)
    ap.add_argument("--budget", type=float, default=0.2, help="share of the base the campaign can contact")
    ap.add_argument("--clv", type=float, default=600.0, help="value of retaining a customer, CAD")
    ap.add_argument("--offer-cost", type=float, default=40.0, help="cost of the offer per contacted customer, CAD")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for profit intervals")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)

    df = generate(a.n)
    rng = np.random.default_rng(0)
    test_mask = rng.random(len(df)) < 0.4
    train, test = df[~test_mask], df[test_mask].reset_index(drop=True)

    scorers = {"random": lambda X: rng.random(len(X)), "churn_risk": churn_risk_model(train),
               "t_learner_uplift": t_learner(train), "x_learner_uplift": x_learner(train)}
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    report, plt_data = {}, {}
    oracle = campaign_profit(test, test.true_uplift.to_numpy(), a.budget, a.clv, a.offer_cost)
    plt_data_scores = {}
    for name, f in scorers.items():
        s = f(test)
        plt_data_scores[name] = s
        curve = qini(test, s)
        plt_data[name] = curve
        report[name] = {"auuc": round(auuc(curve), 1),
                        "corr_with_true_uplift": round(float(np.corrcoef(s, test.true_uplift)[0, 1]), 3),
                        **campaign_profit(test, s, a.budget, a.clv, a.offer_cost)}
    report["oracle (true effects)"] = oracle
    # What an analyst would see on real data: profit estimated from observed outcomes only,
    # with bootstrap intervals and paired differences against the status quo.
    observed = estimated_campaign_profit(test, {n: plt_data_scores[n] for n in scorers}, a.budget, a.clv,
                                         a.offer_cost, n_boot=a.n_boot, baseline="churn_risk")
    # Break-even rule: contact only where predicted saved-value exceeds the offer cost
    s_x = scorers["x_learner_uplift"](test)
    pick = s_x * a.clv > a.offer_cost
    report["x_learner_break_even_rule"] = {
        "contacted": int(pick.sum()), "customers_saved": round(float(test.true_uplift[pick].sum()), 1),
        "net_profit": round(float(test.true_uplift[pick].sum() * a.clv - pick.sum() * a.offer_cost), 0)}
    ate = test.loc[test.treated == 0, "churned"].mean() - test.loc[test.treated == 1, "churned"].mean()
    summary = {"test_customers": len(test), "average_effect_of_offer_pp": round(100 * ate, 2),
               "share_sleeping_dogs": round(float((test.true_uplift < -0.01).mean()), 3),
               "budget_share": a.budget, "results": report,
               "estimated_from_observed_outcomes": observed}

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, c in plt_data.items():
        ax.plot(c.frac * 100, c.incremental, label=name, lw=2 if "uplift" in name else 1.2)
    ax.set_xlabel("% of customers contacted (ranked by model)")
    ax.set_ylabel("Incremental customers retained (est.)")
    ax.set_title("Qini curves on the randomised test set")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "qini_curves.png", dpi=150)
    (out / "report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
