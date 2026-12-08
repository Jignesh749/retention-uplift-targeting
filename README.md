# Retention Uplift Targeting: Who Does the Offer Actually Save?

Most churn projects predict **who will leave** and send the riskiest customers a discount. That spends budget on customers who would leave anyway, on customers who would stay anyway, and on "sleeping dogs" whom the outreach itself pushes out the door. This project uses **causal uplift modelling** on a randomised pilot to target the customers the offer *changes*.

## Setup

A telecom ran a randomised retention pilot: half of 40,000 customers received an offer. Each customer's true response to the offer varies:

| Segment | Without offer | With offer | Should we contact? |
|---|---|---|---|
| Persuadables (overage fees, repeated support calls, competitor in area) | churn | stay | **Yes** |
| Sure things | stay | stay | No (wasted cost) |
| Lost causes | churn | churn | No (wasted cost) |
| Sleeping dogs (on contract, rarely engaged, 13% of base) | stay | **churn** | **Never** |

The models only see what a real analyst sees: features, who was treated, who churned. The true individual effects are used only to score the results.

## Methods

- **Churn-risk model** (status quo): gradient boosting on the control group, target highest risk.
- **T-learner**: separate outcome models for treated and control; uplift = difference.
- **X-learner** (Künzel et al., 2019): imputes individual effects using the opposite arm's model, then regresses them. Better when effects are small relative to noise.
- **Evaluation**: Qini curves and AUUC estimated from the randomised test set (no ground truth needed, so this works on real data), plus exact campaign profit from the simulation.

## Results (15,775 test customers, contact 20%, customer value $600, offer cost $40)

| Targeting | AUUC | Customers saved | Sleeping dogs contacted | Net profit |
|---|---|---|---|---|
| Random | 31 | 87 | 395 | –$73,866 |
| Churn risk (status quo) | 115 | 259 | 524 | $29,393 |
| T-learner uplift | 191 | 321 | 76 | $66,402 |
| **X-learner uplift** | **223** | **350** | **12** | **$83,769** |
| Oracle (true effects) | – | 377 | 0 | $100,097 |

**Same budget, 2.8× the profit.** Targeting by churn risk contacts *more* sleeping dogs than random selection does, because disengaged contract customers also look risky. The X-learner captures 84% of the oracle's profit.

![Qini curves](docs/qini_curves.png)

A break-even rule (contact only where predicted uplift × value > offer cost) contacted 2,628 customers for $79,000. That's slightly below the fixed 20% ranking, because individual uplift estimates are noisy near the cut-off. Ranking is more robust than thresholding a point estimate.

## Run it

```bash
pip install -e ".[dev]"
retention-uplift-targeting --budget 0.2 --clv 600 --offer-cost 40
pytest -q
```

## Using it for real

Uplift models need a randomised (or well-controlled) holdout, so the first step in practice is convincing marketing to keep a random 10–20% control group in every campaign. The Qini evaluation here uses only observed outcomes, so it works on real campaign data unchanged.

## Tech

Python · scikit-learn (HistGradientBoosting) · meta-learners (T/X) · Qini/AUUC · matplotlib · pytest · GitHub Actions
