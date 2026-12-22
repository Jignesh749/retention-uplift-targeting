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
| **X-learner uplift** | **220** | **340** | **33** | **$77,515** |
| Oracle (true effects) | – | 377 | 0 | $100,097 |

**Same budget, 2.6× the profit.** Targeting by churn risk contacts *more* sleeping dogs than random selection does, because disengaged contract customers also look risky. The X-learner captures 77% of the oracle's profit.

![Qini curves](docs/qini_curves.png)

A break-even rule (contact only where predicted uplift × value > offer cost) contacted 2,705 customers for $78,650. That's about the same profit as the fixed 20% ranking with 450 fewer offers. Individual uplift estimates are noisy near the cut-off, so the threshold adds little over ranking.

### How sure would we be on real data?

The table above scores each policy with the simulation's true effects, which no real team has. `estimated_campaign_profit()` estimates the same quantity from observed outcomes only: treated-vs-control churn inside each policy's selected 20% of the randomised test set. It adds 1,000 bootstrap resamples, which are shared across policies, so the gain over the status quo gets a **paired** interval.

| Targeting | Estimated profit (observed data) | 95% CI | Gain vs churn risk (paired 95% CI) | True profit |
|---|---|---|---|---|
| Random | –$67,806 | –$107,986 to –$29,082 | –$100,285 (–$149,756 to –$44,688) | –$73,866 |
| Churn risk | $32,479 | –$16,669 to $85,091 | – | $29,393 |
| T-learner | $81,208 | $35,685 to $132,609 | +$48,729 (+$8,694 to +$88,276) | $66,402 |
| X-learner | $102,133 | $53,787 to $146,552 | +$69,654 (+$29,132 to +$109,822) | $77,515 |

Every interval covers the true profit, and the X-learner's gain over churn-risk targeting stays positive at the paired 95% level. But a single policy's interval is roughly ±$45k wide on 15.8k test customers, and the churn-risk interval includes losing money. The X-learner point estimate is also $25k optimistic. That is the honest message for a campaign readout: report the paired difference, not two point estimates. In a smaller pilot (12k test customers, see `tests/`), even a perfect ranking can't be separated from churn-risk targeting at 95%, so size the holdout before the campaign, not after.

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
