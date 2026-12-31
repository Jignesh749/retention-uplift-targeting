# Changelog

## 2026-12-31
- New `guardrailed_selection()`: constrained allocation on uplift scores under a budget, break-even and a cap on the gap between groups' contact rates (exact up to a grid of minimum group rates, checked against brute force).
- `estimated_campaign_profit()` accepts policies as contact masks (`selections=`). Existing results are unchanged.
- Report: with an age-band gap ≤ 2 pp (`--max-age-gap`) the X-learner contacts 2,430 customers at a 1.9 pp gap (was 6.7 pp) for $79,042 true profit (top-20%: $77,515). Observed-data estimates can't separate the three policies (paired CIs about ±$20k).

## 2026-12-22
- Fix: the X-learner's effect regressors were unseeded. HistGradientBoosting early stopping draws a random validation split above 10k rows, so results changed on every run. Results are now reproducible, and the README table was updated from a fresh run (X-learner $77,515, 2.6× churn-risk targeting).
- New `estimated_campaign_profit()`: campaign profit estimated from observed treated-vs-control outcomes only, with bootstrap 95% CIs and paired intervals vs churn-risk targeting (`--n-boot`).

## 2026-12-08
- Initial release: churn-risk vs T-/X-learner uplift targeting, Qini/AUUC, simulated campaign profit.
