# Changelog

## 2026-12-22
- Fix: the X-learner's effect regressors were unseeded. HistGradientBoosting early stopping draws a random validation split above 10k rows, so results changed on every run. Results are now reproducible, and the README table was updated from a fresh run (X-learner $77,515, 2.6× churn-risk targeting).
- New `estimated_campaign_profit()`: campaign profit estimated from observed treated-vs-control outcomes only, with bootstrap 95% CIs and paired intervals vs churn-risk targeting (`--n-boot`).

## 2026-12-08
- Initial release: churn-risk vs T-/X-learner uplift targeting, Qini/AUUC, simulated campaign profit.
