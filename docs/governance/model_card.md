# Model card: loan fast-track agent

**Intended use.** Decision support for mortgage applications. The agent auto-approves an application only when the
calibrated probability that the lender would deny it is at most the approved threshold, the inputs pass validation
and automation is switched on. Everything else goes to a credit officer with reason codes. **It never declines.**
Not for: final adverse decisions, pricing, any market without local validation.

**Champion at development:** `gradient_boosting_reweighed` (LightGBM, 21 inputs, isotonic calibration,
Kamiran-Calders reweighing on race x outcome for training only). Risk appetite 5%: at most that share
of auto-approvals may be applications the lender denied. Threshold 0.155 set on the
calibration split.

## Candidates on the 2019 in-time test split

| Model | AUC | ECE | Threshold | Auto | Wrong auto | AIR race | EO race | Gate |
|---|---|---|---|---|---|---|---|---|
| naive_bayes | 0.8044 | 0.0166 | 0.13 | 44% | 5.9% | 0.814 | 0.904 | fail: fairness |
| logistic_regression | 0.8359 | 0.0163 | 0.115 | 46% | 6.0% | 0.748 | 0.857 | pass |
| gradient_boosting | 0.8965 | 0.0105 | 0.13 | 56% | 4.6% | 0.813 | 0.95 | pass |
| gradient_boosting_reweighed | 0.8981 | 0.0123 | 0.155 | 61% | 5.2% | 0.891 | 1.027 | pass |
| gradient_boosting_no_ltv | 0.888 | 0.0068 | 0.13 | 56% | 4.9% | 0.914 | 1.048 | pass |

Gate: AUC >= 0.8, ECE <= 0.03, wrong auto-approvals <= appetite + 1%,
equal opportunity >= 0.8 and AIR >= 0.7 per lens, no banned input, reason codes.
AIR below 0.8 needs a written fairness acknowledgement.

**Less discriminatory alternative (loan-to-value).** keep loan-to-value: removing it does not make the model materially fairer at an acceptable cost (race AIR change without it
+0.023, AUC cost 0.0101).

## In production (governed run, by year)

| Year | Automated | Wrong auto | AIR race | EO race |
|---|---|---|---|---|
| 2021 | 21% | 4.4% | 0.739 | 0.828 |
| 2023 | 24% | 5.0% | 0.85 | 1.002 |

## Approvals

| Model | Approver | Rationale | Fairness acknowledgement |
|---|---|---|---|
| gradient_boosting_reweighed | Model Risk Committee (simulated) | passed every validation gate check on held-out data | not needed |
| challenger_w11 | Model Risk Committee (simulated) | passed every validation gate check on held-out data | not needed |
| challenger_w35 | Model Risk Committee (simulated) | passed every validation gate check on held-out data | not needed |

## Explanations

Reason codes are the features with the largest positive contribution to P(deny) in log-odds: exact TreeSHAP
contributions for gradient boosting. Shown to the credit officer for every referral; never the protected attributes.

## Limitations

Predicts historical lender decisions (biased labels), not repayment. Fairness is measured on HMDA's self-reported
attributes only. Approvals in the experiments come from a simulated committee that approves exactly the models
that pass the gate; in a bank this is the model risk function.
