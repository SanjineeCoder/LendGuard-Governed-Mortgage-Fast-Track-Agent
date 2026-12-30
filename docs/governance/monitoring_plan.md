# Monitoring and response plan

| Monitor | Measure | Limit | Response |
|---|---|---|---|
| Data quality | data contract on each window of 2,000 | 20% missing, 1% out of range | window referred to people, incident logged |
| Record validation | range, unseen category, missing loan_amount or income | any | that application referred |
| Risk | wrong auto-approval rate | appetite 5% + 1% | kill switch, retraining request |
| Calibration | mean predicted minus observed denial rate | 3% | kill switch, retraining request |
| Fairness | equal opportunity and AIR per lens, rolling 5 windows | EO 0.8, AIR 0.7 | kill switch after 3 windows of evidence, warning before |
| Four-fifths | AIR per lens | 0.8 | warning to the model owner |
| Drift | PSI of P(deny) vs validation | 0.25 | warning |

**Recovery.** While the kill switch is on, credit officers decide every application. After the required windows of
human decisions, a challenger is trained on them plus earlier labelled data, calibrated and validated on the recent
population, passes the same gate and needs a named approval. Automation resumes only then.
