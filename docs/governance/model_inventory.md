# Model inventory

Every model the pipeline produced, from `results/model_registry.json`.

| ID | Name | Status | Threshold | Data version | Gate failed | Four-fifths review |
|---|---|---|---|---|---|---|
| 7f30d2ff8fb690a3 | naive_bayes | rejected | 0.13 | 914c86ec688d1f09 | fairness | age_62_plus |
| 3ec6792801275653 | logistic_regression | eligible | 0.115 | 914c86ec688d1f09 | - | race, ethnicity |
| d534a982701551d0 | gradient_boosting | eligible | 0.13 | 914c86ec688d1f09 | - | - |
| 784546d874308048 | gradient_boosting_reweighed | retired | 0.155 | 914c86ec688d1f09 | - | - |
| db3f4fcf58b52804 | gradient_boosting_no_ltv | eligible | 0.13 | 914c86ec688d1f09 | - | - |
| 91f506e97b287bec | challenger_w10 | rejected | 0.085 | 914c86ec688d1f09 | fairness | race |
| c44f731c0ffa9644 | challenger_w11 | retired | 0.09 | 914c86ec688d1f09 | - | - |
| b7aee5c34e7370e2 | challenger_w35 | approved | 0.11 | 914c86ec688d1f09 | - | - |
