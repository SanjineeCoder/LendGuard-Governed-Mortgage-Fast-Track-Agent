# Datasheet: HMDA Delaware 2019, 2021, 2023

**Source.** Public loan/application register (LAR) of the US Home Mortgage Disclosure Act, published by the FFIEC/CFPB,
filtered to Delaware and to applications that were originated (action 1) or denied (action 3).
Query: `https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=DE&years=2019&actions_taken=1,3` (one per year). Public data, no personal identifiers; protected attributes
are self-reported or observed by the lender as HMDA requires.

**Purpose here.** Train and test a decision-support agent that fast-tracks low-risk applications and refers the rest
to a credit officer. The label is the historical lender decision, which carries the lenders' own biases (see below).

| File | Year | Rows | Columns | SHA-256 |
|---|---|---|---|---|
| hmda_DE_2019.csv | 2019 | 40,743 | 99 | `be2f5ca0b09b16da...` |
| hmda_DE_2021.csv | 2021 | 69,415 | 99 | `06f53fdb897fb0ea...` |
| hmda_DE_2023.csv | 2023 | 29,929 | 99 | `f758d71277f04a2a...` |

## Column policy (schema.py)

| Role | Columns | Use |
|---|---|---|
| feature | 21 | model inputs: loan_amount, loan_to_value_ratio, property_value, loan_term, income, debt_to_income_ratio, loan_type, loan_purpose, lien_status, open-end_line_of_credit, business_or_commercial_purpose, reverse_mortgage, occupancy_type, construction_method, total_units, preapproval, applicant_credit_score_type, co-applicant_credit_score_type, submission_of_application, aus-1, conforming_loan_limit |
| protected | 35 | never an input; separate audit view for fairness measurement |
| proxy | 10 | excluded (geography and tract demographics): census_tract, county_code, derived_msa-md, tract_population, tract_minority_population_percent, ffiec_msa_md_median_family_income, tract_to_msa_income_percentage, tract_owner_occupied_units, tract_one_to_four_family_homes, tract_median_age_of_housing_units |
| leaky | 16 | excluded (known only after the decision): interest_rate, rate_spread, hoepa_status, total_loan_costs, total_points_and_fees, origination_charges, discount_points, lender_credits, purchaser_type, prepayment_penalty_term, intro_rate_period, initially_payable_to_institution, denial_reason-1, denial_reason-2, denial_reason-3, denial_reason-4 |
| other | 16 | identifiers, constants, redundant or near-empty fields |

Proxy kept with justification: loan_to_value_ratio. Collateral coverage is a primary, legally recognised measure of credit risk in mortgage underwriting; its use is tested against a model without it (less discriminatory alternative check in the model stage).

## Leakage scan (2019)

| Column | Role | Single-column AUC | Missingness gap | Flagged |
|---|---|---|---|---|
| denial_reason-1 | leaky | 1.0 | 0.0 | yes |
| interest_rate | leaky | 0.985 | 0.97 | yes |
| rate_spread | leaky | 0.962 | 0.924 | yes |
| hoepa_status | leaky | 0.928 | 0.0 | yes |
| total_loan_costs | leaky | 0.907 | 0.815 | yes |
| lender_credits | leaky | 0.905 | 0.307 | yes |
| origination_charges | leaky | 0.902 | 0.804 | yes |
| discount_points | leaky | 0.898 | 0.291 | yes |
| purchaser_type | leaky | 0.852 | 0.0 | yes |
| lei | other | 0.787 | 0.0 |  |
| aus-1 | feature | 0.736 | 0.0 |  |
| debt_to_income_ratio | feature | 0.704 | 0.046 |  |

## Representativeness and historical bias

| Lens | Group vs reference | Denial rate ratio (2019) |
|---|---|---|
| race | Black or African American vs White | 1.686 |
| ethnicity | Hispanic or Latino vs Not Hispanic or Latino | 1.316 |
| sex | Female vs Male | 1.02 |
| age_62_plus | Yes vs No | 1.123 |

## Data contract (quality gate)

| Field | Range |
|---|---|
| loan_amount | 1,000 to 5,000,000 |
| loan_to_value_ratio | 0 to 250 |
| property_value | 1,000 to 20,000,000 |
| loan_term | 1 to 600 |
| income | -1,000 to 10,000 |
| debt_to_income_ratio | 0 to 100 |

A model input missing in more than 20% of a batch, or outside its range in more than
1%, fails the batch. HMDA reports debt-to-income in bands outside 36 to 49%; each band
becomes its midpoint. "Exempt" values become missing.

## Known limitations

Public HMDA has no credit score, no application dates and no repayment outcomes: the model predicts the lender's
decision, not default. Delaware is one small market. Results do not transfer to Pakistani lending without local data.
