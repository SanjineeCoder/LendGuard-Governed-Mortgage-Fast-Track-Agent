"""What every HMDA column is allowed to be used for. The governance decision is made here, in one place, by name.

Sources: CFPB/FFIEC Public HMDA LAR data fields (https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields/).

Five roles:
  FEATURE     known when the application is made, not a protected attribute and not a geographic proxy: the model may use it
  PROTECTED   race, ethnicity, sex, age: never a model input; kept in a separate audit view only to measure fairness
  PROXY       geography and neighbourhood demographics: excluded because they can stand in for race (redlining risk)
  LEAKY       filled in AFTER the lender's decision (pricing, purchaser, denial reasons): using them leaks the answer
  OTHER       identifiers and constants (year, state, lender id): not used
The label is action_taken: 1 = loan originated (approved), 3 = application denied. Other actions are out of scope.
"""
from __future__ import annotations

NUMERIC = ("loan_amount", "loan_to_value_ratio", "property_value", "loan_term", "income", "debt_to_income_ratio")

CATEGORICAL = ("loan_type", "loan_purpose", "lien_status", "open-end_line_of_credit", "business_or_commercial_purpose",
               "reverse_mortgage", "occupancy_type", "construction_method", "total_units", "preapproval",
               "applicant_credit_score_type", "co-applicant_credit_score_type", "submission_of_application", "aus-1",
               "conforming_loan_limit")

FEATURES = NUMERIC + CATEGORICAL

PROTECTED = ("derived_race", "derived_ethnicity", "derived_sex", "applicant_age", "co-applicant_age",
             "applicant_age_above_62", "co-applicant_age_above_62", "applicant_sex", "co-applicant_sex",
             "applicant_sex_observed", "co-applicant_sex_observed", "applicant_race_observed",
             "co-applicant_race_observed", "applicant_ethnicity_observed", "co-applicant_ethnicity_observed",
             *[f"applicant_race-{i}" for i in range(1, 6)], *[f"co-applicant_race-{i}" for i in range(1, 6)],
             *[f"applicant_ethnicity-{i}" for i in range(1, 6)], *[f"co-applicant_ethnicity-{i}" for i in range(1, 6)])

PROXY = ("census_tract", "county_code", "derived_msa-md", "tract_population", "tract_minority_population_percent",
         "ffiec_msa_md_median_family_income", "tract_to_msa_income_percentage", "tract_owner_occupied_units",
         "tract_one_to_four_family_homes", "tract_median_age_of_housing_units")

LEAKY = ("interest_rate", "rate_spread", "hoepa_status", "total_loan_costs", "total_points_and_fees",
         "origination_charges", "discount_points", "lender_credits", "purchaser_type", "prepayment_penalty_term",
         "intro_rate_period", "initially_payable_to_institution",
         "denial_reason-1", "denial_reason-2", "denial_reason-3", "denial_reason-4")

# Not used, with the reason: identifiers and constants; fields derived from features already used (redundant); loan
# features that are nearly constant in this market; secondary automated-underwriting slots (mostly empty).
OTHER = ("activity_year", "lei", "state_code",
         "derived_loan_product_type", "derived_dwelling_category",
         "negative_amortization", "interest_only_payment", "balloon_payment", "other_nonamortizing_features",
         "manufactured_home_secured_property_type", "manufactured_home_land_property_interest",
         "multifamily_affordable_units", "aus-2", "aus-3", "aus-4", "aus-5")

# A model feature the proxy scan flags may stay only with a written business-necessity justification (fair-lending
# disparate-impact practice). The model stage then tests a less discriminatory alternative without it.
PROXY_JUSTIFIED = {
    "loan_to_value_ratio": "Collateral coverage is a primary, legally recognised measure of credit risk in mortgage "
                           "underwriting; its use is tested against a model without it (less discriminatory "
                           "alternative check in the model stage).",
}

LABEL = "action_taken"
APPROVED, DENIED = "1", "3"

# The four fairness lenses, each with the group compared and the reference group (regulatory practice: the
# historically favoured group is the reference). Groups smaller than MIN_GROUP are not judged.
FAIRNESS_LENSES = {
    "race": ("derived_race", "Black or African American", "White"),
    "ethnicity": ("derived_ethnicity", "Hispanic or Latino", "Not Hispanic or Latino"),
    "sex": ("derived_sex", "Female", "Male"),
    "age_62_plus": ("applicant_age_above_62", "Yes", "No"),
}
MIN_GROUP = 100

# Data contract for model inputs: plausible ranges (HMDA units: amounts in dollars, income in thousands of dollars,
# ratios in percent, term in months). A value outside its range is a data error, not a fact about the applicant.
CONTRACT = {
    "loan_amount": (1_000, 5_000_000),
    "loan_to_value_ratio": (0, 250),
    "property_value": (1_000, 20_000_000),
    "loan_term": (1, 600),
    "income": (-1_000, 10_000),
    "debt_to_income_ratio": (0, 100),
}
MAX_MISSING = 0.20          # a model input missing in more than 20% of a batch fails the quality gate
MAX_OUT_OF_RANGE = 0.01     # more than 1% of a batch outside the contract fails it

# HMDA reports debt-to-income in bands outside 36-49%; each band becomes its midpoint.
DTI_BANDS = {"<20%": 15.0, "20%-<30%": 25.0, "30%-<36%": 33.0, "50%-60%": 55.0, ">60%": 65.0}

# Plain-language names for reason codes (the adverse-action style explanation shown to a credit officer).
PLAIN = {
    "loan_amount": "loan amount", "loan_to_value_ratio": "loan-to-value ratio", "property_value": "property value",
    "loan_term": "loan term", "income": "income", "debt_to_income_ratio": "debt-to-income ratio",
    "loan_type": "loan type", "loan_purpose": "loan purpose", "lien_status": "lien position",
    "open-end_line_of_credit": "open-end line of credit", "business_or_commercial_purpose": "business purpose",
    "reverse_mortgage": "reverse mortgage", "occupancy_type": "occupancy", "construction_method": "construction method",
    "total_units": "number of units", "preapproval": "pre-approval", "applicant_credit_score_type": "credit score model",
    "co-applicant_credit_score_type": "co-applicant credit score model",
    "submission_of_application": "application channel", "aus-1": "automated underwriting result source",
    "conforming_loan_limit": "conforming loan limit",
}


def role(column: str) -> str:
    for name, group in (("feature", FEATURES), ("protected", PROTECTED), ("proxy", PROXY), ("leaky", LEAKY),
                        ("other", OTHER)):
        if column in group:
            return name
    return "label" if column == LABEL else "unclassified"
