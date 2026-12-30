# Raw data: HMDA Delaware

Public Home Mortgage Disclosure Act loan/application register (LAR), FFIEC/CFPB, filtered to Delaware and to
applications that were originated (action 1) or denied (action 3). Public data with no direct identifiers.

| File | Query |
|---|---|
| `hmda_DE_2019.csv` | https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=DE&years=2019&actions_taken=1,3 |
| `hmda_DE_2021.csv` | https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=DE&years=2021&actions_taken=1,3 |
| `hmda_DE_2023.csv` | https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=DE&years=2023&actions_taken=1,3 |

The pipeline records each file's SHA-256 in its provenance manifest (`results/results.json`, `data.manifest`, and the
first entries of the audit log). If a downloaded file's digest differs from the one below, the data changed at the
source and every result must be regenerated.

Field definitions: https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields

| File | Rows | SHA-256 |
|---|---|---|
| hmda_DE_2019.csv | 40,743 | `be2f5ca0b09b16dad86b0348eebde2df45da1c849c22d5799f2d07dd58fa8d0a` |
| hmda_DE_2021.csv | 69,415 | `06f53fdb897fb0ea139e7d74d94a82f7690e72e26109b898f53e453833948646` |
| hmda_DE_2023.csv | 29,929 | `f758d71277f04a2a3b7278d7c29b95e190cf35f6854126fe14d1311bbe05d909` |
