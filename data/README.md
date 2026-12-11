# Bank Marketing data

From the project root, run `python data/download.py`. The script extracts
`data/raw/bank-full.csv` from the official UCI archive. It reuses the CSV when it is
already present. Keep the raw CSV files out of Git.

The full file contains 45,211 phone-marketing records and 16 input columns.
The target `y` is `yes` for 5,289 records (11.7%) and `no` for 39,922.
The `day` field gives the contact day of the month. The contact count
`campaign` includes the current contact. The model assumes these fields and
the contact channel are available when the call starts.

The preprocessing drops `duration`, which is measured after the call
finishes. It keeps `pdays = -1` as the dataset's code for a client with no
previous campaign contact. Blank categories map to `unknown`. Training
records determine the numeric medians and scaling statistics and the
one-hot categories.

The stratified 70/15/15 split uses individual records. Removing duration leaves
16 repeated feature rows beyond the first occurrence of each profile, so a
profile can appear in multiple splits. The file has no customer ID for
grouping by client. These results measure performance on a random holdout.

| Model input group | Numeric fields | Categorical fields |
| --- | --- | --- |
| Customer profile | age | job, marital, education |
| Finances | balance | default, housing, loan |
| Campaign and history | day, campaign, pdays, previous | contact, month, poutcome |

Legacy comma-separated copies may label `day` as `day_of_week`. The
preprocessing accepts either name.

Moro, S., Rita, P., and Cortez, P. (2014). *Bank Marketing*. UCI Machine
Learning Repository. [Dataset](https://doi.org/10.24432/C5K306) ·
[CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)
