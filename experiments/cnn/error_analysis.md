# Test error analysis

- False positives (457) are non-subscribers the model flagged for outreach.
- False negatives (418) are subscribers the model missed.
- These counts use the validation-selected cutoff of 0.184.

The CSVs show up to five cases per error type. Cases farthest from the cutoff appear first.

- [False positive examples](false_positives.csv)
- [False negative examples](false_negatives.csv)
