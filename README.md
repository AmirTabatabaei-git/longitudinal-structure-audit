# longitudinal-structure-audit
Python tool for auditing repeated-record datasets before modelling, including subject-level validation and outcome-timing checks.


# Structural audit for repeated-record data

This repository contains a Python tool for checking the structure of
long-format datasets before modelling. It reports ten checks related to
repeated subjects, outcome timing, within-subject variable changes,
whole-window summaries, identifiability, heaping, window–outcome coupling,
validation gaps, and a majority-class accuracy baseline.

The audit prompts are screening heuristics. They flag patterns for review;
they are not calibrated diagnostic rules.

## Requirements

Python 3.9.13 and the packages listed in `requirements.txt`.

Install the packages with:

    python -m pip install -r requirements.txt

## Run the audit

Provide a CSV file, the column containing the subject ID, the binary outcome
column, and optionally a column that orders records within each subject.

Example using the public CKD dataset:

    python audit_tool.py "data/DiabeticCKD_dataset.csv" --id "Patient ID" --outcome "CKD (1-yes, 0-no)" --order "Diabetic Year"

The script prints the audit checklist and, when model checks are enabled,
the row-wise and subject-wise validation results. Add `--no-models` to skip
the model-based checks.

## Data

This repository does not redistribute datasets. The CKD dataset used in the
accompanying study is available from Mendeley Data:
https://doi.org/10.17632/hjkzgbxgv5.2

Download the dataset separately and check its provider's terms before use.
