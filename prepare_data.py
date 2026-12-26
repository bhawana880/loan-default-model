"""Make the small data file from the full Kaggle file. Only needed if you want to rebuild data/loans.csv.gz.

Usage: python prepare_data.py path/to/accepted_2007_to_2018Q4.csv
"""
import sys

import pandas as pd

COLUMNS = ["issue_d", "loan_amnt", "int_rate", "sub_grade", "emp_length", "home_ownership", "annual_inc", "verification_status",
           "purpose", "addr_state", "dti", "delinq_2yrs", "fico_range_low", "fico_range_high", "loan_status", "funded_amnt", "total_pymnt"]

parts = []
for part in pd.read_csv(sys.argv[1], usecols=["id", "term"] + COLUMNS, chunksize=300_000, low_memory=False):
    year = pd.to_numeric(part.issue_d.str[-4:], errors="coerce")
    parts.append(part[part.term.str.contains("36", na=False) & year.between(2012, 2015)])
loans = pd.concat(parts)
assert loans.id.is_unique, "the same loan appears twice"
finished = loans.loan_status.isin(["Fully Paid", "Charged Off", "Default"])
print(f"{len(loans):,} loans, {finished.sum():,} finished ({finished.mean():.2%})")
loans[finished][COLUMNS].to_csv("data/loans.csv.gz", index=False)
