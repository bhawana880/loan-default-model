"""Shared pieces: loading, inputs, the two kinds of model and the test years."""
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

BORROWER = ["log_income", "loan_to_income", "loan_amnt", "dti", "fico", "delinq_2yrs", "emp_years", "emp_missing"]
CATEGORIES = ["home_ownership", "verification_status", "purpose", "addr_state"]
LENDER = ["int_rate", "sub_grade_num"]      # set by the lender's own risk model, so tested separately
# Known only after the loan is given out. Never model inputs:
AFTER = ["loan_status", "total_pymnt", "defaulted"]

INPUTS = {"borrower details": BORROWER + CATEGORIES,
          "borrower details and lender grade": BORROWER + LENDER + CATEGORIES}
assert not set(AFTER) & set(sum(INPUTS.values(), []))


def load():
    df = pd.read_csv("data/loans.csv.gz")
    df["year"] = df.issue_d.str[-4:].astype(int)
    df["defaulted"] = (df.loan_status != "Fully Paid").astype(int)
    df["log_income"] = np.log1p(df.annual_inc)
    df["loan_to_income"] = (df.loan_amnt / df.annual_inc.clip(lower=1000)).clip(upper=5)
    df["dti"] = df.dti.clip(0, 60)
    df["fico"] = (df.fico_range_low + df.fico_range_high) / 2
    df["emp_missing"] = df.emp_length.isna().astype(int)
    df["emp_years"] = np.where(df.emp_length.str.startswith("<", na=False), 0, df.emp_length.str.extract(r"(\d+)")[0].astype(float))
    df["grade"] = df.sub_grade.str[0]
    df["sub_grade_num"] = df.grade.map({g: i for i, g in enumerate("ABCDEFG")}) * 5 + df.sub_grade.str[1].astype(int)
    df["home_ownership"] = df.home_ownership.replace({"ANY": "OTHER", "NONE": "OTHER"})
    for column in ("emp_years", "dti", "delinq_2yrs"):      # fill gaps with the middle value of the earliest years only
        df[column] = df[column].fillna(df.loc[df.year <= 2013, column].median())
    return df


def split(df):
    """By time, never at random: choose settings on 2014, then test once on 2015."""
    return {"fit": df[df.year <= 2013], "choose": df[df.year == 2014],
            "train": df[df.year <= 2014], "test": df[df.year == 2015]}


def prepare(columns):
    numbers = [c for c in columns if c not in CATEGORIES]
    return make_column_transformer(
        (StandardScaler(), numbers),
        (OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200, sparse_output=False), CATEGORIES),
        verbose_feature_names_out=False)


def build(kind, columns, settings):
    if kind == "Logistic Regression":
        return make_pipeline(prepare(columns), LogisticRegression(max_iter=500, **settings))
    return make_pipeline(prepare(columns), XGBClassifier(
        learning_rate=0.08, subsample=0.8, colsample_bytree=0.7, min_child_weight=50, tree_method="hist",
        n_jobs=6, random_state=42, **settings))
