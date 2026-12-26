"""Check the results without the project's own scoring.

1. Work the scores out again from the raw data with plain Python and NumPy.
2. Leak test: replace every 2015 outcome and payment with nonsense, train again, and confirm the predictions stay the same.
3. Shuffle the training outcomes. A model with nothing to learn must score about 0.5.
"""
import csv
import gzip
import json
import sys

import numpy as np
import pandas as pd

import common

checks = []


def check(name, ok, detail=""):
    checks.append(bool(ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name} {detail}", flush=True)


def auc(outcome, risk):
    """The chance that a loan that defaulted was ranked above one that did not. Ties count as half."""
    values, place, count = np.unique(risk, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[place]
    bad = outcome.sum()
    return (rank[outcome == 1].sum() - bad * (bad + 1) / 2) / (bad * (len(outcome) - bad))


with gzip.open("data/loans.csv.gz", "rt", newline="") as f:
    raw = [(i, r) for i, r in enumerate(csv.DictReader(f)) if r["issue_d"].endswith("2015")]
y = np.array([r["loan_status"] != "Fully Paid" for _, r in raw]).astype(int)
lent = np.array([float(r["funded_amnt"]) for _, r in raw])
profit = np.array([float(r["total_pymnt"]) for _, r in raw]) - lent
grade = np.array(["ABCDEFG".index(r["sub_grade"][0]) * 5 + int(r["sub_grade"][1]) for _, r in raw])
saved = pd.read_csv("results/predictions.csv")
chance = saved.chance.to_numpy()
scores = json.load(open("results/scores.json"))

check("one prediction for every 2015 loan", [i for i, _ in raw] == saved.row.tolist(), f"({len(y):,})")
check("model AUC", abs(auc(y, chance) - scores["chosen"]["auc_2015"]) < 1e-9, f"({auc(y, chance):.4f})")
check("lender grade AUC", abs(auc(y, grade) - scores["lender_grade_auc"]) < 1e-9, f"({auc(y, grade):.4f})")
rng = np.random.default_rng(1)
gaps = [auc(y[i], chance[i]) - auc(y[i], grade[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(100))]
check("the gap to the lender grade is not luck", np.percentile(gaps, 2.5) > 0, f"(95% range {np.percentile(gaps, 2.5):.4f} to {np.percentile(gaps, 97.5):.4f})")

order = np.argsort(chance, kind="stable")
bands = pd.read_csv("results/bands.csv")
for column, values in (("actual", [y[g].mean() for g in np.array_split(order, 10)]),
                       ("profit_per_100", [100 * profit[g].sum() / lent[g].sum() for g in np.array_split(order, 10)])):
    check(f"risk groups: {column}", np.allclose(bands[column], values, atol=0.02 if column != "actual" else 2e-4))
cut = pd.read_csv("results/refuse.csv").query("method == 'model' and refused == 20").iloc[0]
top = order[::-1][:round(len(y) * .2)]
check("defaults in the riskiest 20%", abs(100 * y[top].sum() / y.sum() - cut.defaults_avoided) < 0.02, f"({100 * y[top].sum() / y.sum():.1f}%)")
wins = [np.array([y[g[np.argsort(chance[g])][len(g) // 2:]].mean() > y[g[np.argsort(chance[g])][:len(g) // 2]].mean()])
        for g in (np.flatnonzero(grade == k) for k in np.unique(grade)) if len(g) >= 1000]
check("riskier half defaults more within a grade", np.mean(wins) > 0.95, f"({int(np.sum(wins))} of {len(wins)} grades with 1,000+ loans)")

data, columns, chosen = common.load(), common.INPUTS[scores["chosen"]["inputs"]], scores["chosen"]
fake = data.copy()
late = fake.year == 2015
fake.loc[late, "defaulted"] = rng.integers(0, 2, late.sum())
fake.loc[late, "total_pymnt"] = 0.0
parts = common.split(fake)
again = common.build(chosen["model"], columns, chosen["settings"]).fit(parts["train"][columns], parts["train"].defaulted)
check("predictions do not change when 2015 outcomes are replaced", np.allclose(again.predict_proba(parts["test"][columns])[:, 1], chance, atol=1e-6))
mixed = parts["train"].defaulted.sample(frac=1, random_state=1).to_numpy()
nothing = common.build(chosen["model"], columns, chosen["settings"]).fit(parts["train"][columns], mixed)
score = auc(y, nothing.predict_proba(parts["test"][columns])[:, 1])
check("shuffled outcomes teach the model nothing", abs(score - 0.5) < 0.03, f"(AUC {score:.3f})")

print(f"\n{sum(checks)} of {len(checks)} checks passed.")
sys.exit(0 if all(checks) else 1)
