"""Step 3: is the model useful on top of the lender's grade, and what happens if a lender acts on it?"""
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from common import CATEGORIES, INPUTS, load, split

test = split(load())["test"].copy()
test["chance"] = pd.read_csv("results/predictions.csv", index_col="row").chance
test["profit"] = test.total_pymnt - test.funded_amnt        # all payments received minus the money lent

# 1. Ten equal groups, from safest to riskiest
test["band"] = pd.qcut(test.chance.rank(method="first"), 10, labels=range(1, 11)).astype(int)
bands = test.groupby("band").agg(loans=("chance", "size"), predicted=("chance", "mean"), actual=("defaulted", "mean"),
                                 lent=("funded_amnt", "sum"), profit=("profit", "sum"))
bands["profit_per_100"] = 100 * bands.profit / bands.lent
bands.to_csv("results/bands.csv")
print(bands.round(4))

# 2. Compare loans with the same lender grade (A1 to G5): the half the model finds safer against the riskier half
test["riskier_half"] = test.groupby("sub_grade").chance.rank(pct=True) > 0.5
same = test.groupby(["grade", "riskier_half"]).defaulted.agg(["mean", "size"]).unstack()
same.columns = ["safer", "riskier", "safer_loans", "riskier_loans"]
same.to_csv("results/same_grade.csv")
half = test.groupby("riskier_half").defaulted.mean()
print(same.round(4), f"\nAll grades: safer half {half[False]:.1%}, riskier half {half[True]:.1%} default")

# 3. Refuse the riskiest loans, by the model or by the lender's grade
order = {"model": test.chance, "grade": test.sub_grade_num + np.random.default_rng(0).random(len(test)) / 2}   # random within a grade
rows = []
for method, risk in order.items():
    t = test.iloc[np.argsort(-risk.to_numpy())]
    for share in range(0, 51):
        n = round(len(t) * share / 100)
        out, kept = t.iloc[:n], t.iloc[n:]
        rows.append([method, share, 100 * out.defaulted.sum() / t.defaulted.sum(), 100 * (1 - out.defaulted).sum() / (1 - t.defaulted).sum(),
                     100 * kept.defaulted.mean(), 100 * kept.profit.sum() / kept.funded_amnt.sum(), out.profit.sum() / 1e6])
cut = pd.DataFrame(rows, columns=["method", "refused", "defaults_avoided", "good_refused", "default_rate_left", "profit_per_100", "profit_given_up_m"])
cut.to_csv("results/refuse.csv", index=False)
print(cut[cut.refused.isin([5, 10, 20, 30])].round(2).to_string(index=False))

# 4. What the model looks at (SHAP values), as a share of the total effect
model = joblib.load("results/model.pkl")
x = model[0].transform(test[INPUTS["borrower details and lender grade"]])
effect = model[-1].get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[:, :-1]
names = [next((c for c in CATEGORIES if n.startswith(c)), n) for n in model[0].get_feature_names_out()]
effect = pd.DataFrame(effect).T.groupby(names).sum().T        # add up the parts of each category
drivers = effect.abs().mean().sort_values(ascending=False)
drivers = (100 * drivers / drivers.sum()).rename("share").rename_axis("input")
drivers.to_csv("results/drivers.csv")
print(drivers.round(1))
