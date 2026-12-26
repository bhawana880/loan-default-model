"""Step 2: choose settings on 2014 loans, train on 2012 to 2014, then test once on 2015."""
import json
from concurrent.futures import ThreadPoolExecutor

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import INPUTS, build, load, split

OPTIONS = {"Logistic Regression": [{"alpha": 100.0}, {"alpha": 1.0}],
           "XGBoost": [{"max_depth": d, "n_estimators": n} for d, n in ((3, 200), (3, 400), (5, 150), (5, 300))]}

parts = split(load())
fit, choose, train, test = (parts[p] for p in ("fit", "choose", "train", "test"))
print({name: f"{len(p):,}" for name, p in parts.items()}, flush=True)


def run(job):
    kind, inputs = job
    columns = INPUTS[inputs]

    def score(settings):
        model = build(kind, columns, settings).fit(fit[columns], fit.defaulted)
        return roc_auc_score(choose.defaulted, model.predict_proba(choose[columns])[:, 1])
    tried = [(score(s), s) for s in OPTIONS[kind]]
    best, settings = max(tried, key=lambda t: t[0])
    model = build(kind, columns, settings).fit(train[columns], train.defaulted)
    chance = model.predict_proba(test[columns])[:, 1]
    return {"model": kind, "inputs": inputs, "settings": settings, "auc_2014": best,
            "auc_2015": roc_auc_score(test.defaulted, chance)}, model, chance


with ThreadPoolExecutor(2) as pool:
    results = list(pool.map(run, [(kind, inputs) for kind in OPTIONS for inputs in INPUTS]))
for r, _, _ in results:
    print(f"{r['model']:20} {r['inputs']:34} 2014: {r['auc_2014']:.4f}   2015: {r['auc_2015']:.4f}   {r['settings']}")
grade = roc_auc_score(test.defaulted, test.sub_grade_num)
print(f"{'Lender grade alone':55} {'':14} 2015: {grade:.4f}")

best, model, chance = max(results, key=lambda r: r[0]["auc_2014"])       # picked on 2014, not on the test year
print(f"\nChosen: {best['model']} with {best['inputs']}")
json.dump({"models": [r[0] for r in results], "chosen": best, "lender_grade_auc": grade},
          open("results/scores.json", "w"), indent=1)
joblib.dump(model, "results/model.pkl")
borrower_only = next(r[1] for r in results if r[0]["model"] == "XGBoost" and r[0]["inputs"] == "borrower details")
joblib.dump(borrower_only, "results/model_borrower_only.pkl")
pd.DataFrame({"chance": chance}, index=test.index).to_csv("results/predictions.csv", index_label="row")
