"""Build the web dashboard from the result files. It holds group totals only."""
import json

import pandas as pd


def table(name):
    return pd.read_csv(f"results/{name}.csv")


scores = json.load(open("results/scores.json"))
cut = table("refuse").round(3)
data = {
    "refuse": {m: d.drop(columns=["method", "refused"]).values.tolist() for m, d in cut.groupby("method")},
    "bands": table("bands").round(4).values.tolist(),
    "same": table("same_grade").round(4).values.tolist(),
    "scores": [["Lender grade alone", scores["lender_grade_auc"]]] + [[f"{m['model']}, {m['inputs']}", m["auc_2015"]] for m in scores["models"]],
    "drivers": table("drivers").round(1).head(8).values.tolist(),
}
with open("dashboard/template.html", encoding="utf-8") as t:
    page = t.read()
assert page.count("/*DATA*/") == 1
page = page.replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
with open("dashboard/index.html", "w", encoding="utf-8") as out:
    out.write(page)
print(f"dashboard/index.html: {len(page) / 1024:,.0f} KB")
