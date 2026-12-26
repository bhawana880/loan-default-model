"""Step 1: get to know the loans."""
from common import load

df = load()
print(f"{len(df):,} finished 36-month loans, {df.defaulted.mean():.1%} defaulted")
print(f"Loans with no income or no FICO score: {(df.annual_inc.isna() | df.fico.isna()).sum()}")
print(df.groupby("year").defaulted.agg(loans="size", default_rate="mean").round(4))
print(df.groupby("grade").defaulted.agg(loans="size", default_rate="mean").round(4))
