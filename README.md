# Loan Default Model

**Python (Pandas) · XGBoost · Scikit-learn · SHAP**

![Dashboard](images/dashboard.png)

## Problem statement

Lending Club gave every loan a grade from A1 to G5 to show how risky it was. Loans with the same grade got similar interest rates, but they were not equally safe. If a lender could see which borrowers are riskier than their grade suggests, it could charge them properly or lend them less.

I wanted to answer three questions:

1. Can a model rank risky loans better than the lender's own grade?
2. Does it find risk that the grade misses?
3. What would happen if the lender refused the riskiest loans?

## My approach

1. **Chose loans with a known ending.** I used 589,488 loans with a 36-month term from 2012 to 2015, because 99.98% of them had finished. Newer loans were still running, which would distort the default rate.
2. **Removed fields that give away the answer.** Payments received and loan status are only known after the money is lent, so the model never sees them.
3. **Split by time.** I chose the settings on 2014 loans, trained on 306,462 loans from 2012 to 2014, and tested on 283,026 loans from 2015.
4. **Compared five methods.** These are the lender's grade alone, and logistic regression and XGBoost, each with and without the lender's grade and interest rate.
5. **Looked beyond the score.** I compared loans with the same grade, and worked out the profit of each risk group.
6. **Checked the results.** A separate script works the scores out again from the raw data. It also replaces all 2015 outcomes with random ones and confirms that the predictions stay the same. All 10 checks pass.

## My results

AUC shows how well a method ranks risky loans above safe ones. 0.5 is guessing and 1 is perfect.

| Method | AUC on 2015 loans |
|---|---|
| Logistic regression, borrower details only | 0.649 |
| XGBoost, borrower details only | 0.654 |
| Lender's grade alone | 0.679 |
| Logistic regression, all inputs | 0.687 |
| **XGBoost, all inputs** | **0.691** |

- **The model beats the lender's grade, but only by a little.** The gap is small and not luck (95% range 0.011 to 0.014).
- **It finds risk that the grade misses.** Among loans with the same grade, the half it ranks as riskier defaulted **17.4%** of the time, against **12.4%** for the other half.
- **The riskiest 20% of loans held 38% of all defaults.** Using the lender's grade, it would be 36%.
- **The riskiest tenth earned far less.** It made $2.56 for every $100 lent over the whole loan, against $7.00 to $7.69 for the safest five tenths. That is before running costs.
- **The lender's grade matters most.** It has the largest effect on predictions, followed by the interest rate, debt compared to income, and income.

### What I recommend

**Use the model to check loans within each grade, not to replace the grade.** The riskiest tenth should be priced higher, limited or reviewed by a person.

I would not simply refuse the riskiest 20%. It avoids 38% of defaults, but it also turns away 17% of good borrowers and gives up $25.8M of profit, because even risky loans made some money.

### Limits

- Only approved loans are in the data, so the model says nothing about people who were refused.
- The model predicts slightly too few defaults (12.8% against 14.9%), because defaults rose in 2015. It would need adjusting before real use.
- Logistic regression is almost as good (0.687) and easier to explain, so a lender might prefer it.
- Profit does not include running costs or the lender's own cost of borrowing. The riskiest loans could lose money after those.
- The state a borrower lives in can act as a stand-in for race or income. It would need a fairness review before real use.

## Project files

| File | What it does |
|---|---|
| `data/loans.csv.gz` | The loans used, with loan IDs removed |
| `prepare_data.py` | Makes that file from the full Kaggle file (not needed to run the project) |
| `common.py` | Loads the data and holds the inputs, the split and the models |
| `step1_check_data.py` | Checks the data |
| `step2_train.py` | Chooses the settings, trains and tests |
| `step3_value.py` | Compares loans within a grade, works out profit and explains the model (SHAP) |
| `check_results.py` | Works the scores out again and looks for data leaks |
| `make_dashboard.py` | Builds the dashboard |
| `dashboard/index.html` | The dashboard, download it and open it in a browser |

## How to run it

```
pip install -r requirements.txt
python run_all.py
```

This takes about one minute.

## Data source

[All Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club) on Kaggle, listed there as CC0: Public Domain.
