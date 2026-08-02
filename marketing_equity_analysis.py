"""
Marketing-Channel and Insurance-Coverage Equity Analysis
Four-branch dental practice capstone (BUSA 695 / Health Informatics)

Tests whether patient-acquisition channels and insurance coverage
differ by a name-origin-based proxy for likely Spanish-speaking
patients, then validates that proxy against a confirmed-language
subset before trusting the result.
"""

import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm

df = pd.read_excel("SP26_BUSA695_marketing_data_update.xlsx")

# --- Chi-square test 1: insurance coverage by proxy language group ---
ct = pd.crosstab(df["HasInsurance"], df["Spanish_Likelihood"])
chi2, p, dof, expected = stats.chi2_contingency(ct)
n = ct.sum().sum()
cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
print(f"Insurance coverage: chi2={chi2:.2f}, p={p:.4g}, Cramer's V={cramers_v:.3f}")

# --- Adjusted logistic regression: does the gap survive controls? ---
model_df = df[df["Estimated_Gender"] != "Unknown"].copy()
model_df["Spanish_High"] = (model_df["Spanish_Likelihood"] == "High").astype(int)
model_df["Gender_Male"] = (model_df["Estimated_Gender"] == "Male").astype(int)
model_df = pd.get_dummies(model_df, columns=["Branch"], drop_first=True)

X = model_df[["Spanish_High", "FamilySize", "Gender_Male", "HasReferral"] +
             [c for c in model_df.columns if c.startswith("Branch_")]].astype(float)
X = sm.add_constant(X)
y = model_df["HasInsurance"].astype(float)

logit = sm.Logit(y, X).fit(disp=0)
odds_ratios = np.exp(logit.params)
print(f"Adjusted OR (Spanish_High): {odds_ratios['Spanish_High']:.3f}")

# --- Sensitivity check: does the finding hold on confirmed language data? ---
confirmed = df[df["Language"] != "Unknown"].copy()
confirmed["True_Spanish"] = (confirmed["Language"] == "spa").astype(int)
ct_confirmed = pd.crosstab(confirmed["True_Spanish"], confirmed["HasInsurance"])
chi2_c, p_c, _, _ = stats.chi2_contingency(ct_confirmed)
n_c = ct_confirmed.sum().sum()
cramers_v_c = np.sqrt(chi2_c / (n_c * (min(ct_confirmed.shape) - 1)))
print(f"Confirmed-language check: Cramer's V={cramers_v_c:.3f} "
      f"(vs. {cramers_v:.3f} on the full-sample proxy)")
