#!/usr/bin/env python3
"""
Significance of the projected change, Bangladesh mean, per season.
Bias-corrected RegCM5: 1986-2005 (20 yr) vs 2040-2059 (20 yr).
Welch t-test (unequal variances) and Mann-Whitney U, two-sided.
DJF uses Dec, Jan, Feb of the same calendar year.

Run:  python3 sig_test.py BC_50/BC_results_hist1986-2005_CRU.xlsx
"""
import sys

import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind

SEAS = {"Pre-monsoon (MAM)": [3, 4, 5], "Monsoon (JJAS)": [6, 7, 8, 9],
        "Post-monsoon (ON)": [10, 11], "Winter (DJF)": [12, 1, 2],
        "Annual": list(range(1, 13))}

x = sys.argv[1] if len(sys.argv) > 1 else "BC_50/BC_results_hist1986-2005_CRU.xlsx"
h = pd.read_excel(x, sheet_name="Hist_1986-2005_vs_CRU")
f = pd.read_excel(x, sheet_name="Future_2040-2059_BC")
h = h.rename(columns={"P_RegCM5_BC_mm": "P", "T_RegCM5_BC_degC": "T"})
f = f.rename(columns={"Precipitation_mm_BC": "P", "Temperature_degC_BC": "T"})

rows = []
for s, ms in SEAS.items():
    hp = h[h.Month.isin(ms)].groupby("Year").P.sum()
    fp = f[f.Month.isin(ms)].groupby("Year").P.sum()
    ht = h[h.Month.isin(ms)].groupby("Year").T.mean()
    ft = f[f.Month.isin(ms)].groupby("Year").T.mean()
    rows.append({
        "Season": s,
        "P_hist_mm": hp.mean(), "P_fut_mm": fp.mean(),
        "P_change_%": 100 * (fp.mean() / hp.mean() - 1),
        "P_p_Welch": ttest_ind(fp, hp, equal_var=False).pvalue,
        "P_p_MannWhitney": mannwhitneyu(fp, hp, alternative="two-sided").pvalue,
        "T_hist_C": ht.mean(), "T_fut_C": ft.mean(),
        "T_change_C": ft.mean() - ht.mean(),
        "T_p_Welch": ttest_ind(ft, ht, equal_var=False).pvalue,
    })
r = pd.DataFrame(rows)
r["P_significant_5%"] = (r.P_p_Welch < 0.05) & (r.P_p_MannWhitney < 0.05)
r["T_significant_5%"] = r.T_p_Welch < 0.05
pd.set_option("display.width", 250)
print(r.round(3).to_string(index=False))
out = x.replace(".xlsx", "_significance.csv")
r.round(4).to_csv(out, index=False)
print(f"\nSaved {out}")
