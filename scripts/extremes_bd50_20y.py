#!/usr/bin/env python3
"""
ETCCDI-type extremes over Bangladesh from raw RegCM5 BD50 3-hourly SRF output,
1986-2005 vs 2040-2059, with Welch t and Mann-Whitney significance tests.

Indices are computed per grid cell per year, then averaged over Bangladesh:
  Rx1day  max 1-day precipitation (mm)
  Rx5day  max 5-day precipitation (mm)
  R20mm   days with P >= 20 mm
  R95p    annual P on days above the 1986-2005 95th percentile of wet days (mm)
  SDII    mean P on wet days (>= 1 mm) (mm/day)
  CDD     longest run of dry days (< 1 mm), within the year
  TXx     max of daily maximum temperature (C)
  TNn     min of daily minimum temperature (C)
Daily max/min temperature come from the 3-hourly values (slightly damped vs
true extremes; the same for both periods, so the change is consistent).
Changes are the model's own signal (raw output), as is standard for extremes.

Run:  python3 extremes_bd50.py --files "output/BD50_SRF.*.nc" --out BC_50
"""
import argparse
import datetime
import glob
import os
import re

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import mannwhitneyu, ttest_ind

PERIODS = {"hist": (1986, 2005), "fut": (2040, 2059)}
WET = 1.0


def bangladesh():
    import cartopy.io.shapereader as shpreader
    from shapely.ops import unary_union
    shp = shpreader.natural_earth(resolution="10m", category="cultural",
                                  name="admin_0_countries")
    return unary_union([r.geometry for r in shpreader.Reader(shp).records()
                        if r.attributes.get("ADM0_A3") == "BGD"])


def inside(poly, lat2d, lon2d):
    try:
        import shapely
        return shapely.contains_xy(poly, lon2d, lat2d)
    except Exception:
        from shapely.geometry import Point
        from shapely.prepared import prep
        pp = prep(poly)
        return np.array([[pp.contains(Point(float(x), float(y)))
                          for x, y in zip(rx, ry)] for rx, ry in zip(lon2d, lat2d)])


def daily(files, y0, y1, mask):
    """Daily P (mm), Tmax, Tmin (C) for the Bangladesh cells: DataFrames (day x cell)."""
    P, TX, TN = [], [], []
    shift = datetime.timedelta(minutes=90)      # interval-end stamps -> centre
    for f in files:
        with xr.open_dataset(f, use_cftime=True) as ds:
            pr = ds["pr"].values
            ta = ds["tas"].values
            if ta.ndim == 4:
                ta = ta[:, 0]
            days = [(t - shift).strftime("%Y-%m-%d") for t in ds["time"].values]
        pr = pr[:, mask] * 86400.0
        ta = ta[:, mask]
        if np.nanmean(ta) > 100:
            ta = ta - 273.15
        P.append(pd.DataFrame(pr, index=days))
        TX.append(pd.DataFrame(ta, index=days))
    P = pd.concat(P).groupby(level=0).mean()        # mean rate (mm/day) = daily total
    T = pd.concat(TX)
    TXd, TNd = T.groupby(level=0).max(), T.groupby(level=0).min()
    yr = P.index.str[:4].astype(int)
    keep = (yr >= y0) & (yr <= y1)
    # drop incomplete days (fewer than 8 records) at file edges
    n = pd.concat(TX).groupby(level=0).size()
    full = (n == 8).reindex(P.index).values
    return P[keep & full], TXd[keep & full], TNd[keep & full]


def longest_run(b):
    best = cur = 0
    for v in b:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def indices(P, TX, TN, p95):
    rows = []
    for y, Py in P.groupby(P.index.str[:4]):
        a = Py.values                                   # day x cell
        wet = a >= WET
        r5 = pd.DataFrame(a).rolling(5).sum().max().values
        sdii = np.where(wet.sum(0) > 0, (a * wet).sum(0) / np.maximum(wet.sum(0), 1), np.nan)
        cdd = np.array([longest_run(a[:, c] < WET) for c in range(a.shape[1])])
        r95 = (a * (a > p95)).sum(0)
        rows.append({"Year": int(y),
                     "Rx1day": a.max(0).mean(), "Rx5day": np.nanmean(r5),
                     "R20mm": (a >= 20).sum(0).mean(), "R95p": r95.mean(),
                     "SDII": np.nanmean(sdii), "CDD": cdd.mean(),
                     "TXx": TX.loc[Py.index].values.max(0).mean(),
                     "TNn": TN.loc[Py.index].values.min(0).mean()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True)
    ap.add_argument("--out", default="BC_50")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    allf = {}
    for f in sorted(glob.glob(a.files)):
        m = re.search(r"SRF\.(\d{4})\d{6}\.nc$", os.path.basename(f))
        if m:
            allf.setdefault(int(m.group(1)), []).append(f)
    with xr.open_dataset(allf[min(allf)][0]) as ds:
        lat2d, lon2d = np.squeeze(ds["xlat"].values), np.squeeze(ds["xlon"].values)
    mask = inside(bangladesh(), lat2d, lon2d)
    print(f"Bangladesh cells: {int(mask.sum())}")

    res = {}
    p95 = None
    for k, (y0, y1) in PERIODS.items():
        files = [f for y in range(y0, y1 + 1) for f in allf.get(y, [])]
        # include the first file of the next year: it holds the 31 Dec 21:00 record
        files += allf.get(y1 + 1, [])[:1]
        print(f"{k}: {len(files)} files, reading ...", flush=True)
        P, TX, TN = daily(files, y0, y1, mask)
        print(f"  {len(P)} complete days ({P.index[0]} to {P.index[-1]})")
        if p95 is None:                                  # base period = hist
            p95 = np.array([np.percentile(P.values[:, c][P.values[:, c] >= WET], 95)
                            for c in range(P.shape[1])])
        res[k] = indices(P, TX, TN, p95)
        res[k].round(3).to_csv(os.path.join(a.out, f"extremes_{k}_by_year.csv"), index=False)

    h, f = res["hist"], res["fut"]
    rows = []
    for c in ["Rx1day", "Rx5day", "R20mm", "R95p", "SDII", "CDD", "TXx", "TNn"]:
        d = f[c].mean() - h[c].mean()
        rows.append({"Index": c, "Hist_1986-2005": h[c].mean(), "Fut_2040-2059": f[c].mean(),
                     "Change": d,
                     "Change_%": 100 * d / h[c].mean() if c not in ("TXx", "TNn") else np.nan,
                     "p_Welch": ttest_ind(f[c], h[c], equal_var=False).pvalue,
                     "p_MannWhitney": mannwhitneyu(f[c], h[c], alternative="two-sided").pvalue})
    s = pd.DataFrame(rows)
    s["significant_5%"] = (s.p_Welch < 0.05) & (s.p_MannWhitney < 0.05)
    s.round(3).to_csv(os.path.join(a.out, "extremes_change_significance.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\nBangladesh-mean extremes (raw RegCM5), 2040-2059 vs 1986-2005")
    print(s.round(3).to_string(index=False))
    print(f"\nSaved in {a.out}/")


if __name__ == "__main__":
    main()
