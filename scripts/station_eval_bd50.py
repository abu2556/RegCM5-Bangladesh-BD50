#!/usr/bin/env python3
"""
Evaluate RegCM5 BD50 historical temperature against BMD station observations,
1986-2005 (20 years), at each station with >= 90% of its 3-hourly values present.

Both sides use the same sampling: 8 values per day at 00, 03, ..., 21 UTC.
  daily mean = mean of the 8 values, daily max / min = max / min of the 8
  (a day counts only with all 8 values; a year counts with >= 90% of its days)
Model value = nearest grid cell to the station (50 km cells: point vs area).

Per station: annual and seasonal mean-T bias, bias of TXx (hottest day) and
TNn (coldest night) climatology, and the correlation of the 12-month cycle.

Run:
  python3 station_eval_bd50.py --files "output/BD50_SRF.*.nc" \
      --temp Temperature.csv --out BC_20y
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import xarray as xr

Y0, Y1 = 1986, 2005
SEAS = {"MAM": [3, 4, 5], "JJAS": [6, 7, 8, 9], "ON": [10, 11], "DJF": [12, 1, 2]}


def parse_bmd(path):
    """BMD 3-hourly file -> long table (idx, time, val) and station table."""
    rows, meta, stn = [], {}, None
    pat = re.compile(r"Station\s*:\s*(.+?)\s+Lat\.?\s*(\d+)\s*Deg\.?\s*(\d+)\s*Mts\.?\s*N"
                     r"\s+Long\.?\s*(\d+)\s*Deg\.?\s*(\d+)\s*Mts")
    for line in open(path, errors="replace"):
        m = pat.search(line)
        if m:
            stn = (m.group(1).strip(), int(m.group(2)) + int(m.group(3)) / 60,
                   int(m.group(4)) + int(m.group(5)) / 60)
            continue
        p = line.strip().rstrip(",").split(",")
        if len(p) > 5 and p[0].strip().isdigit() and p[1].strip().isdigit():
            idx, y, mo, h = (int(v) for v in p[:4])
            if not (Y0 <= y <= Y1):
                meta.setdefault(idx, stn)
                continue
            meta.setdefault(idx, stn)
            for d, v in enumerate(p[4:], 1):
                v = v.strip()
                rows.append((idx, y, mo, d, h, np.nan if (not v or "*" in v) else float(v)))
    df = pd.DataFrame(rows, columns=["idx", "year", "month", "day", "hour", "val"])
    st = pd.DataFrame.from_dict(meta, orient="index", columns=["station", "lat", "lon"])
    # drop impossible dates (e.g. 30 Feb columns)
    df["date"] = pd.to_datetime(dict(year=df.year, month=df.month, day=df.day), errors="coerce")
    return df.dropna(subset=["date"]), st


def daily_stats(df):
    """long (station, date, hour, val) -> daily mean/max/min with all 8 values."""
    g = df.groupby(["idx", "date"]).val
    d = pd.DataFrame({"n": g.count(), "tmean": g.mean(), "tmax": g.max(), "tmin": g.min()})
    return d[d.n == 8].drop(columns="n").reset_index()


def indices(d):
    """daily table -> per station: monthly climatology, TXx and TNn climatology."""
    d = d.assign(year=d.date.dt.year, month=d.date.dt.month)
    ndays = d.groupby(["idx", "year"]).size()
    good = ndays[ndays >= 0.9 * 365].index
    dy = d.set_index(["idx", "year"]).loc[good].reset_index()
    ann = dy.groupby(["idx", "year"]).agg(TXx=("tmax", "max"), TNn=("tmin", "min"))
    ext = ann.groupby("idx").mean()
    mon = d.groupby(["idx", "month"]).tmean.mean().unstack()
    return mon, ext, ann.groupby("idx").size().rename("n_years")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True)
    ap.add_argument("--temp", required=True)
    ap.add_argument("--out", default="BC_20y")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # ---- observations
    obs, st = parse_bmd(a.temp)
    od = daily_stats(obs)
    omon, oext, onyr = indices(od)
    keep = onyr[onyr >= 18].index                     # >= 18 of 20 good years
    st = st.loc[st.index.intersection(keep)]
    print(f"BMD stations with >= 18 good years in {Y0}-{Y1}: {len(st)}")

    # ---- model: nearest cell to each station
    files = sorted(f for f in glob.glob(a.files)
                   if re.search(r"SRF\.(\d{4})\d{6}\.nc$", f)
                   and (Y0 - 1) * 100 + 12 <= int(re.search(r"SRF\.(\d{6})", f).group(1)) <= Y1 * 100 + 12)
    with xr.open_dataset(files[0]) as ds:
        lat2d = np.squeeze(ds["xlat"].values)
        lon2d = np.squeeze(ds["xlon"].values)
    ij = {}
    for idx, r in st.iterrows():
        dist = (lat2d - r.lat) ** 2 + ((lon2d - r.lon) * np.cos(np.deg2rad(r.lat))) ** 2
        ij[idx] = np.unravel_index(np.argmin(dist), dist.shape)
    ii = np.array([v[0] for v in ij.values()])
    jj = np.array([v[1] for v in ij.values()])
    print(f"reading {len(files)} model files ...", flush=True)
    parts = []
    for f in files:
        with xr.open_dataset(f, use_cftime=True) as ds:
            ta = ds["tas"].values
            if ta.ndim == 4:
                ta = ta[:, 0]
            t = ds["time"].values
            v = ta[:, ii, jj]
        if np.nanmean(v) > 100:
            v = v - 273.15
        dts = pd.to_datetime([x.strftime("%Y-%m-%d %H:%M") for x in t])
        df = pd.DataFrame(v, index=dts, columns=list(ij.keys()))
        parts.append(df[(df.index.hour % 3 == 0) & (df.index.minute == 0)])
    m = pd.concat(parts)
    m = m[~m.index.duplicated()]
    m = m[(m.index.year >= Y0) & (m.index.year <= Y1)]
    ml = m.stack().rename("val").reset_index()
    ml.columns = ["time", "idx", "val"]
    ml["date"] = ml.time.dt.normalize()
    md = daily_stats(ml)
    mmon, mext, _ = indices(md)

    # ---- comparison per station
    rows = []
    for idx, r in st.iterrows():
        o, mo = omon.loc[idx], mmon.loc[idx]
        row = {"station": r.station, "lat": round(r.lat, 3), "lon": round(r.lon, 3),
               "T_obs_C": o.mean(), "T_model_C": mo.mean(), "T_bias_C": mo.mean() - o.mean()}
        for s, ms in SEAS.items():
            row[f"bias_{s}_C"] = mo.loc[ms].mean() - o.loc[ms].mean()
        row["cycle_corr"] = np.corrcoef(o.values, mo.values)[0, 1]
        row["TXx_obs_C"], row["TXx_model_C"] = oext.loc[idx, "TXx"], mext.loc[idx, "TXx"]
        row["TXx_bias_C"] = row["TXx_model_C"] - row["TXx_obs_C"]
        row["TNn_obs_C"], row["TNn_model_C"] = oext.loc[idx, "TNn"], mext.loc[idx, "TNn"]
        row["TNn_bias_C"] = row["TNn_model_C"] - row["TNn_obs_C"]
        rows.append(row)
    res = pd.DataFrame(rows, index=st.index).round(2)
    res.to_csv(os.path.join(a.out, "station_eval_temperature_1986-2005.csv"))
    cols = ["T_bias_C", "bias_MAM_C", "bias_JJAS_C", "bias_ON_C", "bias_DJF_C",
            "cycle_corr", "TXx_bias_C", "TNn_bias_C"]
    summ = res[cols].agg(["mean", "median", "min", "max"]).round(2)
    summ.to_csv(os.path.join(a.out, "station_eval_temperature_summary.csv"))
    pd.set_option("display.width", 200)
    print(res[["station", "T_obs_C", "T_model_C"] + cols].to_string())
    print("\nAcross stations:\n" + summ.to_string())
    print(f"\nSaved in {a.out}/")


if __name__ == "__main__":
    main()
