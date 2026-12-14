#!/usr/bin/env python3
"""
Daily quantile delta mapping (QDM; Cannon et al. 2015, J. Climate 28, 6938-6959)
of RegCM5 BD50 precipitation at Bangladesh Meteorological Department (BMD)
rain-gauge stations, calibrated on daily station rainfall 1986-2005 and applied
to the RCP8.5 run 2040-2059.

Per station and calendar month (all days of that month in the period):
  tau  = rank of each model day within its own period's sample
  P_BC = Q_obs(tau) * P_model / Q_model_hist(tau)          (multiplicative)
  Historical: P_BC = Q_obs(tau)  (plain quantile mapping)
Dry days: values below TRACE get a small random value before ranking (Cannon et
al. 2015) and corrected values below TRACE are set to 0, so QDM also removes the
model's extra drizzle days. Model value = nearest LAND grid cell of the station.

Stations: >= 18 years and >= 95 % of days present in 1986-2005.
Bangladesh result = mean over these stations.

Outputs (in --out):
  QDM_station_split_sample.csv     calibrate 1986-1995, correct 1996-2005, vs BMD
  QDM_station_evaluation.csv       1986-2005: BMD vs raw model vs QDM (network mean)
  QDM_station_seasonal_change.csv  2040-2059 vs 1986-2005 after QDM, with tests
  QDM_station_extremes_change.csv  extremes after QDM, with tests and BH correction
  QDM_station_by_station.csv       per-station annual, JJAS, Rx1day change
  QDM_station_daily.nc             corrected daily series at every station

Run:
  python3 qdm_station_bd50.py --files "output/BD50_SRF.*.nc" \
     --rain Rainfall_1981-2024_Jun.xlsx --coords Rainfall.csv \
     --domain input/BD50_DOMAIN000.nc --out BC_QDM
"""
import argparse
import glob
import os
import re
import warnings

warnings.filterwarnings("ignore", message="All-NaN slice")    # station-years with no data

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import mannwhitneyu, rankdata, ttest_ind

try:
    from scipy.stats import false_discovery_control
except ImportError:                                    # scipy < 1.11
    def false_discovery_control(p):
        p = np.asarray(p, float); n = len(p); o = np.argsort(p)
        q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
        out = np.empty(n); out[o] = np.minimum(q, 1); return out

HIST, FUT = (1986, 2005), (2040, 2059)
TRACE = 0.1                                           # mm/day
WET = 1.0                                             # mm/day
RNG = np.random.default_rng(42)
SEAS = {"MAM": [3, 4, 5], "JJAS": [6, 7, 8, 9], "ON": [10, 11], "DJF": [12, 1, 2],
        "Annual": list(range(1, 13))}


# ------------------------------------------------------------------ QDM core
def _jitter(x):
    x = np.asarray(x, float).copy()
    small = x < TRACE
    x[small] = RNG.uniform(1e-4, TRACE, small.sum())
    return x


def qdm(obs, mod_h, mod_x):
    """Correct mod_x given calibration samples obs and mod_h (one station-month)."""
    obs = obs[np.isfinite(obs)]
    if len(obs) < 30 or len(mod_h) < 30 or len(mod_x) == 0:
        return np.full(len(mod_x), np.nan)
    o, mh, mx = _jitter(obs), _jitter(mod_h), _jitter(mod_x)
    tau = (rankdata(mx) - 0.5) / len(mx)
    q_o, q_mh = np.quantile(o, tau), np.quantile(mh, tau)
    out = q_o * (mx / q_mh)
    out[(q_o < TRACE) | (out < TRACE)] = 0.0
    return out


def correct(obs, mod_h, mod_x):
    """obs, mod_h, mod_x: DataFrames (date x station). Returns corrected mod_x."""
    out = pd.DataFrame(np.nan, index=mod_x.index, columns=mod_x.columns)
    for m in range(1, 13):
        io, ih, ix = obs.index.month == m, mod_h.index.month == m, mod_x.index.month == m
        for s in mod_x.columns:
            out.loc[ix, s] = qdm(obs.loc[io, s].values, mod_h.loc[ih, s].values,
                                 mod_x.loc[ix, s].values)
    return out


# ------------------------------------------------------------------ inputs
def read_bmd(path):
    d = pd.read_excel(path, header=1, usecols=range(5))
    d.columns = ["station", "year", "month", "day", "rain"]
    d["station"] = d.station.astype(str).str.strip()
    d["rain"] = pd.to_numeric(d.rain, errors="coerce")             # '***' -> NaN
    d["date"] = pd.to_datetime(dict(year=d.year, month=d.month, day=d.day), errors="coerce")
    d = d.dropna(subset=["date"])
    d = d[(d.year >= HIST[0]) & (d.year <= HIST[1])]
    g = d.groupby("station").agg(years=("year", "nunique"),
                                 present=("rain", lambda v: v.notna().mean()))
    keep = g[(g.years >= 18) & (g.present >= 0.95)].index
    obs = d[d.station.isin(keep)].pivot_table(index="date", columns="station",
                                               values="rain", aggfunc="first")
    full = pd.date_range(f"{HIST[0]}-01-01", f"{HIST[1]}-12-31")
    return obs.reindex(full), sorted(set(g.index) - set(keep))


def read_coords(path):
    pat = re.compile(r"Station\s*:\s*(.+?)\s+Lat\.?\s*(\d+)\s*Deg\.?\s*(\d+)\s*Mts\.?\s*N"
                     r"\s+Long\.?\s*(\d+)\s*Deg\.?\s*(\d+)\s*Mts")
    c = {}
    for line in open(path, errors="replace"):
        m = pat.search(line)
        if m:
            c.setdefault(m.group(1).strip().lower(),
                         (int(m.group(2)) + int(m.group(3)) / 60,
                          int(m.group(4)) + int(m.group(5)) / 60))
    return c


def land_mask(domain, lat2d, lon2d):
    """Land mask on the SRF grid. The DOMAIN file covers the full grid (e.g. 64x64),
    the SRF output a smaller interior (e.g. 61x61), so the two are matched by lat/lon."""
    if domain and os.path.exists(domain):
        with xr.open_dataset(domain) as ds:
            if "mask" in ds:
                land = np.squeeze(ds["mask"].values) > 0.5
            elif "landuse" in ds:                     # BATS: 14 inland water, 15 ocean
                land = ~np.isin(np.round(np.squeeze(ds["landuse"].values)), [14, 15])
            else:
                land = None
            if land is not None:
                dlat, dlon = np.squeeze(ds["xlat"].values), np.squeeze(ds["xlon"].values)
        if land is not None:
            if land.shape == lat2d.shape:
                return land
            # offset of the SRF grid inside the DOMAIN grid
            d0 = (dlat - lat2d[0, 0]) ** 2 + (dlon - lon2d[0, 0]) ** 2
            i0, j0 = np.unravel_index(np.argmin(d0), d0.shape)
            ny, nx = lat2d.shape
            if i0 + ny <= dlat.shape[0] and j0 + nx <= dlat.shape[1]:
                err = max(np.abs(dlat[i0:i0 + ny, j0:j0 + nx] - lat2d).max(),
                          np.abs(dlon[i0:i0 + ny, j0:j0 + nx] - lon2d).max())
                if err < 0.01:
                    print(f"  land mask: DOMAIN {dlat.shape} -> SRF {lat2d.shape}, offset ({i0},{j0})")
                    return land[i0:i0 + ny, j0:j0 + nx]
            # fallback: nearest DOMAIN cell for every SRF cell
            print("  land mask: grids not aligned, using nearest DOMAIN cell")
            out = np.zeros(lat2d.shape, bool)
            for i in range(ny):
                for j in range(nx):
                    d = (dlat - lat2d[i, j]) ** 2 + (dlon - lon2d[i, j]) ** 2
                    out[i, j] = land.flat[np.argmin(d)]
            return out
    print("  WARNING: no land mask found; using the nearest cell of any kind")
    return np.ones(lat2d.shape, bool)


def open_srf(f):
    try:                                              # xarray >= 2025.01
        return xr.open_dataset(f, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
    except AttributeError:                            # older xarray (Ubuntu apt)
        return xr.open_dataset(f, use_cftime=True)


def model_daily(files, y0, y1, ii, jj, names):
    key = lambda f: int(re.search(r"SRF\.(\d{6})", f).group(1))
    sel = [f for f in files if y0 * 100 + 1 <= key(f) <= y1 * 100 + 12]
    sel += [f for f in files if key(f) == (y1 + 1) * 100 + 1]     # last record of the period
    print(f"  reading {len(sel)} files for {y0}-{y1} ...", flush=True)
    parts, shift = [], pd.Timedelta(minutes=90)
    for f in sel:
        with open_srf(f) as ds:
            pr = ds["pr"].values[:, ii, jj] * 86400.0
            t = pd.to_datetime([x.strftime("%Y-%m-%d %H:%M") for x in ds["time"].values])
        parts.append(pd.DataFrame(pr, index=t, columns=names))
    df = pd.concat(parts)
    ndup = df.index.duplicated().sum()
    if ndup:                                          # overlapping files after a restart
        print(f"  {ndup} repeated 3-hourly records removed")
        df = df[~df.index.duplicated(keep="first")]
    df.index = (df.index - shift).normalize()
    g = df.groupby(level=0)
    daily = g.mean()[g.size() == 8]
    return daily[(daily.index.year >= y0) & (daily.index.year <= y1)]


# ------------------------------------------------------------------ statistics
def season_totals(df, months):
    x = df[df.index.month.isin(months)]
    tot = x.groupby(x.index.year).sum(min_count=1)
    n = x.groupby(x.index.year).count()
    ndays = x.groupby(x.index.year).size()
    return tot.where(n.ge(0.9 * ndays.values[:, None]))             # NaN if > 10 % missing


def longest_run(b):
    best = cur = 0
    for v in b:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def extremes(df, p95):
    """Per station and year -> network mean per year."""
    rows = []
    for y, a in df.groupby(df.index.year):
        if a.notna().mean().mean() < 0.9:
            continue
        v = a.values
        wet = v >= WET
        r = {"Rx1day": np.nanmax(v, 0),
             "Rx5day": a.rolling(5).sum().max().values,
             "R20mm": (v >= 20).sum(0).astype(float),
             "R95p": np.nansum(np.where(v > p95, v, 0), 0),
             "SDII": np.nansum(np.where(wet, v, 0), 0) / np.maximum(wet.sum(0), 1),
             "CDD": np.array([longest_run(np.nan_to_num(v[:, c], nan=0) < WET)
                              for c in range(v.shape[1])], float),
             "WetDays": wet.sum(0).astype(float)}
        rows.append({"Year": y, **{k: np.nanmean(x) for k, x in r.items()}})
    return pd.DataFrame(rows).set_index("Year")


def compare(h, f):
    rows = []
    for c in h.columns:
        hv, fv = h[c].dropna(), f[c].dropna()
        d = fv.mean() - hv.mean()
        rows.append({"Index": c, "QDM_1986-2005": hv.mean(), "QDM_2040-2059": fv.mean(),
                     "Change": d, "Change_%": 100 * d / hv.mean(),
                     "p_Welch": ttest_ind(fv, hv, equal_var=False).pvalue,
                     "p_MannWhitney": mannwhitneyu(fv, hv, alternative="two-sided").pvalue})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True)
    ap.add_argument("--rain", required=True)
    ap.add_argument("--coords", required=True)
    ap.add_argument("--domain")
    ap.add_argument("--out", default="BC_QDM")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    obs, dropped = read_bmd(a.rain)
    coords = read_coords(a.coords)
    names = [s for s in obs.columns if s.lower() in coords]
    nocoord = [s for s in obs.columns if s.lower() not in coords]
    obs = obs[names]
    print(f"BMD stations used: {len(names)}; dropped (too few years/days): {dropped}"
          + (f"; no coordinates: {nocoord}" if nocoord else ""))

    files = sorted(f for f in glob.glob(a.files) if re.search(r"SRF\.\d{10}\.nc$", f))
    with xr.open_dataset(files[0]) as ds:
        lat2d, lon2d = np.squeeze(ds["xlat"].values), np.squeeze(ds["xlon"].values)
    land = land_mask(a.domain, lat2d, lon2d)
    ii, jj = [], []
    for s in names:
        la, lo = coords[s.lower()]
        dist = (lat2d - la) ** 2 + ((lon2d - lo) * np.cos(np.deg2rad(la))) ** 2
        dist = np.where(land, dist, np.inf)
        i, j = np.unravel_index(np.argmin(dist), dist.shape)
        ii.append(i); jj.append(j)
    ii, jj = np.array(ii), np.array(jj)

    mh = model_daily(files, *HIST, ii, jj, names)
    mf = model_daily(files, *FUT, ii, jj, names)
    obs = obs.reindex(mh.index)
    print(f"days: model hist {len(mh)}, model fut {len(mf)}; BMD values present "
          f"{100 * obs.notna().mean().mean():.1f} %")

    # ---- QDM
    bh = correct(obs, mh, mh)
    bf = correct(obs, mh, mf)

    # ---- split-sample check: calibrate 1986-1995, correct 1996-2005
    e1, e2 = obs.index.year <= 1995, obs.index.year >= 1996
    bv = correct(obs[e1], mh[e1], mh[e2])
    rows = []
    for lab, df in (("BMD 1996-2005", obs[e2]), ("RegCM5 raw 1996-2005", mh[e2]),
                    ("RegCM5 QDM 1996-2005 (calibrated 1986-1995)", bv)):
        r = {"Series": lab}
        for k, ms in SEAS.items():
            r[f"P_{k}_mm"] = season_totals(df.where(obs[e2].notna()), ms).mean().mean()
        ex = extremes(df.where(obs[e2].notna()), np.full(len(names), np.inf))
        r["Rx1day_mm"], r["WetDays"] = ex.Rx1day.mean(), ex.WetDays.mean()
        rows.append(r)
    val = pd.DataFrame(rows).round(1)
    val.to_csv(os.path.join(a.out, "QDM_station_split_sample.csv"), index=False)

    # ---- evaluation 1986-2005 and seasonal change
    p95 = np.array([np.nanpercentile(obs[s][obs[s] >= WET], 95) for s in names])
    ev, rows = {}, []
    for lab, df in (("BMD", obs), ("RegCM5 raw", mh.where(obs.notna())),
                    ("RegCM5 QDM", bh.where(obs.notna()))):
        ex = extremes(df, p95)
        ev[lab] = {**{f"P_{k}_mm": season_totals(df, ms).mean().mean() for k, ms in SEAS.items()},
                   **ex.mean().to_dict()}
    pd.DataFrame(ev).round(2).to_csv(os.path.join(a.out, "QDM_station_evaluation.csv"))

    for k, ms in SEAS.items():
        h = season_totals(bh, ms).mean(axis=1)       # network mean per year
        f = season_totals(bf, ms).mean(axis=1)
        rh = season_totals(mh, ms).mean(axis=1)
        rf = season_totals(mf, ms).mean(axis=1)
        rows.append({"Season": k, "BMD_1986-2005_mm": season_totals(obs, ms).mean().mean(),
                     "Raw_change_%": 100 * (rf.mean() / rh.mean() - 1),
                     "QDM_1986-2005_mm": h.mean(), "QDM_2040-2059_mm": f.mean(),
                     "QDM_change_%": 100 * (f.mean() / h.mean() - 1),
                     "p_Welch": ttest_ind(f, h, equal_var=False).pvalue,
                     "p_MannWhitney": mannwhitneyu(f, h, alternative="two-sided").pvalue})
    seas = pd.DataFrame(rows)
    seas["p_Welch_BH"] = list(false_discovery_control(seas.p_Welch.values[:4])) + [np.nan]
    seas["p_MW_BH"] = list(false_discovery_control(seas.p_MannWhitney.values[:4])) + [np.nan]
    seas.round(3).to_csv(os.path.join(a.out, "QDM_station_seasonal_change.csv"), index=False)

    # ---- extremes change after QDM
    ch = compare(extremes(bh, p95), extremes(bf, p95))
    rain = ch.Index != "WetDays"
    ch.loc[rain, "p_Welch_BH"] = false_discovery_control(ch.loc[rain, "p_Welch"].values)
    ch.loc[rain, "p_MW_BH"] = false_discovery_control(ch.loc[rain, "p_MannWhitney"].values)
    ch["significant_BH_both"] = (ch.p_Welch_BH < 0.05) & (ch.p_MW_BH < 0.05)
    ch.round(3).to_csv(os.path.join(a.out, "QDM_station_extremes_change.csv"), index=False)

    # ---- per station
    rows = []
    for s, la_lo in zip(names, [coords[n.lower()] for n in names]):
        ah, af = season_totals(bh[[s]], SEAS["Annual"])[s], season_totals(bf[[s]], SEAS["Annual"])[s]
        jh, jf = season_totals(bh[[s]], SEAS["JJAS"])[s], season_totals(bf[[s]], SEAS["JJAS"])[s]
        xh = bh[s].groupby(bh.index.year).max(); xf = bf[s].groupby(bf.index.year).max()
        rows.append({"station": s, "lat": round(la_lo[0], 3), "lon": round(la_lo[1], 3),
                     "Annual_1986-2005_mm": ah.mean(), "Annual_change_%": 100 * (af.mean() / ah.mean() - 1),
                     "JJAS_change_%": 100 * (jf.mean() / jh.mean() - 1),
                     "Rx1day_1986-2005_mm": xh.mean(), "Rx1day_change_%": 100 * (xf.mean() / xh.mean() - 1),
                     "Rx1day_p_Welch": ttest_ind(xf, xh, equal_var=False).pvalue})
    pd.DataFrame(rows).round(2).to_csv(os.path.join(a.out, "QDM_station_by_station.csv"), index=False)

    xr.Dataset({"pr_qdm_hist": (("time_h", "station"), bh.values.astype("f4")),
                "pr_qdm_fut": (("time_f", "station"), bf.values.astype("f4")),
                "pr_obs": (("time_h", "station"), obs.values.astype("f4")),
                "lat": ("station", [coords[n.lower()][0] for n in names]),
                "lon": ("station", [coords[n.lower()][1] for n in names])},
               coords={"time_h": bh.index, "time_f": bf.index, "station": names}).to_netcdf(
        os.path.join(a.out, "QDM_station_daily.nc"))

    pd.set_option("display.width", 230)
    print("\nSplit-sample check (network mean, 1996-2005):\n" + val.to_string(index=False))
    print("\nEvaluation 1986-2005 (network mean):\n" + pd.DataFrame(ev).round(1).to_string())
    print("\nSeasonal rainfall change after QDM:\n" + seas.round(3).to_string(index=False))
    print("\nExtremes change after QDM:\n" + ch.round(3).to_string(index=False))
    print(f"\nSaved in {a.out}/")


if __name__ == "__main__":
    main()
