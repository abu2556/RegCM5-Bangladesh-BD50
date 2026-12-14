#!/usr/bin/env python3
"""
Monthly linear-scaling bias correction of RegCM5 (Bangladesh) using a
HISTORICAL calibration period, then application to the RCP8.5 future.

  Calibration : RegCM5 driven by CNRM-CM5 historical, 1986-2005  vs  CRU TS 4.09
  Application : RegCM5 driven by CNRM-CM5 RCP8.5,     2040-2059

  T_add(m)  = mean_T_CRU(m) - mean_T_hist(m)          (deg C, additive)
  P_mult(m) = mean_P_CRU(m) / mean_P_hist(m)          (multiplicative)
  T_BC(t)   = T_fut(t) + T_add(m)
  P_BC(t)   = P_fut(t) * P_mult(m)                     (Rahman et al. 2021, Eq. 5)

All averages and maps are over Bangladesh only (Natural Earth border, via
cartopy), with the same mask for the historical and the future run. CRU is
put on the model grid by nearest neighbour, so coastal cells are kept.
Needs: xarray scipy netCDF4 pandas openpyxl matplotlib cartopy shapely

Run (one line):
  python bc_hist_cru.py \
    --hist-pr pr-mm-day-out_lonlat.nc  --hist-tas temp-c-out_lonlat.nc \
    --fut-pr  <future pr file used in your report>  --fut-tas <future temp file> \
    --cru-pre "cru_ts4.09.*.pre.dat.nc"  --cru-tmp "cru_ts4.09.*.tmp.dat.nc" \
    --out BC_hist
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

CAL = ("1986-01-01", "2005-12-31")
FUT = ("2040-01-01", "2059-12-31")
BBOX = dict(lat=(20.5, 26.75), lon=(88.0, 92.75))     # same box as the report
MIN_P = 1.0          # mm/month: model month this dry -> factor set to 1
SEASONS = {"Pre-monsoon (MAM)": [3, 4, 5], "Monsoon (JJAS)": [6, 7, 8, 9],
           "Post-monsoon (ON)": [10, 11], "Winter (DJF)": [12, 1, 2],
           "Annual": list(range(1, 13))}
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ----------------------------------------------------------------- reading
PREFER = ("pr", "tas", "pre", "tmp", "precip", "temp", "t2m")


def open_var(pattern, pad=0.0):
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"No file matches: {pattern}")
    ds = xr.open_mfdataset(files, combine="by_coords", use_cftime=True)
    cands = [v for v in ds.data_vars
             if "time" in ds[v].dims and ds[v].ndim >= 3 and "bnds" not in v
             and v != "stn"]
    cands.sort(key=lambda v: 0 if v in PREFER else 1)
    if not cands:
        raise SystemExit(f"No (time, lat, lon) variable in {pattern}")
    da = ds[cands[0]]
    ren = {}
    for old, new in (("latitude", "lat"), ("longitude", "lon")):
        if old in da.dims or old in da.coords:
            ren[old] = new
    da = da.rename(ren).squeeze(drop=True)
    if da["lat"].ndim != 1:
        raise SystemExit(f"{pattern}: not on a regular lat/lon grid")
    da = da.sortby("lat").sortby("lon")
    da = da.sel(lat=slice(BBOX["lat"][0] - pad, BBOX["lat"][1] + pad),
                lon=slice(BBOX["lon"][0] - pad, BBOX["lon"][1] + pad))
    try:
        t = da["time"].values[:50]
        step_h = np.median([(t[i + 1] - t[i]).total_seconds() / 3600
                            for i in range(len(t) - 1)])
    except Exception:
        step_h = np.nan
    print(f"  {os.path.basename(files[0])}: var='{cands[0]}', "
          f"units='{da.attrs.get('units', '?')}', time step ~ {step_h:.0f} h, "
          f"{str(da.time.values[0])[:10]} to {str(da.time.values[-1])[:10]}")
    return da


def monthly_pr(da):
    """mm/day (or kg m-2 s-1) at any time step -> monthly total mm/month."""
    u = str(da.attrs.get("units", "")).replace(" ", "").lower()
    if "s-1" in u or "/s" in u or "s**-1" in u:
        da = da * 86400.0
    mon = da.resample(time="MS").mean()
    nd = xr.DataArray(mon["time"].dt.days_in_month.values,
                      coords={"time": mon["time"]}, dims="time")
    return (mon * nd).load()


def monthly_tas(da):
    mon = da.resample(time="MS").mean().load()
    return mon - 273.15 if float(mon.mean()) > 100 else mon


def bangladesh():
    """Bangladesh polygon from Natural Earth (downloaded once by cartopy)."""
    import cartopy.io.shapereader as shpreader
    from shapely.ops import unary_union
    shp = shpreader.natural_earth(resolution="10m", category="cultural",
                                  name="admin_0_countries")
    g = [r.geometry for r in shpreader.Reader(shp).records()
         if r.attributes.get("ADM0_A3") == "BGD"]
    if not g:
        raise SystemExit("Bangladesh not found in Natural Earth file")
    return unary_union(g)


def inside(poly, lat, lon):
    """Boolean (lat, lon) array: grid point inside poly."""
    from shapely.geometry import Point
    from shapely.prepared import prep
    pp = prep(poly)
    return np.array([[pp.contains(Point(float(x), float(y))) for x in lon]
                     for y in lat])


def fill_nearest(da):
    """Fill NaN grid points with the nearest valid point (same for all times)."""
    from scipy.spatial import cKDTree
    first = da.isel(time=0).values if "time" in da.dims else da.values
    ok = np.isfinite(first)
    if ok.all():
        return da
    yy, xx = np.meshgrid(da["lat"].values, da["lon"].values, indexing="ij")
    _, idx = cKDTree(np.c_[yy[ok], xx[ok]]).query(np.c_[yy[~ok], xx[~ok]])
    v = da.values.copy()
    if v.ndim == 3:
        v[:, ~ok] = v[:, ok][:, idx]
    else:
        v[~ok] = v[ok][idx]
    return da.copy(data=v)


def area_mean(da):
    w = np.cos(np.deg2rad(da["lat"]))
    return da.weighted(w).mean(("lat", "lon"))


def series_df(**cols):
    first = next(iter(cols.values()))
    df = pd.DataFrame({"Year": first["time"].dt.year.values,
                       "Month": first["time"].dt.month.values})
    for k, v in cols.items():
        df[k] = v.values
    return df


def smooth_bd(da, poly, res=0.02):
    """0.25 deg field -> fine grid, clipped exactly to the Bangladesh border."""
    full = fill_nearest(da)
    flat = np.arange(BBOX["lat"][0], BBOX["lat"][1] + res, res)
    flon = np.arange(BBOX["lon"][0], BBOX["lon"][1] + res, res)
    f = full.interp(lat=flat, lon=flon, method="linear",
                    kwargs={"fill_value": None}).values
    import shapely
    mask = shapely.contains_xy(poly, *np.meshgrid(flon, flat)) \
        if hasattr(shapely, "contains_xy") else inside(poly, flat, flon)
    return flon, flat, np.where(mask, f, np.nan)


def draw_maps(fields, cmaps, poly, title, fname, ncol=2, share_rows=False):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from matplotlib.colors import BoundaryNorm
    from matplotlib.ticker import MaxNLocator
    pc = ccrs.PlateCarree()
    n = len(fields)
    nrow = int(np.ceil(n / ncol))
    fig = plt.figure(figsize=(4.2 * ncol, 4.6 * nrow))
    keys = list(fields)
    for i, k in enumerate(keys):
        vals = fields[k]
        if share_rows:                           # one colour scale per row (raw vs BC)
            row = keys[(i // ncol) * ncol:(i // ncol + 1) * ncol]
            allv = np.concatenate([np.ravel(np.asarray(fields[r])) for r in row])
            lo, hi = np.nanpercentile(allv, [2, 98])
        else:                                    # each panel its own scale
            lo, hi = np.nanpercentile(vals, [2, 98])
        lev = MaxNLocator(10).tick_values(lo, hi)
        cmap = plt.get_cmap(cmaps[i])
        x, y, z = smooth_bd(vals, poly)
        ax = fig.add_subplot(nrow, ncol, i + 1, projection=pc)
        m = ax.pcolormesh(x, y, z, cmap=cmap, norm=BoundaryNorm(lev, cmap.N, extend="both"),
                          transform=pc, shading="auto")
        ax.add_geometries([poly], pc, facecolor="none", edgecolor="k", lw=0.8)
        ax.add_feature(cfeature.BORDERS.with_scale("10m"), lw=0.4, edgecolor="gray")
        ax.coastlines("10m", lw=0.4, color="gray")
        ax.set_extent([88.0, 92.75, 20.5, 26.75], crs=pc)
        gl = ax.gridlines(draw_labels=True, lw=0.3, color="gray", alpha=0.5)
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 7}
        ax.set_title(k, fontsize=10)
        fig.colorbar(m, ax=ax, orientation="horizontal", pad=0.07, shrink=0.9,
                     aspect=25).ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(fname, dpi=250)
    plt.close(fig)


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    for a in ("hist-pr", "hist-tas", "fut-pr", "fut-tas", "cru-pre", "cru-tmp"):
        ap.add_argument("--" + a, required=True)
    ap.add_argument("--out", default="BC_hist")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("Reading files")
    Ph = monthly_pr(open_var(a.hist_pr)).sel(time=slice(*CAL))
    Th = monthly_tas(open_var(a.hist_tas)).sel(time=slice(*CAL))
    Pf = monthly_pr(open_var(a.fut_pr)).sel(time=slice(*FUT))
    Tf = monthly_tas(open_var(a.fut_tas)).sel(time=slice(*FUT))
    if Ph.sizes["time"] != 240 or Pf.sizes["time"] != 240:
        print(f"  WARNING: expected 240 historical / 240 future months, got "
              f"{Ph.sizes['time']} / {Pf.sizes['time']}")

    # CRU on the model grid, 1986-2005
    grid = dict(lat=Ph["lat"], lon=Ph["lon"])
    # nearest-neighbour keeps CRU values unchanged and does not lose the coast
    cp = fill_nearest(open_var(a.cru_pre, pad=0.5).sel(time=slice(*CAL))
                      .interp(**grid, method="nearest").load())
    ct = fill_nearest(open_var(a.cru_tmp, pad=0.5).sel(time=slice(*CAL))
                      .interp(**grid, method="nearest").load())
    bd = bangladesh()
    # model cells whose centre lies in Bangladesh (+half a cell, keeps the coast)
    land = xr.DataArray(inside(bd.buffer(0.125), Ph["lat"].values, Ph["lon"].values),
                        coords={"lat": Ph["lat"], "lon": Ph["lon"]}, dims=("lat", "lon"))
    print(f"  Bangladesh cells used: {int(land.sum())}")

    # ---------------- gridded factors (for maps)
    clim = lambda x: x.groupby("time.month").mean("time")
    mPh, mTh, mPo, mTo = clim(Ph), clim(Th), clim(cp), clim(ct)
    dT_g = (mTo - mTh).where(land).drop_vars("time", errors="ignore")
    fP_g = (mPo / mPh).where(mPh >= MIN_P, 1.0).where(land).drop_vars("time", errors="ignore")
    Tbc_g = (Tf.groupby("time.month") + dT_g).drop_vars("month", errors="ignore")
    Pbc_g = (Pf.groupby("time.month") * fP_g).drop_vars("month", errors="ignore")
    xr.Dataset({"tas_add": dT_g, "pr_mult": fP_g}).to_netcdf(
        os.path.join(a.out, "BC_factors_1986-2005_gridcell.nc"))
    xr.Dataset({"tas_raw": Tf.where(land), "tas_bc": Tbc_g,
                "pr_raw": Pf.where(land), "pr_bc": Pbc_g}).to_netcdf(
        os.path.join(a.out, "RegCM5_RCP85_2040-2059_BC_gridcell.nc"))

    # ---------------- domain-mean series (Bangladesh cells)
    Ph_d, Th_d = area_mean(Ph.where(land)), area_mean(Th.where(land))
    Po_d, To_d = area_mean(cp.where(land)), area_mean(ct.where(land))
    Pf_d, Tf_d = area_mean(Pf.where(land)), area_mean(Tf.where(land))

    fac = pd.DataFrame({"Month": range(1, 13),
                        "T_RegCM5_hist_degC": clim(Th_d).values,
                        "T_CRU_degC": clim(To_d).values,
                        "P_RegCM5_hist_mm": clim(Ph_d).values,
                        "P_CRU_mm": clim(Po_d).values})
    fac["Temp_correction_additive"] = fac.T_CRU_degC - fac.T_RegCM5_hist_degC
    fac["Precip_correction_multiplicative"] = np.where(
        fac.P_RegCM5_hist_mm >= MIN_P, fac.P_CRU_mm / fac.P_RegCM5_hist_mm, 1.0)

    fut = series_df(Temperature_degC=Tf_d, Precipitation_mm=Pf_d)
    fut = fut.merge(fac[["Month", "Temp_correction_additive",
                         "Precip_correction_multiplicative"]], on="Month")
    fut["Temperature_degC_BC"] = fut.Temperature_degC + fut.Temp_correction_additive
    fut["Precipitation_mm_BC"] = fut.Precipitation_mm * fut.Precip_correction_multiplicative
    fut = fut.sort_values(["Year", "Month"]).drop(
        columns=["Temp_correction_additive", "Precip_correction_multiplicative"])

    hist = series_df(T_RegCM5_degC=Th_d, T_CRU_degC=To_d,
                     P_RegCM5_mm=Ph_d, P_CRU_mm=Po_d)
    hist = hist.merge(fac[["Month", "Temp_correction_additive",
                           "Precip_correction_multiplicative"]], on="Month")
    hist["T_RegCM5_BC_degC"] = hist.T_RegCM5_degC + hist.Temp_correction_additive
    hist["P_RegCM5_BC_mm"] = hist.P_RegCM5_mm * hist.Precip_correction_multiplicative
    hist = hist.sort_values(["Year", "Month"]).drop(
        columns=["Temp_correction_additive", "Precip_correction_multiplicative"])

    # ---------------- seasonal summary + climate-change signal
    def cm(df, col):                               # monthly climatology
        return df.groupby("Month")[col].mean()
    c = {k: cm(hist, k) for k in ("P_CRU_mm", "P_RegCM5_mm", "T_CRU_degC", "T_RegCM5_degC")}
    c.update({k: cm(fut, k) for k in ("Precipitation_mm", "Precipitation_mm_BC",
                                      "Temperature_degC", "Temperature_degC_BC")})
    rows = []
    for s, ms in SEASONS.items():
        P = {k: c[k].loc[ms].sum() for k in ("P_CRU_mm", "P_RegCM5_mm",
                                             "Precipitation_mm", "Precipitation_mm_BC")}
        T = {k: c[k].loc[ms].mean() for k in ("T_CRU_degC", "T_RegCM5_degC",
                                              "Temperature_degC", "Temperature_degC_BC")}
        rows.append({"Season": s,
                     "P_CRU_1986-2005_mm": P["P_CRU_mm"],
                     "P_RegCM5_hist_raw_mm": P["P_RegCM5_mm"],
                     "P_2040-59_raw_mm": P["Precipitation_mm"],
                     "P_2040-59_BC_mm": P["Precipitation_mm_BC"],
                     "P_change_%": 100 * (P["Precipitation_mm_BC"] / P["P_CRU_mm"] - 1),
                     "T_CRU_1986-2005_C": T["T_CRU_degC"],
                     "T_RegCM5_hist_raw_C": T["T_RegCM5_degC"],
                     "T_2040-59_raw_C": T["Temperature_degC"],
                     "T_2040-59_BC_C": T["Temperature_degC_BC"],
                     "T_change_C": T["Temperature_degC_BC"] - T["T_CRU_degC"]})
    summ = pd.DataFrame(rows)

    # ---------------- checks
    allcell_fut = float(area_mean(Pf).groupby("time.year").sum().mean())
    allcell_hist = float(area_mean(Ph).groupby("time.year").sum().mean())
    ann = summ.set_index("Season").loc["Annual"]
    chk = pd.DataFrame({"Check": [
        "Future raw annual P, ALL cells (should match report ~11,364.5 mm)",
        "Historical raw annual P, ALL cells",
        "Historical raw annual P, Bangladesh",
        "CRU annual P 1986-2005, Bangladesh",
        "Historical raw / CRU ratio",
        "Future BC annual P, Bangladesh",
        "Historical raw annual T, Bangladesh (degC)",
        "CRU annual T 1986-2005, Bangladesh (degC)"],
        "Value": [allcell_fut, allcell_hist, ann["P_RegCM5_hist_raw_mm"],
                  ann["P_CRU_1986-2005_mm"],
                  ann["P_RegCM5_hist_raw_mm"] / ann["P_CRU_1986-2005_mm"],
                  ann["P_2040-59_BC_mm"], ann["T_RegCM5_hist_raw_C"],
                  ann["T_CRU_1986-2005_C"]]})

    xls = os.path.join(a.out, "BC_results_hist1986-2005_CRU.xlsx")
    with pd.ExcelWriter(xls) as w:
        fac.round(3).to_excel(w, sheet_name="Factors_1986-2005", index=False)
        fut.round(3).to_excel(w, sheet_name="Future_2040-2059_BC", index=False)
        hist.round(3).to_excel(w, sheet_name="Hist_1986-2005_vs_CRU", index=False)
        summ.round(2).to_excel(w, sheet_name="Seasonal_summary", index=False)
        chk.round(3).to_excel(w, sheet_name="Checks", index=False)

    # ---------------- figures
    x = np.arange(1, 13)
    for var, ylab, keys, fname in [
        ("P", "Precipitation (mm/month)",
         [("P_CRU_mm", "CRU 1986-2005", "k"), ("P_RegCM5_mm", "RegCM5 hist raw", "tab:gray"),
          ("Precipitation_mm", "RegCM5 2040-59 raw", "tab:orange"),
          ("Precipitation_mm_BC", "RegCM5 2040-59 BC", "tab:blue")], "fig_monthly_pr.png"),
        ("T", "Temperature (°C)",
         [("T_CRU_degC", "CRU 1986-2005", "k"), ("T_RegCM5_degC", "RegCM5 hist raw", "tab:gray"),
          ("Temperature_degC", "RegCM5 2040-59 raw", "tab:orange"),
          ("Temperature_degC_BC", "RegCM5 2040-59 BC", "tab:red")], "fig_monthly_tas.png")]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for k, lab, col in keys:
            ax.plot(x, c[k].values, marker="o", color=col, label=lab,
                    ls="--" if "raw" in lab else "-")
        if var == "P":
            ax.set_yscale("log")
        ax.set_xticks(x, MON); ax.set_ylabel(ylab); ax.grid(alpha=.3); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(a.out, fname), dpi=200); plt.close(fig)

    yr = fut.groupby("Year")[["Precipitation_mm", "Precipitation_mm_BC"]].sum()
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.bar(yr.index - 0.2, yr.Precipitation_mm, 0.4, color="tab:orange", label="Raw")
    ax.bar(yr.index + 0.2, yr.Precipitation_mm_BC, 0.4, color="tab:blue", label="Bias-corrected")
    ax.axhline(ann["P_CRU_1986-2005_mm"], color="k", ls="--", label="CRU 1986-2005 mean")
    ax.set_ylim(0, yr.values.max() * 1.15)       # bars start at zero, linear axis
    ax.set_ylabel("Annual rainfall, Bangladesh (mm)")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.set_xticks(yr.index[::2]); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_annual_pr.png"), dpi=200); plt.close(fig)

    # ---------------- maps over Bangladesh
    Pm = Pbc_g.groupby("time.month").mean("time")       # mm/month climatology
    Tm = Tbc_g.groupby("time.month").mean("time")
    Pmr = Pf.where(land).groupby("time.month").mean("time")
    Tmr = Tf.where(land).groupby("time.month").mean("time")
    maps_P = {s: Pm.sel(month=ms).sum("month", min_count=1) for s, ms in SEASONS.items()}
    maps_T = {s: Tm.sel(month=ms).mean("month") for s, ms in SEASONS.items()}
    draw_maps({"Raw (mm/year)": Pmr.sum("month", min_count=1),
               "Bias-corrected (mm/year)": maps_P["Annual"],
               "Raw (°C)": Tmr.mean("month"),
               "Bias-corrected (°C)": maps_T["Annual"]},
              ["YlGnBu", "YlGnBu", "RdYlBu_r", "RdYlBu_r"], bd,
              "RegCM5 RCP8.5, 2040-2059: annual precipitation and temperature",
              os.path.join(a.out, "fig_maps_annual_raw_vs_bc.png"), ncol=2, share_rows=True)
    seas = [k for k in SEASONS if k != "Annual"]
    draw_maps({k + ", mm": maps_P[k] for k in seas}, ["YlGnBu"] * 4, bd,
              "Bias-corrected seasonal precipitation, RCP8.5 2040-2059",
              os.path.join(a.out, "fig_maps_seasonal_pr_bc.png"), ncol=4)
    draw_maps({k + ", °C": maps_T[k] for k in seas}, ["RdYlBu_r"] * 4, bd,
              "Bias-corrected seasonal temperature, RCP8.5 2040-2059",
              os.path.join(a.out, "fig_maps_seasonal_tas_bc.png"), ncol=4)

    print("\nNew bias-correction factors (1986-2005, RegCM5 vs CRU):")
    print(fac[["Month", "Temp_correction_additive",
               "Precip_correction_multiplicative"]].round(3).to_string(index=False))
    print("\n" + summ.round(1).to_string(index=False))
    print("\n" + chk.round(2).to_string(index=False))
    print(f"\nAll outputs in {a.out}/")


if __name__ == "__main__":
    main()
