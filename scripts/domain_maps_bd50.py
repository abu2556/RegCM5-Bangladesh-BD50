#!/usr/bin/env python3
"""
Maps over the whole RegCM5 BD50 domain (50 km, Bay of Bengal to the Himalaya),
leaving out the 12-cell lateral relaxation (sponge) zone on every side.

  fig_domain_setup.png   model domain, topography, sponge zone, Bangladesh
  fig_domain_bias.png    1986-2005 bias against CRU TS 4.09 (land only)
  fig_domain_change.png  2040-2059 minus 1986-2005 (RCP8.5), dots where the
                         change is significant (Welch t-test, p < 0.05, 20 vs 20 years)

Run:
  python3 domain_maps_bd50.py --files "output/BD50_SRF.*.nc" \
     --domain input/BD50_DOMAIN000.nc \
     --cru-pre "future/cru_ts4.09.*.pre.dat.nc" --cru-tmp "future/cru_ts4.09.*.tmp.dat.nc" \
     --out BC_20y
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import MaxNLocator
from scipy.stats import ttest_ind

HIST, FUT = (1986, 2005), (2040, 2059)
NSPG = 12
SEAS = {"MAM": [3, 4, 5], "JJAS": [6, 7, 8, 9], "ON": [10, 11], "DJF": [12, 1, 2],
        "Annual": list(range(1, 13))}
NAMES = {"MAM": "Pre-monsoon (MAM)", "JJAS": "Monsoon (JJAS)", "ON": "Post-monsoon (ON)",
         "DJF": "Winter (DJF)", "Annual": "Annual"}
DPM = {1: 31, 2: 28.25, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
                     "axes.titlelocation": "left", "savefig.dpi": 400,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    PC = ccrs.PlateCarree()
except ImportError:
    ccrs = None
    PC = None


# ------------------------------------------------------------------ data
def monthly_fields(files, y0, y1):
    """One SRF file = one month: mean pr (mm/day) and tas (degC) per cell."""
    key = lambda f: re.search(r"SRF\.(\d{4})(\d{2})", f)
    sel = [f for f in files if y0 <= int(key(f).group(1)) <= y1]
    P, T, ym = [], [], []
    print(f"  reading {len(sel)} files for {y0}-{y1} ...", flush=True)
    for f in sel:
        with xr.open_dataset(f, decode_times=False) as ds:
            P.append(ds["pr"].mean("time").squeeze().values * 86400.0)
            t = ds["tas"].mean("time").squeeze().values
            T.append(t - 273.15 if np.nanmean(t) > 100 else t)
        m = key(f)
        ym.append((int(m.group(1)), int(m.group(2))))
    return np.array(P), np.array(T), np.array(ym)


def season_by_year(F, ym, months, total):
    """(nmonth, ny, nx) -> (nyear, ny, nx) seasonal total (mm) or mean."""
    out = []
    for y in np.unique(ym[:, 0]):
        sel = (ym[:, 0] == y) & np.isin(ym[:, 1], months)
        if sel.sum() != len(months):
            continue
        if total:
            out.append(sum(F[i] * DPM[ym[i, 1]] for i in np.where(sel)[0]))
        else:
            out.append(F[sel].mean(0))
    return np.array(out)


def cru_on_grid(pattern, var, lat2d, lon2d):
    ds = xr.open_mfdataset(sorted(glob.glob(pattern)), combine="by_coords")
    da = ds[var].sel(time=slice(f"{HIST[0]}-01-01", f"{HIST[1]}-12-31"))
    clim = da.groupby("time.month").mean("time").load()          # (12, lat, lon)
    pts = dict(lat=xr.DataArray(lat2d, dims=("y", "x")),
               lon=xr.DataArray(lon2d, dims=("y", "x")))
    return clim.sel(**pts, method="nearest").values             # (12, ny, nx), NaN at sea


# ------------------------------------------------------------------ plotting
def bangladesh():
    try:
        import cartopy.io.shapereader as shpreader
        from shapely.ops import unary_union
        shp = shpreader.natural_earth(resolution="10m", category="cultural",
                                      name="admin_0_countries")
        return unary_union([r.geometry for r in shpreader.Reader(shp).records()
                            if r.attributes.get("ADM0_A3") == "BGD"])
    except Exception:
        return None


def new_axes(fig, n, i, extent):
    """Map axes i of an (nrows, ncols) grid; tick labels only on the left column
    and the bottom row (lat/lon ticks say what the axes are)."""
    nrows, ncols = n
    col, row = (i - 1) % ncols, (i - 1) // ncols
    left, bottom = col == 0, row == nrows - 1
    if PC is not None:
        ax = fig.add_subplot(nrows, ncols, i, projection=PC)
        ax.set_extent(extent, crs=PC)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.4, edgecolor="0.35")
        ax.coastlines("50m", lw=0.5, color="0.2")
        gl = ax.gridlines(draw_labels=True, lw=0.3, color="0.6", alpha=0.6,
                          x_inline=False, y_inline=False)
        gl.top_labels = gl.right_labels = False
        gl.left_labels, gl.bottom_labels = left, bottom
        gl.xlabel_style = gl.ylabel_style = {"size": 7}
    else:
        ax = fig.add_subplot(nrows, ncols, i)
        ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:]); ax.set_aspect("equal")
        ax.tick_params(labelleft=left, labelbottom=bottom)
        ax.xaxis.set_major_formatter(lambda v, p: f"{v:.0f}°E")
        ax.yaxis.set_major_formatter(lambda v, p: f"{v:.0f}°N")
    return ax


def draw(ax, lon2d, lat2d, z, cmap, levels, sig=None, bd=None):
    kw = {"transform": PC} if PC is not None else {}
    norm = BoundaryNorm(levels, plt.get_cmap(cmap).N, extend="both")
    m = ax.pcolormesh(lon2d, lat2d, z, cmap=cmap, norm=norm, shading="nearest",
                      rasterized=True, **kw)
    if sig is not None:
        s = sig & np.isfinite(z)
        s[::2, :] = False                                   # every other row, for legibility
        ax.scatter(lon2d[s], lat2d[s], s=0.8, c="k", marker=".", linewidths=0, **kw)
    if bd is not None:
        for g in getattr(bd, "geoms", [bd]):
            x, y = g.exterior.xy
            ax.plot(x, y, color="k", lw=0.9, **kw)
    return m


def sym_levels(z):
    v = np.nanpercentile(np.abs(z), 98)
    return MaxNLocator(10, symmetric=True).tick_values(-v, v) if v > 0 else np.linspace(-1, 1, 11)


def pos_levels(z, n=9):
    lo, hi = np.nanpercentile(z, [2, 98])
    return MaxNLocator(n).tick_values(min(0, lo), hi)


def finish(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True)
    ap.add_argument("--domain")
    ap.add_argument("--cru-pre")
    ap.add_argument("--cru-tmp")
    ap.add_argument("--out", default="BC_20y")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    files = sorted(f for f in glob.glob(a.files) if re.search(r"SRF\.\d{10}\.nc$", f))
    with xr.open_dataset(files[0]) as ds:
        lat2d, lon2d = np.squeeze(ds["xlat"].values), np.squeeze(ds["xlon"].values)
    inner = np.zeros(lat2d.shape, bool)
    inner[NSPG:-NSPG, NSPG:-NSPG] = True
    lin, lon_in = lat2d[inner], lon2d[inner]
    extent = [lon_in.min(), lon_in.max(), lin.min(), lin.max()]
    bd = bangladesh()
    mask = lambda z: np.where(inner, z, np.nan)

    Ph, Th, ymh = monthly_fields(files, *HIST)
    Pf, Tf, ymf = monthly_fields(files, *FUT)
    for name, ym in (("historical", ymh), ("future", ymf)):
        print(f"  {name}: {len(ym)} months")

    # ---- 1. setup map
    if a.domain and os.path.exists(a.domain):
        with xr.open_dataset(a.domain) as ds:
            topo = np.squeeze(ds["topo"].values)
            dlat, dlon = np.squeeze(ds["xlat"].values), np.squeeze(ds["xlon"].values)
        fig = plt.figure(figsize=(3.5, 3.9), layout="constrained")
        ext_all = [dlon.min(), dlon.max(), dlat.min(), dlat.max()]
        ax = new_axes(fig, (1, 1), 1, ext_all)
        lev = [0, 50, 100, 200, 500, 1000, 2000, 3000, 4000, 5000, 6000]
        from matplotlib.colors import ListedColormap
        land_cmap = ListedColormap(plt.get_cmap("terrain")(np.linspace(0.25, 1.0, 256)))
        plt.colormaps.register(land_cmap, name="terrain_land", force=True)
        m = draw(ax, dlon, dlat, np.where(topo > 0, topo, np.nan), "terrain_land", lev, bd=bd)
        kw = {"transform": PC} if PC is not None else {}
        e = [(NSPG, NSPG), (NSPG, -NSPG - 1), (-NSPG - 1, -NSPG - 1), (-NSPG - 1, NSPG), (NSPG, NSPG)]
        ax.plot([dlon[i, j] for i, j in e], [dlat[i, j] for i, j in e], "--", color="0.15",
                lw=0.9, **kw)
        ax.set_title("RegCM5 BD50 domain (50 km grid)")
        cb = fig.colorbar(m, ax=ax, orientation="horizontal", shrink=0.9, aspect=30)
        cb.set_label("Terrain height (m)")
        cb.ax.tick_params(labelsize=7)
        # Methods: fig_domain_setup.png
        # 1. Terrain height from the RegCM5 BD50 domain file (GMTED2010-based).
        # 2. Dashed line: inner edge of the 12-cell lateral relaxation zone, left out of all maps.
        # 3. Dashed line: edge of the relaxation zone. Black outline: Bangladesh border (Natural Earth).
        finish(fig, os.path.join(a.out, "fig_domain_setup.png"))

    # ---- 2. bias against CRU (land), 1986-2005
    if a.cru_pre and a.cru_tmp:
        cp = cru_on_grid(a.cru_pre, "pre", lat2d, lon2d)           # mm/month
        ct = cru_on_grid(a.cru_tmp, "tmp", lat2d, lon2d)
        mclimP = np.array([Ph[ymh[:, 1] == m].mean(0) * DPM[m] for m in range(1, 13)])
        mclimT = np.array([Th[ymh[:, 1] == m].mean(0) for m in range(1, 13)])
        land = np.isfinite(cp[0]) & inner
        bias = {
            "Annual rainfall": 100 * (mclimP.sum(0) / cp.sum(0) - 1),
            "Monsoon (JJAS) rainfall": 100 * (mclimP[5:9].sum(0) / cp[5:9].sum(0) - 1),
            "Annual temperature": mclimT.mean(0) - ct.mean(0)}
        fig = plt.figure(figsize=(7.0, 3.1), layout="constrained")
        for i, (t, z) in enumerate(bias.items(), 1):
            z = np.where(land, z, np.nan)
            ax = new_axes(fig, (1, 3), i, extent)
            if "rainfall" in t:
                lev, cmap = np.array([-80, -60, -40, -20, -10, 0, 10, 20, 40, 60, 80]), "BrBG"
                unit = "Model minus CRU (%)"
            else:   # fixed +/-4 C so Bangladesh's 1-2 C shows; Himalaya saturates
                lev, cmap = np.arange(-4, 4.5, 0.5), "RdBu_r"
                unit = "Model minus CRU (°C)"
            m = draw(ax, lon2d, lat2d, z, cmap, lev, bd=bd)
            ax.set_title(t)
            cb = fig.colorbar(m, ax=ax, orientation="horizontal", shrink=0.95, aspect=25)
            cb.set_label(unit)
            cb.ax.tick_params(labelsize=7)
        # Methods: fig_domain_bias.png
        # 1. RegCM5 BD50 historical run (CNRM-CM5 forcing), monthly means 1986-2005 from 3-hourly output.
        # 2. CRU TS 4.09 monthly climatology 1986-2005, nearest CRU cell to each model cell; land only.
        # 3. Rainfall bias = 100 x (model / CRU - 1) of the annual and June-September totals.
        # 4. Temperature bias = model minus CRU annual mean; the 12-cell relaxation zone is left out.
        finish(fig, os.path.join(a.out, "fig_domain_bias.png"))

    # ---- 3. change 2040-2059 minus 1986-2005, with significance
    panels = []
    for s in ("JJAS", "ON", "Annual"):
        h = season_by_year(Ph, ymh, SEAS[s], True)
        f = season_by_year(Pf, ymf, SEAS[s], True)
        z = 100 * (f.mean(0) / h.mean(0) - 1)
        p = ttest_ind(f, h, axis=0, equal_var=False).pvalue
        panels.append((f"{NAMES[s]} rainfall", mask(z), p < 0.05, "BrBG", None))
    for s in ("JJAS", "DJF", "Annual"):
        h = season_by_year(Th, ymh, SEAS[s], False)
        f = season_by_year(Tf, ymf, SEAS[s], False)
        z = f.mean(0) - h.mean(0)
        p = ttest_ind(f, h, axis=0, equal_var=False).pvalue
        panels.append((f"{NAMES[s]} temperature", mask(z), p < 0.05, "YlOrRd", None))
    plev = sym_levels(np.concatenate([z[np.isfinite(z)] for _, z, *_ in panels[:3]]))
    tlev = pos_levels(np.concatenate([z[np.isfinite(z)] for _, z, *_ in panels[3:]]))
    fig = plt.figure(figsize=(7.2, 5.9), layout="constrained")
    maps = []
    for i, (t, z, sig, cmap, _) in enumerate(panels, 1):
        ax = new_axes(fig, (2, 3), i, extent)
        maps.append((ax, draw(ax, lon2d, lat2d, z, cmap, plev if i <= 3 else tlev, sig=sig, bd=bd)))
        ax.set_title(t)
    for row, lab in ((maps[:3], "Rainfall change, 2040-2059 vs 1986-2005 (%); dots: p < 0.05"),
                     (maps[3:], "Warming, 2040-2059 vs 1986-2005 (°C); dots: p < 0.05")):
        cb = fig.colorbar(row[0][1], ax=[r[0] for r in row], orientation="horizontal",
                          shrink=0.6, aspect=40)
        cb.set_label(lab)
        cb.ax.tick_params(labelsize=7)
    # Methods: fig_domain_change.png
    # 1. RegCM5 BD50 driven by CNRM-CM5: historical 1986-2005 and RCP8.5 2040-2059, monthly means from 3-hourly output.
    # 2. Seasonal totals (rainfall) or means (temperature) for each year; DJF uses Dec, Jan, Feb of the same year.
    # 3. Change = 20-year future mean against 20-year historical mean (rainfall in %, temperature in degC); raw model output.
    # 4. Dots: Welch t-test of the 20 yearly values per period, p < 0.05 (every other row drawn).
    # 5. The 12-cell relaxation zone at the domain edges is left out.
    finish(fig, os.path.join(a.out, "fig_domain_change.png"))


if __name__ == "__main__":
    main()
