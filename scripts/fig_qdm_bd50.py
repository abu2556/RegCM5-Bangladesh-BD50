#!/usr/bin/env python3
"""
Figures for the station-based QDM results (output of qdm_station_bd50.py).

  fig_qdm_station_change.png  (a) monsoon (JJAS) rainfall change and (b) wettest-day
                              (Rx1day) change at each BMD station, 2040-2059 vs 1986-2005,
                              after QDM; ringed stations: Rx1day change significant after
                              Benjamini-Hochberg correction over the stations (Welch p).
  fig_qdm_evaluation.png      model / BMD ratio before and after QDM: (a) 1986-2005,
                              (b) split-sample check, QDM fitted on 1986-1995 and
                              applied to 1996-2005. 1 = matches the gauges.

Run (in ~/Build-RegCM/Run, after qdm_station_bd50.py):
  python3 fig_qdm_bd50.py --qdm BC_QDM
  python3 fig_qdm_bd50.py --qdm BC_QDM --tiff     # also 600-dpi TIFF for journal submission
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})

RAW_C, QDM_C, BMD_C = "#9a9a9a", "#1f5fa8", "#000000"


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out


def save(fig, out, name, tiff):
    """PNG for viewing; with --tiff also a TIFF for journal submission: RGB (no alpha
    channel), 600 dpi, LZW, width checked against a 7.5 x 8.75 in page limit."""
    fig.savefig(os.path.join(out, name + ".png"), facecolor="white")
    msg = ""
    if tiff:
        import io
        from PIL import Image
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=600, facecolor="white")
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
        w_in, h_in = im.size[0] / 600, im.size[1] / 600
        im.save(os.path.join(out, name + ".tif"), dpi=(600, 600), compression="tiff_lzw")
        msg = f" and .tif ({w_in:.2f} x {h_in:.2f} in, RGB, 600 dpi)"
        if w_in > 7.5 or h_in > 8.75:
            msg += "  WARNING: larger than 7.5 x 8.75 in"
    plt.close(fig)
    print("saved", os.path.join(out, name + ".png") + msg)


def bangladesh():
    """Bangladesh outline from Natural Earth (cartopy), or None."""
    try:
        import cartopy.io.shapereader as shp
        for res in ("10m", "50m"):
            try:
                f = shp.natural_earth(resolution=res, category="cultural",
                                      name="admin_0_countries")
                for r in shp.Reader(f).records():
                    if r.attributes.get("ADM0_A3") == "BGD" or r.attributes.get("NAME") == "Bangladesh":
                        return r.geometry
            except Exception:
                continue
    except ImportError:
        pass
    print("  WARNING: no Bangladesh outline (cartopy/Natural Earth not available)")
    return None


def draw_outline(ax, geom):
    if geom is None:
        return
    polys = geom.geoms if hasattr(geom, "geoms") else [geom]
    for p in polys:
        x, y = p.exterior.xy
        ax.plot(x, y, color="0.35", lw=0.6, zorder=1)


def rx1day_p(qdm, names):
    """Exact Welch p of the Rx1day change per station, from QDM_station_daily.nc
    (the by-station CSV rounds p to 2 decimals)."""
    f = os.path.join(qdm, "QDM_station_daily.nc")
    try:
        import xarray as xr
        from scipy.stats import ttest_ind
        with xr.open_dataset(f) as ds:
            h = ds["pr_qdm_hist"].to_pandas(); fu = ds["pr_qdm_fut"].to_pandas()
        h.columns = fu.columns = [str(c) for c in h.columns]
        hx = h.groupby(h.index.year).max(); fx = fu.groupby(fu.index.year).max()
        p = np.array([ttest_ind(fx[s].dropna(), hx[s].dropna(), equal_var=False).pvalue
                      for s in names])
        print("  Rx1day p-values recomputed from QDM_station_daily.nc")
        return p
    except Exception as e:
        print(f"  WARNING: using rounded p from the CSV ({e})")
        return None


def change_map(st, out, tiff, qdm):
    p = rx1day_p(qdm, st.station.astype(str).tolist())
    if p is None:
        p = st["Rx1day_p_Welch"].values
    p_bh = bh(p)
    pd.DataFrame({"station": st.station, "Rx1day_change_%": st["Rx1day_change_%"],
                  "p_Welch": p, "p_BH": p_bh}).round(4).to_csv(
        os.path.join(out, "QDM_station_Rx1day_significance.csv"), index=False)
    sig = p_bh < 0.05
    geom = bangladesh()
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 4.1), layout="constrained")
    panels = [("JJAS_change_%", "Monsoon (JJAS) rainfall"),
              ("Rx1day_change_%", "Wettest day (Rx1day)")]
    for k, (ax, (col, name)) in enumerate(zip(axs, panels)):
        v = st[col].values
        npos = int((v > 0).sum())
        lim = max(20, 20 * np.ceil(np.nanmax(np.abs(v)) / 20))
        levels = np.linspace(-lim, lim, 9)          # ticks at -lim, -lim/2, 0, lim/2, lim
        norm = BoundaryNorm(levels, 256)
        draw_outline(ax, geom)
        sc = ax.scatter(st.lon, st.lat, c=v, cmap="BrBG", norm=norm, s=42,
                        edgecolor="0.25", linewidth=0.4, zorder=3)
        if k == 1 and sig.any():
            ax.scatter(st.lon[sig], st.lat[sig], s=95, facecolor="none",
                       edgecolor="k", linewidth=1.1, zorder=4)
            ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=8, mfc="none", mec="k",
                                      mew=1.1, label="p < 0.05 (BH)")],
                      loc="upper right", handletextpad=0.3, borderaxespad=0.1)
        ax.set_title(f"{'ab'[k]}   {name}: higher at {npos} of {len(v)} stations",
                     loc="left")
        ax.set_xlim(87.9, 92.8); ax.set_ylim(20.5, 26.8)
        ax.set_aspect(1 / np.cos(np.deg2rad(23.7)))
        ax.set_xlabel("Longitude (°E)")
        if k == 0:
            ax.set_ylabel("Latitude (°N)")
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", shrink=0.85, pad=0.02,
                          ticks=levels[::2])
        cb.set_label("Change, 2040–2059 vs 1986–2005 (%)")
    save(fig, out, "fig_qdm_station_change", tiff)
    print(f"  Rx1day: {int((p < 0.05).sum())} stations p<0.05 (Welch), "
          f"{int(sig.sum())} after BH over {len(st)} stations")


def evaluation(ev, sp, out, tiff):
    names_a = [("P_MAM_mm", "MAM"), ("P_JJAS_mm", "JJAS"), ("P_ON_mm", "ON"),
               ("P_DJF_mm", "DJF"), ("P_Annual_mm", "Annual"), ("WetDays", "Wet days"),
               ("Rx1day", "Rx1day"), ("Rx5day", "Rx5day"), ("R20mm", "R20mm"),
               ("R95p", "R95p"), ("SDII", "SDII"), ("CDD", "CDD")]
    bmd, raw, qdm = ev["BMD"], ev["RegCM5 raw"], ev["RegCM5 QDM"]
    A = [(lab, raw[k] / bmd[k], qdm[k] / bmd[k]) for k, lab in names_a if k in ev.index]

    s = sp.set_index("Series")
    rB, rR, rQ = s.index[0], s.index[1], s.index[2]          # BMD, raw, QDM rows
    names_b = [("P_MAM_mm", "MAM"), ("P_JJAS_mm", "JJAS"), ("P_ON_mm", "ON"),
               ("P_DJF_mm", "DJF"), ("P_Annual_mm", "Annual"), ("WetDays", "Wet days"),
               ("Rx1day_mm", "Rx1day")]
    B = [(lab, s.loc[rR, k] / s.loc[rB, k], s.loc[rQ, k] / s.loc[rB, k]) for k, lab in names_b]

    allr = np.array([r for _, a, b in A + B for r in (a, b) if r > 0])
    lo, hi = allr.min() * 0.8, allr.max() * 1.25
    ticks = [2.0 ** e for e in range(int(np.ceil(np.log2(lo))), int(np.floor(np.log2(hi))) + 1)]
    labels = [f"×{t:g}" for t in ticks]

    fig, axs = plt.subplots(1, 2, figsize=(6.9, 3.0), layout="constrained",
                            gridspec_kw={"width_ratios": [len(A), len(B)]}, sharey=True)
    titles = ["a   1986–2005 (QDM fitted on these years)",
              "b   1996–2005 (QDM fitted on 1986–1995)"]
    for k, (ax, D) in enumerate(zip(axs, (A, B))):
        x = np.arange(len(D))
        ax.axhline(1, color=BMD_C, lw=0.8, zorder=1)
        for i, (_, a, b) in enumerate(D):
            ax.plot([i, i], [a, b], color="0.8", lw=1, zorder=2)
        ax.plot(x, [d[1] for d in D], "o", color=RAW_C, ms=5, zorder=3, label="RegCM5 raw")
        ax.plot(x, [d[2] for d in D], "D", color=QDM_C, ms=4.5, zorder=4, label="RegCM5 QDM")
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FixedFormatter(labels))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(lo, hi)
        ax.set_xticks(x, [d[0] for d in D], rotation=45, ha="right")
        ax.set_xlim(-0.6, len(D) - 0.4)
        ax.set_title(titles[k], loc="left")
        if k == 0:
            ax.set_ylabel("Model ÷ BMD gauges")
            ax.legend(loc="lower left", ncol=2, handletextpad=0.2, columnspacing=1)
    save(fig, out, "fig_qdm_evaluation", tiff)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qdm", default="BC_QDM", help="folder written by qdm_station_bd50.py")
    ap.add_argument("--out", default=None, help="folder for the figures (default: --qdm)")
    ap.add_argument("--tiff", action="store_true", help="also save 600-dpi TIFF")
    a = ap.parse_args()
    out = a.out or a.qdm
    os.makedirs(out, exist_ok=True)
    st = pd.read_csv(os.path.join(a.qdm, "QDM_station_by_station.csv"))
    ev = pd.read_csv(os.path.join(a.qdm, "QDM_station_evaluation.csv"), index_col=0)
    sp = pd.read_csv(os.path.join(a.qdm, "QDM_station_split_sample.csv"))
    change_map(st, out, a.tiff, a.qdm)
    evaluation(ev, sp, out, a.tiff)


if __name__ == "__main__":
    main()
