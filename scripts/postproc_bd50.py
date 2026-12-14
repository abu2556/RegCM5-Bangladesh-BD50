#!/usr/bin/env python3
"""
RegCM5 BD50 raw SRF files -> monthly pr (mm/day) and tas (degC) on a regular
0.25 deg lat/lon grid over the Bangladesh box, ready for bc_hist_cru.py.

Each SRF file holds one month of 3-hourly interval means, so the file mean is
the monthly mean (no month-boundary errors).

Run:
  python3 postproc_bd50.py --files "output/BD50_SRF.*.nc" --y0 1994 --y1 2005 --out bd50_hist
  python3 postproc_bd50.py --files "output/BD50_SRF.*.nc" --y0 2039 --y1 2049 --out bd50_fut
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import griddata

LAT = np.round(np.arange(20.5, 26.75 + 1e-6, 0.25), 3)
LON = np.round(np.arange(88.0, 92.75 + 1e-6, 0.25), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True)
    ap.add_argument("--y0", type=int, required=True)
    ap.add_argument("--y1", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sel = []
    for f in sorted(glob.glob(a.files)):
        m = re.search(r"SRF\.(\d{4})(\d{2})\d{4}\.nc$", os.path.basename(f))
        if m and a.y0 <= int(m.group(1)) <= a.y1:
            sel.append((pd.Timestamp(int(m.group(1)), int(m.group(2)), 1), f))
    need = 12 * (a.y1 - a.y0 + 1)
    print(f"{len(sel)} monthly SRF files found for {a.y0}-{a.y1} (expected {need})")
    if not sel:
        raise SystemExit("No files - check --files pattern")

    glon, glat = np.meshgrid(LON, LAT)
    pr_out, ta_out, times = [], [], []
    for t, f in sel:
        with xr.open_dataset(f, decode_times=False) as ds:
            for v in ("pr", "tas"):
                if v not in ds:
                    raise SystemExit(f"{f}: no '{v}'. Variables: {list(ds.data_vars)}")
            pr = ds["pr"].mean("time").squeeze().values * 86400.0      # mm/day
            ta = ds["tas"].mean("time").squeeze().values
            if np.nanmean(ta) > 100:
                ta = ta - 273.15                                       # K -> degC
            lat2d = np.squeeze(ds["xlat"].values)
            lon2d = np.squeeze(ds["xlon"].values)
        pts = np.c_[lon2d.ravel(), lat2d.ravel()]
        pr_out.append(griddata(pts, pr.ravel(), (glon, glat), method="linear"))
        ta_out.append(griddata(pts, ta.ravel(), (glon, glat), method="linear"))
        times.append(t)
        print(f"  {t:%Y-%m}  P={np.nanmean(pr_out[-1]):7.2f} mm/day  "
              f"T={np.nanmean(ta_out[-1]):6.2f} C", flush=True)

    coords = {"time": pd.DatetimeIndex(times), "lat": LAT, "lon": LON}
    xr.Dataset({"pr": (("time", "lat", "lon"), np.array(pr_out, "f4"),
                       {"units": "mm/day", "long_name": "precipitation"})},
               coords=coords).to_netcdf(a.out + "_pr.nc")
    xr.Dataset({"tas": (("time", "lat", "lon"), np.array(ta_out, "f4"),
                        {"units": "degC", "long_name": "near-surface air temperature"})},
               coords=coords).to_netcdf(a.out + "_tas.nc")
    print(f"Written {a.out}_pr.nc and {a.out}_tas.nc")


if __name__ == "__main__":
    main()
