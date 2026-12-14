# RegCM5 projections for Bangladesh (BD50, RCP8.5)

Author: Md Abu Basir Mojumder (Department of Meteorology, University of Dhaka;
abubaser-2-2021012705@met.du.ac.bd). GitHub: https://github.com/abu2556

Code for the paper "Heavier rainfall extremes with little change in mean rainfall over
Bangladesh by mid-century: RegCM5 projections under RCP8.5 with station-based quantile
delta mapping" (Mojumder, Sen, Ahsan and Awal).

## Model run
- RegCM 5.0.0, MOLOCH non-hydrostatic core, 64 x 64 points at 50 km, centre 22N 90E, 30 levels.
- Driver: CNRM-CM5 r1i1p1 (`CN_85`).
- Historical run in two segments, each started from CNRM-CM5 initial conditions:
  1985-1994 (`hist2_50.in`, 1985 spin-up) and 1994-2005 (`hist_50.in`, 1994 spin-up).
  Analysis years 1986-1994 come from the first segment, 1995-2005 from the second.
- Future run, RCP8.5: 2039-2059 (`fut_50.in`, continued from the 2045-04-01 restart file;
  `fut2_50.in`, continued from the 2050-01-01 restart file); 2039 is spin-up.
- `hist2_198911.in` reruns November 1989 from its restart file (the first output was damaged).
- Restart files were also used to resume runs after power cuts; a restart continues the same run.

## Analysis scripts (`scripts/`), in the order they are run
| Script | What it does |
|---|---|
| `postproc_bd50.py` | Monthly rainfall and temperature from the 3-hourly SRF output |
| `bc_hist_cru_20y.py` | Monthly linear scaling against CRU TS 4.09 (1986-2005 vs 2040-2059), maps and tables |
| `sig_test_20y.py` | Welch and Mann-Whitney tests of seasonal change, Benjamini-Hochberg adjustment |
| `extremes_bd50_20y.py` | ETCCDI-type extremes from the raw 3-hourly output |
| `station_eval_bd50.py` | Model temperature against BMD 3-hourly station data |
| `domain_maps_bd50.py` | Domain, bias and change maps (Figs 1, 2 and 4) |
| `qdm_station_bd50.py` | Daily quantile delta mapping against BMD rain gauges |
| `fig_qdm_bd50.py` | QDM figures (Figs 3 and 5); `--tiff` also writes 600-dpi RGB TIFFs |

Example (QDM step, run in the RegCM run folder):
```
python3 scripts/qdm_station_bd50.py --files "output/BD50_SRF.*.nc" \
   --rain Rainfall_1981-2024_Jun.xlsx --coords Rainfall.csv \
   --domain input/BD50_DOMAIN000.nc --out BC_QDM
python3 scripts/fig_qdm_bd50.py --qdm BC_QDM --tiff
```

## Data
- CRU TS 4.09: Centre for Environmental Data Analysis.
- CNRM-CM5 boundary data: ICTP RegCM data server.
- BMD station data are not included; they are available on request from the
  Bangladesh Meteorological Department.

## Requirements
Python 3.10+ with the packages in `requirements.txt`.
