# Relative subsidence of Sunamganj town in the Bangladesh haor wetlands from Sentinel-1, 2014-2026

Code and result data of the manuscript:

> Bormudoi, A.; Nagai, M. Relative Subsidence of Sunamganj Town in the Bangladesh Haor Wetlands from Twelve Years of
> Sentinel-1 Data. Submitted to *GeoHazards* (manuscript geohazards-4840416).

The study measures slow ground movement of settlements in Sunamganj District with 311 Sentinel-1 dates from two tracks
(November 2014 to November 2026, dry seasons). It also compares the coherence of Sentinel-1 (C-band) and NISAR (L-band).

## Data
Coordinates are in UTM zone 46N (EPSG:32646). Rates are relative to the median of all cells of a track. Positive is up or toward the satellite.
Files ending in `.npz` open with `numpy.load`.

| File | Content |
|---|---|
| `data/sentinel1/<track>_phase_history.npz` | Phase of every steady cell on every date (`phase`), quality, long-pair coherence, dates, baselines, geometry. **Smallest data set needed to recalculate the rates** |
| `data/sentinel1/<track>_movement.npz` | Line-of-sight rate (`rate_los`, mm/yr) and movement history (`series_los`, mm) of every cell |
| `data/sentinel1/steady_cells_<track>.csv` | Position, vertical rate, error and quality of every cell (opens in QGIS) |
| `data/sentinel1/both_tracks_200m.csv` | Vertical rates of both tracks in common 200 m squares |
| `data/sentinel1/results_summary.txt` | Summary, including the smaller places of Table A2 |
| `data/nisar/` | NISAR coherence and movement (cm, vertical) of 28 pairs at 80 m, cut to the study area |
| `data/image_lists/` | Names and addresses of all input images |
| `results/00_method_test/` | Test with synthetic data (Figure A1) |
| `results/01_band_comparison/` | Coherence by land cover (Table 2, Figures 2 and 3) and the maps |
| `results/02_rate_uncertainty/` | Rates of the towns, their uncertainty and the 82 other settlement locations (Table 3, Figures 6 and A2) |

Tracks: T041A = track 41 ascending, T150D = track 150 descending, T069 and T091 = NISAR tracks 69 and 91.

## Code

| Script | Step |
|---|---|
| `code/4_phase_history_gpu.py` | Coherence, phase history and quality of cells (Equations 1 to 3 and 5) |
| `code/5_movement_gpu.py` | Links between cells, rates and movement histories (Equations 4 and 5) |
| `code/02_rate_uncertainty.py` | Rates of the towns, their uncertainty, vertical and east-west movement (Equation 6), 82 other settlement locations |
| `code/settings.py`, `code/config.py` | Settings and folders |

The rates can be recalculated from the phase histories in this repository without any download:
```
pip install -r requirements.txt
cd code
python 5_movement_gpu.py
python 02_rate_uncertainty.py
```
Both scripts write to `data/sentinel1/` and `results/`. Step 5 needs an NVIDIA graphics card with CUDA 12 and takes less than a minute. Python 3.12 was used.
`4_phase_history_gpu.py` needs the original images placed on one map grid with COMPASS 0.5.6 (54 GB, not included). Their folder is set in `settings.py`.

## Input data (not included)
The inputs are openly available from their providers. Their own licenses apply. The names of all images used are in `data/image_lists/`.

| Data | Source |
|---|---|
| Sentinel-1 bursts, NISAR GUNW (provisional) | Alaska Satellite Facility, https://search.asf.alaska.edu |
| Sentinel-1 orbits | https://registry.opendata.aws/s1-orbits |
| Copernicus DEM GLO-30 | https://registry.opendata.aws/copernicus-dem |
| ESA WorldCover 2021 v200 | https://esa-worldcover.org |
| Global Surface Water v1.4 | https://global-surface-water.appspot.com |

## License
Code: MIT (`LICENSE`). Data and results: CC BY 4.0 (`LICENSE-DATA.md`).
