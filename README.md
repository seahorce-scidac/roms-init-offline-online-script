# ROMS initialization workflow script

This repository contains a working script that will be used for both the offline and online workflows to generate the necessary input data to run ROMS setup, given a mesh file, remapped data from a global model, ATM forcing conditions etc.

## Overview

This repository contains postprocessing scripts for generating ROMS (Regional Ocean Modeling System) forcing files from MPAS-O (Model for Prediction Across Scales Ocean) output remapped onto the Bay of Bengal ROMS grid. It is part of a one-way offline coupling workflow.

**Primary script:** `ROMS_remapped_files2forcings_20260316.py`

## Running the Scripts

Run from the `postprocess/` directory (grid files `roms_grid_BoB_v1.0.nc` and `roms_grid_niskine_v3nudge.nc` must be present):

```bash
python ROMS_remapped_files2forcings_20260316.py
```

Or interactively in the Jupyter notebooks (`.ipynb` files are the canonical source; the `.py` is exported from them).

## Data Paths

| Path | Contents |
|------|----------|
| `/global/cfs/cdirs/m4304/mpaso_30to10km_standalone_rerun/bayofbengal/bilin-bilin/` | Input ROMS history files (`roms_his*.nc`) from MPAS-O-remapped run |
| `/global/cfs/cdirs/m4304/kehinson/coupling/oneway_offline/BayofBengal/` | Output directory for generated forcing files |

Output files written:
- `remapped_grd_BoB_v2.1.nc` — corrected grid with remapped bathymetry and masks
- `bayofbengal_bry_v2_remapped_20260316.nc` — boundary conditions
- `bayofbengal_ini_v2_remapped_20260316.nc` — initial conditions (first timestep)
- `bayofbengal_clm_v2_remapped_20260316.nc` — climatology (all timesteps)

## Pipeline Architecture

The script follows a linear pipeline:

1. **Grid alignment check** — Visualizes misalignment between MPAS-O-remapped mask and ROMS grid mask.

2. **Corrected grid construction** — Derives new masks (rho/u/v/psi points) from the remapped history file (`his_ds.mask_rho`), replacing the original ROMS grid masks. Saves as `remapped_grd_BoB_v2.1.nc`.

3. **Depth-averaged velocity computation (ubar/vbar)** — Computes barotropic velocities via layer-thickness-weighted vertical integration using ROMS sigma-coordinate depths (`s_w`, `Cs_w`, `hc`). This is the most computationally expensive step.

4. **Boundary slice extraction** — Extracts N/S/E/W boundary slices of temp, salt, u, v, ubar, vbar, zeta from the full remapped dataset.

5. **NetCDF output** — Writes boundary, initial, and climatology forcing files by starting from a copy of the grid file and appending variables.

## Known Bugs in the Current Code

These should be fixed before the script can run correctly:

- **Line 23**: `import * from bichan_utils_KH` is invalid Python — should be `from bichan_utils_KH import *`. Note the local file is `bichan_utils.py`, not `bichan_utils_KH`.
- **Line 166**: `nugrd.to_netcdf(path, ...)` — `path` is undefined; should be `nugrdpath`.
- **Lines 477–512, 819–826, 943–950**: All `.rename()` calls are no-ops. `DataArray.rename()` returns a new object; results are discarded without assignment.
- **Lines 605–617**: `u_west`, `u_north`, `u_south` all have `long_name = '3D u-momentum east boundary condition'` (copy-paste error — directions are wrong).
- **Lines 648–680**: All `v_*` variables have `long_name = '3D/2D v-momentum east boundary condition'` regardless of actual direction.
- **Lines 624–637**: `ubar_west`, `ubar_north`, `ubar_south` have `long_name = '2D u-momentum east boundary condition'` (direction wrong in all three).
- **Line 308**: `np.float_` is deprecated since NumPy 1.24; replace with `float`.

## Refactoring Opportunities

- **Unused imports**: `uxarray`, `xhistogram`, `netCDF4`, `xroms` are imported but never used; `time` is imported twice.
- **`# In[N]:` comments** are Jupyter cell markers — meaningless in a `.py` file.
- **DataArray construction is highly repetitive**: the boundary slice wrapping (temp/salt/u/v/ubar/vbar/zeta × 4 sides = ~28 identical `xr.DataArray(...)` calls) and attribute assignment blocks (~28 × 4 attrs each) can be refactored into helper functions.
- **Attribute assignment** for boundary variables can be driven by a dict mapping `(variable, side)` → `long_name`, eliminating the copy-paste errors.
- The three output file sections (bry, ini, clm) share identical variable/attribute patterns and can share a `write_forcing_file()` helper.

## Key ROMS Sigma-Coordinate Notes

- Vertical depths at w-points: `Zo_w = hc*(s_w - Cs_w) + Cs_w*h`; full depth `z_w = Zo_w + zeta*(1 + Zo_w/h)`
- ubar/vbar = `sum(u * dz) / total_depth` where `dz = diff(z_w)` along `s_w`
- u-points stagger in xi, v-points stagger in eta; psi-points stagger in both
- ROMS expects time as float (days since epoch) — `ocean_time` from xarray must be cast via `np.float_`/`float`

## Environment

This runs on NERSC Perlmutter. The conda environment used by the collaborator (`kehinson`) is at `/global/homes/h/hetland/.conda/envs/seahorce/`.

Key packages: `xarray`, `numpy`, `netCDF4`, `matplotlib`, `cmocean`, `xroms`, `uxarray`.
