#!/usr/bin/env python
"""
Remapped Bay of Bengal files to ROMS forcings.

Reads MPASO output bilinearly remapped onto the Bay of Bengal ROMS grid
and writes ROMS-compatible NetCDF forcing files:

  remapped_grd_BoB_v2.1.nc           - corrected grid (remapped bathy + masks)
  bayofbengal_bry_v2_remapped_*.nc   - open boundary conditions
  bayofbengal_ini_v2_remapped_*.nc   - initial conditions (first timestep)
  bayofbengal_clm_v2_remapped_*.nc   - climatology (all timesteps)

Input history files are MPASO output remapped to the ROMS sigma-coordinate
grid via bilinear-bilinear interpolation.

Mask correction: The remapped MPASO mask is used in place of the original
ROMS mask to resolve land/sea alignment issues at the boundary.

Barotropic velocities: ubar/vbar are computed by depth-weighting the 3-D
u/v fields using ROMS sigma-coordinate layer thicknesses (dz = diff(z_w)).
"""

import shutil
import time
import warnings
from glob import glob

import cmocean.cm as cmo
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from bichan_utils import *

warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

HIS_GLOB   = '/global/cfs/cdirs/m4304/mpaso_30to10km_standalone_rerun/bayofbengal/bilin-bilin/roms_his*.nc'
ROOT_DIR   = '/global/cfs/cdirs/m4304/kehinson/coupling/oneway_offline/BayofBengal/'
GRID_FILE  = ROOT_DIR + 'roms_grid_BoB_v1.0.nc'
NUGRD_PATH = ROOT_DIR + 'remapped_grd_BoB_v2.1.nc'
BRY_PATH   = ROOT_DIR + 'bayofbengal_bry_v2_remapped_20260316.nc'
INI_PATH   = ROOT_DIR + 'bayofbengal_ini_v2_remapped_20260316.nc'
CLM_PATH   = ROOT_DIR + 'bayofbengal_clm_v2_remapped_20260316.nc'

TIME_REF   = '2020-01-01'
FILL_VALUE = -30000

# ROMS C-grid point type for each state variable
VAR_GRID = {
    'temp': 'rho', 'salt': 'rho', 'zeta': 'rho',
    'u': 'u', 'ubar': 'u',
    'v': 'v', 'vbar': 'v',
}

# Variables that carry a vertical (s_rho) dimension
VAR_3D = {'temp', 'salt', 'u', 'v'}

# CF-style metadata for each variable type
VAR_META = {
    'temp': {'long_name': 'potential temperature', 'units': 'degrees Celsius', 'field': 'temperature'},
    'salt': {'long_name': 'salinity',               'units': 'PSU',            'field': 'salinity'},
    'zeta': {'long_name': 'free-surface',           'units': 'meter',          'field': 'free-surface'},
    'u':    {'long_name': '3D u-momentum',          'units': 'meter second-1', 'field': 'u-velocity'},
    'v':    {'long_name': '3D v-momentum',          'units': 'meter second-1', 'field': 'v-velocity'},
    'ubar': {'long_name': '2D u-momentum',          'units': 'meter second-1', 'field': 'ubar-velocity'},
    'vbar': {'long_name': '2D v-momentum',          'units': 'meter second-1', 'field': 'vbar-velocity'},
}

SIDES = ['south', 'north', 'west', 'east']
# (dim-prefix, index) for slicing each boundary from the full domain
SIDE_SEL = {
    'south': ('eta',  0),
    'north': ('eta', -1),
    'west':  ('xi',   0),
    'east':  ('xi',  -1),
}

# All state variable names (order used when writing files)
STATE_VARS = ['temp', 'salt', 'u', 'v', 'ubar', 'vbar', 'zeta']


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def bry_dims(var, side):
    """Return xarray dimension names for a ROMS boundary variable.

    E/W boundaries vary along eta; N/S boundaries vary along xi.
    3-D variables additionally have a s_rho dimension.
    """
    g = VAR_GRID[var]
    horiz = f'eta_{g}' if side in ('east', 'west') else f'xi_{g}'
    return ['ocean_time', 's_rho', horiz] if var in VAR_3D else ['ocean_time', horiz]


def make_boundary_DA(data, ocean_time, ref_ds, var, side):
    """Wrap a boundary-slice array in an xr.DataArray with correct dims/coords."""
    dims = bry_dims(var, side)
    coords = [ocean_time] + [ref_ds[d] for d in dims[1:]]
    return xr.DataArray(data, coords=coords, dims=dims)


def field_dims(var):
    """Return xarray dimension names for a full-domain ROMS variable (ini/clm)."""
    g = VAR_GRID[var]
    spatial = [f'eta_{g}', f'xi_{g}']
    return ['ocean_time', 's_rho'] + spatial if var in VAR_3D else ['ocean_time'] + spatial


def make_field_da(data, ocean_time, ref_ds, var):
    """Wrap a full-domain array in an xr.DataArray with correct dims/coords."""
    dims = field_dims(var)
    coords = [ocean_time] + [ref_ds[d] for d in dims[1:]]
    return xr.DataArray(data, coords=coords, dims=dims)


def set_bry_attrs(ds, var, side):
    """Assign CF-style attributes to a boundary variable in ds."""
    meta = VAR_META[var]
    name = f'{var}_{side}'
    ds[name].attrs.update({
        '_FillValue': FILL_VALUE,
        'long_name':  f'{meta["long_name"]} {side} boundary condition',
        'units':       meta['units'],
        'field':      f'{meta["field"]}_{side}, scalar, series',
    })


def set_field_attrs(ds, var):
    """Assign CF-style attributes to a full-domain variable in ds (ini/clm)."""
    meta = VAR_META[var]
    ds[var].attrs.update({
        '_FillValue': FILL_VALUE,
        'long_name':   meta['long_name'],
        'units':        meta['units'],
        'field':       f'{meta["field"]}, scalar, series',
    })


# ---------------------------------------------------------------------------
# Load grid and history files
# ---------------------------------------------------------------------------

print(f'Grid file: {GRID_FILE}')
grd_ds = xr.open_dataset(GRID_FILE)

hfiles = sorted(glob(HIS_GLOB), key=lambda f: int(''.join(filter(str.isdigit, f))))
print(f'Found {len(hfiles)} history files')

# Quick diagnostics: check mask and bathymetry alignment
htds = xr.open_dataset(hfiles[0])

htds.h.where(grd_ds.mask_rho > 0).plot()
plt.xlim([310, 360]); plt.ylim([130, 180])
plt.show()

htds.salt.isel(ocean_time=0, s_rho=-1).where(grd_ds.mask_rho > 0).plot(cmap=cmo.haline)
plt.xlim([310, 360]); plt.ylim([130, 180])
plt.title('Salinity surface layer – zeros indicate mask misalignment')
plt.show()

(htds.h - grd_ds.h).plot(cmap=cmo.balance)
plt.title('Remapped Bathymetry minus ROMS Bathymetry')
plt.show()

# Open full multi-file dataset
his_ds = xr.open_mfdataset(hfiles, concat_dim='ocean_time', combine='nested')


# ---------------------------------------------------------------------------
# Build corrected grid (remapped bathy + masks)
# ---------------------------------------------------------------------------

# Derive masks on all stagger points from the remapped rho-point mask
hmask_rho = his_ds.mask_rho.isel(ocean_time=0).values
hmask_u   = hmask_rho[:, 1:]  * hmask_rho[:, :-1]
hmask_v   = hmask_rho[1:, :]  * hmask_rho[:-1, :]
hmask_psi = (hmask_rho[1:, 1:] * hmask_rho[:-1, 1:] *
             hmask_rho[1:, :-1] * hmask_rho[:-1, :-1])

rhomask_da = xr.DataArray(
    hmask_rho,
    dims=['eta_rho', 'xi_rho'],
    coords={'eta_rho': grd_ds.eta_rho.data, 'xi_rho': grd_ds.xi_rho.data},
    attrs={'long_name': 'mask on RHO-points.', 'flag_values': '0., 1.',
           'flag_meanings': 'land, water'},
)
umask_da = xr.DataArray(
    hmask_u,
    dims=['eta_u', 'xi_u'],
    coords={'eta_u': grd_ds.eta_u.data, 'xi_u': grd_ds.xi_u.data},
    attrs={'long_name': 'mask on U-points.', 'flag_values': '0., 1.',
           'flag_meanings': 'land, water'},
)
vmask_da = xr.DataArray(
    hmask_v,
    dims=['eta_v', 'xi_v'],
    coords={'eta_v': grd_ds.eta_v.data, 'xi_v': grd_ds.xi_v.data},
    attrs={'long_name': 'mask on V-points.', 'flag_values': '0., 1.',
           'flag_meanings': 'land, water'},
)
psimask_da = xr.DataArray(
    hmask_psi,
    dims=['eta_psi', 'xi_psi'],
    coords={'eta_psi': grd_ds.eta_psi.data, 'xi_psi': grd_ds.xi_psi.data},
    attrs={'long_name': 'mask on PSI-points.', 'flag_values': '0., 1.',
           'flag_meanings': 'land, water'},
)

nugrd = grd_ds.copy()
nugrd['h']        = his_ds.h.isel(ocean_time=0)
nugrd['mask_rho'] = rhomask_da
nugrd['mask_u']   = umask_da
nugrd['mask_v']   = vmask_da
nugrd['mask_psi'] = psimask_da

nugrd.to_netcdf(NUGRD_PATH, format='NETCDF4_CLASSIC')
print(f'Corrected grid written: {NUGRD_PATH}')


# ---------------------------------------------------------------------------
# Compute barotropic (depth-averaged) velocities
#
# Layer thickness: dz = diff(z_w) along s_w
# ubar = sum(u * dz, axis=s_rho) / total_depth
# ---------------------------------------------------------------------------

# Sigma-coordinate depth at w-points (single reference timestep + zeta=0)
Zo_w = grd_ds.hc * (grd_ds.s_w - grd_ds.Cs_w) + grd_ds.Cs_w * his_ds.h.isel(ocean_time=0)
z_w  = Zo_w + his_ds.zeta.values[0, :, :] * (1 + Zo_w / his_ds.h.isel(ocean_time=0))
z_wt = z_w.expand_dims(dim={'ocean_time': his_ds.ocean_time.size})

# Interpolate z_w to u- and v-stagger points
z_u = 0.5 * (z_wt[:, :, :, :-1] + z_wt[:, :, :, 1:])
z_v = 0.5 * (z_wt[:, :, :-1, :] + z_wt[:, :, 1:, :])

t0 = time.time()

# U barotropic velocity
zu_fill = z_u.interpolate_na(dim='xi_rho',  method='nearest', fill_value='extrapolate')
zu_fill = zu_fill.interpolate_na(dim='eta_rho', method='nearest', fill_value='extrapolate')
ztu      = zu_fill.transpose('eta_rho', 'xi_rho', 'ocean_time', 's_w')
ztu_diff = ztu.diff('s_w')
hu_t     = his_ds.u.transpose('eta_u', 'xi_u', 'ocean_time', 's_rho')
u_weighted = hu_t.values * ztu_diff.values
dst_ubar   = np.sum(u_weighted, axis=3) / np.abs(ztu[:, :, :, 0])
print(f'ubar computed ({time.time()-t0:.1f}s)')

# V barotropic velocity
zv_fill = z_v.interpolate_na(dim='xi_rho',  method='nearest', fill_value='extrapolate')
zv_fill = zv_fill.interpolate_na(dim='eta_rho', method='nearest', fill_value='extrapolate')
ztv      = zv_fill.transpose('eta_rho', 'xi_rho', 'ocean_time', 's_w')
ztv_diff = ztv.diff('s_w')
hv_t     = his_ds.v.transpose('eta_v', 'xi_v', 'ocean_time', 's_rho')
v_weighted = hv_t.values * ztv_diff.values
dst_vbar   = np.sum(v_weighted, axis=3) / np.abs(ztv[:, :, :, 0])
print(f'vbar computed ({time.time()-t0:.1f}s)')


# ---------------------------------------------------------------------------
# Collect full-domain fields for ini/clm output
# ---------------------------------------------------------------------------

ocean_time = np.array(list(map(float, his_ds.ocean_time.values)))

full_fields = {
    'temp': his_ds.temp,
    'salt': his_ds.salt,
    'u':    his_ds.u,
    'v':    his_ds.v,
    'ubar': dst_ubar.transpose('ocean_time', 'eta_rho', 'xi_rho').values,
    'vbar': dst_vbar.transpose('ocean_time', 'eta_rho', 'xi_rho').values,
    'zeta': his_ds.zeta,
}


# ---------------------------------------------------------------------------
# Extract boundary slices (S, N, W, E) for all state variables
# ---------------------------------------------------------------------------

print('Extracting boundary slices...')
t0 = time.time()

bry = {}
for var in ['temp', 'salt', 'u', 'v', 'zeta']:
    g = VAR_GRID[var]
    for side, (dim_pfx, idx) in SIDE_SEL.items():
        bry[f'{var}_{side}'] = his_ds[var].isel({f'{dim_pfx}_{g}': idx}).values

for side, (dim_pfx, idx) in SIDE_SEL.items():
    # dst_ubar/vbar are indexed on rho-point dims; np.transpose moves ocean_time first
    bry[f'ubar_{side}'] = np.transpose(dst_ubar.isel({f'{dim_pfx}_rho': idx}).values)
    bry[f'vbar_{side}'] = np.transpose(dst_vbar.isel({f'{dim_pfx}_rho': idx}).values)

print(f'  Done ({time.time()-t0:.1f}s)')


# ---------------------------------------------------------------------------
# Write boundary conditions file
# ---------------------------------------------------------------------------

shutil.copy(NUGRD_PATH, BRY_PATH)
wbry_ds = xr.open_dataset(NUGRD_PATH)

wbry_ds['ocean_time'] = xr.DataArray(ocean_time, coords=[ocean_time], dims=['ocean_time'])
wbry_ds.ocean_time.attrs.update({
    'long_name': f'time since {TIME_REF} 00:00:00',
    'units':     f'days since {TIME_REF}',
    'field':     'ocean_time, scalar, series',
})

for var in STATE_VARS:
    for side in SIDES:
        name = f'{var}_{side}'
        wbry_ds[name] = make_boundary_DA(bry[name], ocean_time, wbry_ds, var, side)
        set_bry_attrs(wbry_ds, var, side)

wbry_ds.to_netcdf(BRY_PATH, mode='a', format='NETCDF4', engine='netcdf4')
print(f'Boundary file written: {BRY_PATH}')


# ---------------------------------------------------------------------------
# Write initial conditions file (first timestep only)
# ---------------------------------------------------------------------------

shutil.copy(NUGRD_PATH, INI_PATH)
wini_ds = xr.open_dataset(NUGRD_PATH)

ini_time = np.array([float(his_ds.ocean_time.values[0])])

wini_ds['ocean_time'] = xr.DataArray(ini_time[0], coords=[ini_time], dims=['ocean_time'])
wini_ds.ocean_time.attrs.update({
    'long_name': f'time since initialization, {TIME_REF} 00:00:00',
    'units':     'days',
    'field':     'ocean_time, scalar, series',
})

ini_data = {
    'temp': full_fields['temp'].isel(ocean_time=[0]),
    'salt': full_fields['salt'].isel(ocean_time=[0]),
    'u':    full_fields['u'].isel(ocean_time=[0]),
    'v':    full_fields['v'].isel(ocean_time=[0]),
    'ubar': full_fields['ubar'][[0], :, :],
    'vbar': full_fields['vbar'][[0], :, :],
    'zeta': full_fields['zeta'].isel(ocean_time=[0]),
}

for var, data in ini_data.items():
    wini_ds[var] = make_field_da(data, ini_time, wini_ds, var)
    set_field_attrs(wini_ds, var)

wini_ds.to_netcdf(INI_PATH, mode='a', format='NETCDF4', engine='netcdf4')
print(f'Initial conditions file written: {INI_PATH}')


# ---------------------------------------------------------------------------
# Write climatology file (all timesteps)
# ---------------------------------------------------------------------------

shutil.copy(NUGRD_PATH, CLM_PATH)
wclm_ds = xr.open_dataset(NUGRD_PATH)

wclm_ds['ocean_time'] = xr.DataArray(ocean_time, coords=[ocean_time], dims=['ocean_time'])
wclm_ds.ocean_time.attrs.update({
    'long_name': f'time since initialization, {TIME_REF} 00:00:00',
    'units':     'days',
    'field':     'ocean_time, scalar, series',
})

for var in STATE_VARS:
    wclm_ds[var] = make_field_da(full_fields[var], ocean_time, wclm_ds, var)
    set_field_attrs(wclm_ds, var)

wclm_ds.to_netcdf(CLM_PATH, mode='a', format='NETCDF4', engine='netcdf4')
print(f'Climatology file written: {CLM_PATH}')


