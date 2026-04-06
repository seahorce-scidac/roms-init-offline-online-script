#!/usr/bin/env python
# coding: utf-8

# # Remapped Bay of Bengal files to ROMS forcings

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import xroms
from xhistogram.xarray import histogram
import netCDF4
import cmocean.cm as cmo
import uxarray as ux

from glob import glob
import os
import time
import shutil

import warnings
warnings.filterwarnings('ignore')

import * from bichan_utils_KH


#run /global/homes/k/kehinson/Notebooks/bichan_utils_KH.py
#run bichan_utils_KH.py


#dirpath = '/global/cfs/cdirs/m4304/kehinson/coupling/oneway_offline/BayofBengal/'
#grdfile = dirpath + 'roms_grid_BoB_v1.0.nc'
grdfile = 'roms_grid_BoB_v1.0.nc'
print(grdfile)

grd_ds = xr.open_dataset(grdfile)


# Load history files

hisdir = '/global/cfs/cdirs/m4304/mpaso_30to10km_standalone_rerun/bayofbengal/bilin-bilin/roms_his*.nc'
hfiles = glob(hisdir)
hfiles.sort(key=lambda f: int(''.join(filter(str.isdigit, f))))


# ### Do a quick check of where mask does not line up, correct this

htds = xr.open_dataset(hfiles[0])
htds.h.where(grd_ds.mask_rho>0).plot()
plt.xlim([310, 360])
plt.ylim([130, 180])


htds.salt.isel(ocean_time=0, s_rho=-1).where(grd_ds.mask_rho>0).plot(cmap=cmo.haline)
plt.xlim([310, 360])
plt.ylim([130, 180])
print('Salinity values of 0 indicate mask misalignment')


# ### Check to see if bathymetry for grid and remapped files also differ


# Remapped ROMS bathymetry
bb = htds.h - grd_ds.h
bb.plot(cmap=cmo.balance)
plt.title('Remapped Bathymetry minus ROMS Bathymetry')


# ## Open up full remapped dataset

his_ds = xr.open_mfdataset(hfiles, concat_dim="ocean_time", combine="nested")


# ### Check some of the vertical grid metrics from remapped files to ensure alignment when writing forcing files

grd_ds.hc.values
his_ds.hc


# ## Copy grid dataset as new array, modify depths, mask, other vertical parameters as needed

nugrd = grd_ds.copy()

hmask_rho = his_ds.mask_rho.isel(ocean_time=0).values
hmask_u = hmask_rho[:, 1:] * hmask_rho[:, :-1]
hmask_v = hmask_rho[1:, :] * hmask_rho[:-1, :]
hmask_psi = (hmask_rho[1:, 1:] * hmask_rho[:-1, 1:] *
            hmask_rho[1:, :-1] * hmask_rho[:-1, :-1])


# In[16]:


rhomask_da = xr.DataArray(
    data=hmask_rho,
    dims=["eta_rho","xi_rho"],
    coords=dict(
        eta_rho=(["eta_rho"], grd_ds.eta_rho.data),
        xi_rho=(["xi_rho"], grd_ds.xi_rho.data),
    ),
    attrs=dict(
        long_name="mask on RHO-points.",
        flag_values="0., 1.",
        flag_meanings="land, water",
    ),
)

umask_da = xr.DataArray(
    data=hmask_u,
    dims=["eta_u","xi_u"],
    coords=dict(
        eta_u=(["eta_u"], grd_ds.eta_u.data),
        xi_u=(["xi_u"], grd_ds.xi_u.data),
    ),
    attrs=dict(
        long_name="mask on U-points.",
        flag_values="0., 1.",
        flag_meanings="land, water",
    ),
)

vmask_da = xr.DataArray(
    data=hmask_v,
    dims=["eta_v","xi_v"],
    coords=dict(
        eta_v=(["eta_v"], grd_ds.eta_v.data),
        xi_v=(["xi_v"], grd_ds.xi_v.data),
    ),
    attrs=dict(
        long_name="mask on V-points.",
        flag_values="0., 1.",
        flag_meanings="land, water",
    ),
)

psimask_da = xr.DataArray(
    data=hmask_psi,
    dims=["eta_psi","xi_psi"],
    coords=dict(
        eta_psi=(["eta_psi"], grd_ds.eta_psi.data),
        xi_psi=(["xi_psi"], grd_ds.xi_psi.data),
    ),
    attrs=dict(
        long_name="mask on PSI-points.",
        flag_values="0., 1.",
        flag_meanings="land, water",
    ),
)


# In[17]:


# Replace h and mask values for new grid file

nugrd['h'] = his_ds.h.isel(ocean_time=0)
nugrd['mask_rho'] = rhomask_da
nugrd['mask_u'] = umask_da
nugrd['mask_v'] = vmask_da
nugrd['mask_psi'] = psimask_da


# In[18]:

#roms_grid_BoB_v1.0.nc
nugrdpath = '/global/cfs/cdirs/m4304/kehinson/coupling/oneway_offline/BayofBengal/remapped_grd_BoB_v2.1.nc'
nugrd.to_netcdf(path, format="NETCDF4_CLASSIC")


# ## Create boundary forcings

# In[19]:


# Create arrays for 2-D averaged u and v velocities too

Zo_w = grd_ds.hc * (grd_ds.s_w - grd_ds.Cs_w) + grd_ds.Cs_w * his_ds.h.isel(ocean_time=0)
z_w = Zo_w + his_ds.zeta.values[0, :, :] * (1 + Zo_w / his_ds.h.isel(ocean_time=0))
z_wt = z_w.expand_dims(dim={"ocean_time": his_ds.ocean_time.size})


# In[20]:


# To get depths on u and v points

z_u = 0.5 * (z_wt[:,:,:,:-1] + \
        z_wt[:,:,:,1:])
z_v = 0.5 * (z_wt[:,:,:-1,:] + \
        z_wt[:,:,1:,:])


# In[21]:


# Put array into correct configuration
ztu = z_u.transpose('eta_rho', 'xi_rho', 'ocean_time', 's_w')
ztu_diff = ztu.diff('s_w')


# In[22]:


# Weight and average U and V velocities
import time

start_time = time.time()

# U velocities
zu_fill = z_u.interpolate_na(dim="xi_rho", method="nearest", fill_value="extrapolate")
zu_fill = zu_fill.interpolate_na(dim="eta_rho", method="nearest", fill_value="extrapolate")
ztu = zu_fill.transpose('eta_rho', 'xi_rho', 'ocean_time', 's_w')
ztu_diff = ztu.diff('s_w')
print("--- %s seconds ---" % (time.time() - start_time))

hu_t = his_ds.u.transpose('eta_u', 'xi_u', 'ocean_time', 's_rho')
u_weighted = hu_t.values * ztu_diff.values
dst_ubar = np.sum(u_weighted, axis=3) / np.abs(ztu[:, :, :, 0])
print("--- %s seconds ---" % (time.time() - start_time))

# V velocities
zv_fill = z_v.interpolate_na(dim="xi_rho", method="nearest", fill_value="extrapolate")
zv_fill = zv_fill.interpolate_na(dim="eta_rho", method="nearest", fill_value="extrapolate")
ztv = zv_fill.transpose('eta_rho', 'xi_rho', 'ocean_time', 's_w')
ztv_diff = ztv.diff('s_w')
print("--- %s seconds ---" % (time.time() - start_time))

hv_t = his_ds.v.transpose('eta_v', 'xi_v', 'ocean_time', 's_rho')
v_weighted = hv_t.values * ztv_diff.values
dst_vbar = np.sum(v_weighted, axis=3) / np.abs(ztv[:, :, :, 0])

print("--- %s seconds ---" % (time.time() - start_time))


# In[23]:


# Select boundary values for S, N, W, and E sides of grid
t0 = time.time()
temp_south = his_ds.temp.isel(eta_rho=0).values
temp_north = his_ds.temp.isel(eta_rho=-1).values
temp_west = his_ds.temp.isel(xi_rho=0).values
temp_east = his_ds.temp.isel(xi_rho=-1).values
print(time.time()-t0)
print('Temp values acquired')

salt_south = his_ds.salt.isel(eta_rho=0).values
salt_north = his_ds.salt.isel(eta_rho=-1).values
salt_west = his_ds.salt.isel(xi_rho=0).values
salt_east = his_ds.salt.isel(xi_rho=-1).values
print('Salt values acquired')

u_south = his_ds.u.isel(eta_u=0).values
u_north = his_ds.u.isel(eta_u=-1).values
u_west = his_ds.u.isel(xi_u=0).values
u_east = his_ds.u.isel(xi_u=-1).values
print('U values acquired')

v_south = his_ds.v.isel(eta_v=0).values
v_north = his_ds.v.isel(eta_v=-1).values
v_west = his_ds.v.isel(xi_v=0).values
v_east = his_ds.v.isel(xi_v=-1).values
print('V values acquired')

ubar_south = np.transpose(dst_ubar.isel(eta_rho=0).values)
ubar_north = np.transpose(dst_ubar.isel(eta_rho=-1).values)
ubar_west = np.transpose(dst_ubar.isel(xi_rho=0).values)
ubar_east = np.transpose(dst_ubar.isel(xi_rho=-1).values)
print('Ubar values acquired')

vbar_south = np.transpose(dst_vbar.isel(eta_rho=0).values)
vbar_north = np.transpose(dst_vbar.isel(eta_rho=-1).values)
vbar_west = np.transpose(dst_vbar.isel(xi_rho=0).values)
vbar_east = np.transpose(dst_vbar.isel(xi_rho=-1).values)
print('Vbar values acquired')

zeta_south = his_ds.zeta.isel(eta_rho=0).values
zeta_north = his_ds.zeta.isel(eta_rho=-1).values
zeta_west = his_ds.zeta.isel(xi_rho=0).values
zeta_east = his_ds.zeta.isel(xi_rho=-1).values
print('Zeta values acquired')

print(time.time()-t0)


# In[24]:


# Grab full dataset tracer fields
temp_ini = his_ds.temp
salt_ini = his_ds.salt

# Velocity fields
u_ini = his_ds.u
v_ini = his_ds.v
ubar_ini = dst_ubar.transpose('ocean_time', 'eta_rho', 'xi_rho').values
vbar_ini = dst_vbar.transpose('ocean_time', 'eta_rho', 'xi_rho').values

# SSH field
zeta_ini = his_ds.zeta


# In[25]:


# Reformat ocean_time into floating point values to be read correctly by ROMS

grab_time = his_ds.ocean_time.values
ocean_time = np.array(list(map(np.float_, grab_time)))
ocean_time


# ## Save outputs to new boundary file

# In[29]:


# Copy grid file as boundary file, add in variables for ROMS run

rootdir = '/global/cfs/cdirs/m4304/kehinson/coupling/oneway_offline/BayofBengal/'
write_bry_file = rootdir + 'bayofbengal_bry_v2_remapped_20260316.nc'

shutil.copy(grdfile, write_bry_file)
wbry_ds = xr.open_dataset(nugrdpath)


# In[30]:


# Write variables to xarray DataArrays

# ocean_time = [0]
xr_time = xr.DataArray(ocean_time, coords=[ocean_time], dims=['ocean_time'])

#-------------------------------------------------------------------------#
# Temperature
xt_west = xr.DataArray(temp_west, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.eta_rho],
             dims=['ocean_time', 's_rho', 'eta_rho'])

xt_east = xr_temp = xr.DataArray(temp_east, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.eta_rho],
             dims=['ocean_time', 's_rho', 'eta_rho'])

xt_north = xr.DataArray(temp_north, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.xi_rho],
             dims=['ocean_time', 's_rho', 'xi_rho'])

xt_south = xr.DataArray(temp_south, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.xi_rho],
             dims=['ocean_time', 's_rho', 'xi_rho'])

#-------------------------------------------------------------------------#
# Salinity
xs_west = xr.DataArray(salt_west, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.eta_rho],
             dims=['ocean_time', 's_rho', 'eta_rho'])

xs_east = xr.DataArray(salt_east, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.eta_rho],
             dims=['ocean_time', 's_rho', 'eta_rho'])

xs_north = xr.DataArray(salt_north, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.xi_rho],
             dims=['ocean_time', 's_rho', 'xi_rho'])

xs_south = xr.DataArray(salt_south, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.xi_rho],
             dims=['ocean_time', 's_rho', 'xi_rho'])

#-------------------------------------------------------------------------#
# U Velocity
xu_east = xr.DataArray(u_east, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.eta_u],
             dims=['ocean_time', 's_rho', 'eta_u'])

xu_west = xr.DataArray(u_west, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.eta_u],
             dims=['ocean_time', 's_rho', 'eta_u'])

xu_north = xr.DataArray(u_north, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.xi_u],
             dims=['ocean_time', 's_rho', 'xi_u'])

xu_south = xr.DataArray(u_south, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.xi_u],
             dims=['ocean_time', 's_rho', 'xi_u'])

xubar_east = xr.DataArray(ubar_east, coords=[ocean_time, wbry_ds.eta_u],
             dims=['ocean_time', 'eta_u'])

xubar_west = xr.DataArray(ubar_west, coords=[ocean_time, wbry_ds.eta_u],
             dims=['ocean_time', 'eta_u'])

xubar_north = xr.DataArray(ubar_north, coords=[ocean_time, wbry_ds.xi_u],
             dims=['ocean_time', 'xi_u'])

xubar_south = xr.DataArray(ubar_south, coords=[ocean_time, wbry_ds.xi_u],
             dims=['ocean_time', 'xi_u'])

#-------------------------------------------------------------------------#
# V Velocity
xv_east = xr.DataArray(v_east, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.eta_v],
             dims=['ocean_time', 's_rho', 'eta_v'])

xv_west = xr.DataArray(v_west, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.eta_v],
             dims=['ocean_time', 's_rho', 'eta_v'])

xv_north = xr.DataArray(v_north, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.xi_v],
             dims=['ocean_time', 's_rho', 'xi_v'])

xv_south = xr.DataArray(v_south, coords=[ocean_time, wbry_ds.s_rho, wbry_ds.xi_v],
             dims=['ocean_time', 's_rho', 'xi_v'])

xvbar_east = xr.DataArray(vbar_east, coords=[ocean_time, wbry_ds.eta_v],
             dims=['ocean_time', 'eta_v'])

xvbar_west = xr.DataArray(vbar_west, coords=[ocean_time, wbry_ds.eta_v],
             dims=['ocean_time', 'eta_v'])

xvbar_north = xr.DataArray(vbar_north, coords=[ocean_time, wbry_ds.xi_v],
             dims=['ocean_time', 'xi_v'])

xvbar_south = xr.DataArray(vbar_south, coords=[ocean_time, wbry_ds.xi_v],
             dims=['ocean_time', 'xi_v'])

#-------------------------------------------------------------------------#
# Zeta

xz_east = xr.DataArray(zeta_east, coords=[ocean_time, wbry_ds.eta_rho],
             dims=['ocean_time', 'eta_rho'])

xz_west = xr.DataArray(zeta_west, coords=[ocean_time, wbry_ds.eta_rho],
             dims=['ocean_time', 'eta_rho'])

xz_north = xr.DataArray(zeta_north, coords=[ocean_time, wbry_ds.xi_rho],
             dims=['ocean_time', 'xi_rho'])

xz_south = xr.DataArray(zeta_south, coords=[ocean_time, wbry_ds.xi_rho],
             dims=['ocean_time', 'xi_rho'])



# In[31]:


# Add datasets to imported write dataset

wbry_ds['temp_west'] = xt_west
wbry_ds['temp_east'] = xt_east
wbry_ds['temp_north'] = xt_north
wbry_ds['temp_south'] = xt_south

wbry_ds['salt_west'] = xs_west
wbry_ds['salt_east'] = xs_east
wbry_ds['salt_north'] = xs_north
wbry_ds['salt_south'] = xs_south

wbry_ds['u_west'] = xu_west
wbry_ds['u_east'] = xu_east
wbry_ds['u_north'] = xu_north
wbry_ds['u_south'] = xu_south
wbry_ds['ubar_west'] = xubar_west
wbry_ds['ubar_east'] = xubar_east
wbry_ds['ubar_north'] = xubar_north
wbry_ds['ubar_south'] = xubar_south

wbry_ds['v_west'] = xv_west
wbry_ds['v_east'] = xv_east
wbry_ds['v_north'] = xv_north
wbry_ds['v_south'] = xv_south
wbry_ds['vbar_west'] = xvbar_west
wbry_ds['vbar_east'] = xvbar_east
wbry_ds['vbar_north'] = xvbar_north
wbry_ds['vbar_south'] = xvbar_south

wbry_ds['zeta_west'] = xz_west
wbry_ds['zeta_east'] = xz_east
wbry_ds['zeta_north'] = xz_north
wbry_ds['zeta_south'] = xz_south

wbry_ds['ocean_time'] = xr_time


# In[32]:


# Rename data arrays

wbry_ds.ocean_time.rename('ocean_time')

wbry_ds.temp_west.rename('temp_west')
wbry_ds.temp_east.rename('temp_east')
wbry_ds.temp_south.rename('temp_south')
wbry_ds.temp_north.rename('temp_north')

wbry_ds.salt_west.rename('salt_west')
wbry_ds.salt_east.rename('salt_east')
wbry_ds.salt_south.rename('salt_south')
wbry_ds.salt_north.rename('salt_north')

wbry_ds.zeta_west.rename('zeta_west')
wbry_ds.zeta_east.rename('zeta_east')
wbry_ds.zeta_south.rename('zeta_south')
wbry_ds.zeta_north.rename('zeta_north')

wbry_ds.u_west.rename('u_west')
wbry_ds.u_east.rename('u_east')
wbry_ds.u_south.rename('u_south')
wbry_ds.u_north.rename('u_north')

wbry_ds.v_west.rename('v_west')
wbry_ds.v_east.rename('v_east')
wbry_ds.v_south.rename('v_south')
wbry_ds.v_north.rename('v_north')

wbry_ds.ubar_west.rename('ubar_west')
wbry_ds.ubar_east.rename('ubar_east')
wbry_ds.ubar_south.rename('ubar_south')
wbry_ds.ubar_north.rename('ubar_north')

wbry_ds.vbar_west.rename('vbar_west')
wbry_ds.vbar_east.rename('vbar_east')
wbry_ds.vbar_south.rename('vbar_south')
wbry_ds.vbar_north.rename('vbar_north')


# In[33]:


# Assign attributes to new variables in dataset

#---------------------------------------------------------------------------#
# Time

wbry_ds.ocean_time.attrs['long_name'] = 'time since 2020-01-01 00:00:00'
wbry_ds.ocean_time.attrs['units'] = 'days since 2020-01-01'
wbry_ds.ocean_time.attrs['field'] = 'ocean_time, scalar, series'

#---------------------------------------------------------------------------#
# Temperature

wbry_ds.temp_east.attrs['_FillValue'] = -30000
wbry_ds.temp_east.attrs['long_name'] = 'potential temperature east boundary condition'
wbry_ds.temp_east.attrs['units'] = 'degrees Celsius'
wbry_ds.temp_east.attrs['field'] = 'temperature_east, scalar, series'

wbry_ds.temp_west.attrs['_FillValue'] = -30000
wbry_ds.temp_west.attrs['long_name'] = 'potential temperature west boundary condition'
wbry_ds.temp_west.attrs['units'] = 'degrees Celsius'
wbry_ds.temp_west.attrs['field'] = 'temperature_west, scalar, series'

wbry_ds.temp_south.attrs['_FillValue'] = -30000
wbry_ds.temp_south.attrs['long_name'] = 'potential temperature south boundary condition'
wbry_ds.temp_south.attrs['units'] = 'degrees Celsius'
wbry_ds.temp_south.attrs['field'] = 'temperature_south, scalar, series'

wbry_ds.temp_north.attrs['_FillValue'] = -30000
wbry_ds.temp_north.attrs['long_name'] = 'potential temperature north boundary condition'
wbry_ds.temp_north.attrs['units'] = 'degrees Celsius'
wbry_ds.temp_north.attrs['field'] = 'temperature_north, scalar, series'

#---------------------------------------------------------------------------#
# Salinity

wbry_ds.salt_east.attrs['_FillValue'] = -30000
wbry_ds.salt_east.attrs['long_name'] = 'salinity east boundary condition'
wbry_ds.salt_east.attrs['units'] = 'PSU'
wbry_ds.salt_east.attrs['field'] = 'salinity, scalar, series'

wbry_ds.salt_west.attrs['_FillValue'] = -30000
wbry_ds.salt_west.attrs['long_name'] = 'salinity west boundary condition'
wbry_ds.salt_west.attrs['units'] = 'PSU'
wbry_ds.salt_west.attrs['field'] = 'salinity, scalar, series'

wbry_ds.salt_north.attrs['_FillValue'] = -30000
wbry_ds.salt_north.attrs['long_name'] = 'salinity north boundary condition'
wbry_ds.salt_north.attrs['units'] = 'PSU'
wbry_ds.salt_north.attrs['field'] = 'salinity, scalar, series'

wbry_ds.salt_south.attrs['_FillValue'] = -30000
wbry_ds.salt_south.attrs['long_name'] = 'salinity south boundary condition'
wbry_ds.salt_south.attrs['units'] = 'PSU'
wbry_ds.salt_south.attrs['field'] = 'salinity, scalar, series'

#---------------------------------------------------------------------------#
# Zeta

wbry_ds.zeta_east.attrs['_FillValue'] = -30000
wbry_ds.zeta_east.attrs['long_name'] = 'free-surface east boundary condition'
wbry_ds.zeta_east.attrs['units'] = 'meter'
wbry_ds.zeta_east.attrs['field'] = 'free-surface, scalar, series'

wbry_ds.zeta_west.attrs['_FillValue'] = -30000
wbry_ds.zeta_west.attrs['long_name'] = 'free-surface west boundary condition'
wbry_ds.zeta_west.attrs['units'] = 'meter'
wbry_ds.zeta_west.attrs['field'] = 'free-surface, scalar, series'

wbry_ds.zeta_north.attrs['_FillValue'] = -30000
wbry_ds.zeta_north.attrs['long_name'] = 'free-surface north boundary condition'
wbry_ds.zeta_north.attrs['units'] = 'meter'
wbry_ds.zeta_north.attrs['field'] = 'free-surface, scalar, series'

wbry_ds.zeta_south.attrs['_FillValue'] = -30000
wbry_ds.zeta_south.attrs['long_name'] = 'free-surface south boundary condition'
wbry_ds.zeta_south.attrs['units'] = 'meter'
wbry_ds.zeta_south.attrs['field'] = 'free-surface, scalar, series'

#---------------------------------------------------------------------------#
# U velocities

wbry_ds.u_east.attrs['_FillValue'] = -30000
wbry_ds.u_east.attrs['long_name'] = '3D u-momentum east boundary condition'
wbry_ds.u_east.attrs['units'] = 'meter second-1'
wbry_ds.u_east.attrs['field'] = 'u_east, scalar, series'

wbry_ds.u_west.attrs['_FillValue'] = -30000
wbry_ds.u_west.attrs['long_name'] = '3D u-momentum east boundary condition'
wbry_ds.u_west.attrs['units'] = 'meter second-1'
wbry_ds.u_west.attrs['field'] = 'u_west, scalar, series'

wbry_ds.u_north.attrs['_FillValue'] = -30000
wbry_ds.u_north.attrs['long_name'] = '3D u-momentum east boundary condition'
wbry_ds.u_north.attrs['units'] = 'meter second-1'
wbry_ds.u_north.attrs['field'] = 'u_north, scalar, series'

wbry_ds.u_south.attrs['_FillValue'] = -30000
wbry_ds.u_south.attrs['long_name'] = '3D u-momentum east boundary condition'
wbry_ds.u_south.attrs['units'] = 'meter second-1'
wbry_ds.u_south.attrs['field'] = 'u_south, scalar, series'

wbry_ds.ubar_east.attrs['_FillValue'] = -30000
wbry_ds.ubar_east.attrs['long_name'] = '2D u-momentum east boundary condition'
wbry_ds.ubar_east.attrs['units'] = 'meter second-1'
wbry_ds.ubar_east.attrs['field'] = 'ubar-east, scalar, series'

wbry_ds.ubar_west.attrs['_FillValue'] = -30000
wbry_ds.ubar_west.attrs['long_name'] = '2D u-momentum east boundary condition'
wbry_ds.ubar_west.attrs['units'] = 'meter second-1'
wbry_ds.ubar_west.attrs['field'] = 'ubar-west, scalar, series'

wbry_ds.ubar_north.attrs['_FillValue'] = -30000
wbry_ds.ubar_north.attrs['long_name'] = '2D u-momentum east boundary condition'
wbry_ds.ubar_north.attrs['units'] = 'meter second-1'
wbry_ds.ubar_north.attrs['field'] = 'ubar-north, scalar, series'

wbry_ds.ubar_south.attrs['_FillValue'] = -30000
wbry_ds.ubar_south.attrs['long_name'] = '2D u-momentum east boundary condition'
wbry_ds.ubar_south.attrs['units'] = 'meter second-1'
wbry_ds.ubar_south.attrs['field'] = 'ubar-south, scalar, series'

#---------------------------------------------------------------------------#
# V velocities

wbry_ds.v_east.attrs['_FillValue'] = -30000
wbry_ds.v_east.attrs['long_name'] = '3D v-momentum east boundary condition'
wbry_ds.v_east.attrs['units'] = 'meter second-1'
wbry_ds.v_east.attrs['field'] = 'v_east, scalar, series'

wbry_ds.v_west.attrs['_FillValue'] = -30000
wbry_ds.v_west.attrs['long_name'] = '3D v-momentum east boundary condition'
wbry_ds.v_west.attrs['units'] = 'meter second-1'
wbry_ds.v_west.attrs['field'] = 'v_west, scalar, series'

wbry_ds.v_north.attrs['_FillValue'] = -30000
wbry_ds.v_north.attrs['long_name'] = '3D v-momentum east boundary condition'
wbry_ds.v_north.attrs['units'] = 'meter second-1'
wbry_ds.v_north.attrs['field'] = 'v_north, scalar, series'

wbry_ds.v_south.attrs['_FillValue'] = -30000
wbry_ds.v_south.attrs['long_name'] = '3D v-momentum east boundary condition'
wbry_ds.v_south.attrs['units'] = 'meter second-1'
wbry_ds.v_south.attrs['field'] = 'v_south, scalar, series'

wbry_ds.vbar_east.attrs['_FillValue'] = -30000
wbry_ds.vbar_east.attrs['long_name'] = '2D v-momentum east boundary condition'
wbry_ds.vbar_east.attrs['units'] = 'meter second-1'
wbry_ds.vbar_east.attrs['field'] = 'vbar-east, scalar, series'

wbry_ds.vbar_west.attrs['_FillValue'] = -30000
wbry_ds.vbar_west.attrs['long_name'] = '2D v-momentum east boundary condition'
wbry_ds.vbar_west.attrs['units'] = 'meter second-1'
wbry_ds.vbar_west.attrs['field'] = 'vbar-west, scalar, series'

wbry_ds.vbar_north.attrs['_FillValue'] = -30000
wbry_ds.vbar_north.attrs['long_name'] = '2D v-momentum east boundary condition'
wbry_ds.vbar_north.attrs['units'] = 'meter second-1'
wbry_ds.vbar_north.attrs['field'] = 'vbar-north, scalar, series'

wbry_ds.vbar_south.attrs['_FillValue'] = -30000
wbry_ds.vbar_south.attrs['long_name'] = '2D v-momentum east boundary condition'
wbry_ds.vbar_south.attrs['units'] = 'meter second-1'
wbry_ds.vbar_south.attrs['field'] = 'vbar-south, scalar, series'


# In[34]:


write_bry_file


# In[35]:


# Write dataset to boundary conditions file

wbry_ds.to_netcdf(write_bry_file, mode='a', format='NETCDF4', engine='netcdf4')


# ## Write variables to NetCDF initial conditions file

# In[36]:


# Read in grid file, write initial conditions to file

rootdir = '/global/cfs/cdirs/m4304/kehinson/coupling/oneway_offline/BayofBengal/'
write_ini_file = rootdir + 'bayofbengal_ini_v2_remapped_20260316.nc'
wini_ds = xr.open_dataset(nugrdpath)

shutil.copy(grdfile, write_ini_file)


# In[37]:


ini_time = np.array([float(his_ds.ocean_time.values[0])])
print(ini_time)


# In[38]:


# Write variables to xarray DataArrays

otstart = ini_time[0]
xr_time = xr.DataArray(otstart, coords=[ini_time], dims=['ocean_time'])

tstart = temp_ini.isel(ocean_time=[0])
xr_temp = xr.DataArray(tstart, coords=[ini_time, wini_ds.s_rho, wini_ds.eta_rho, wini_ds.xi_rho],
             dims=['ocean_time', 's_rho', 'eta_rho', 'xi_rho'])

sstart = salt_ini.isel(ocean_time=[0])
xr_salt = xr.DataArray(sstart, coords=[ini_time, wini_ds.s_rho, wini_ds.eta_rho, wini_ds.xi_rho],
             dims=['ocean_time', 's_rho', 'eta_rho', 'xi_rho'])

ustart = u_ini.isel(ocean_time=[0])
xr_u = xr.DataArray(ustart, coords=[ini_time, wini_ds.s_rho, wini_ds.eta_u, wini_ds.xi_u],
             dims=['ocean_time', 's_rho', 'eta_u', 'xi_u'])

vstart = v_ini.isel(ocean_time=[0])
xr_v = xr.DataArray(vstart, coords=[ini_time, wini_ds.s_rho, wini_ds.eta_v, wini_ds.xi_v],
             dims=['ocean_time', 's_rho', 'eta_v', 'xi_v'])

ubstart = ubar_ini[[0], :, :]
xr_ubar = xr.DataArray(ubstart, coords=[ini_time, wini_ds.eta_u, wini_ds.xi_u],
             dims=['ocean_time', 'eta_u', 'xi_u'])

vbstart = vbar_ini[[0], :, :]
xr_vbar = xr.DataArray(vbstart, coords=[ini_time, wini_ds.eta_v, wini_ds.xi_v],
             dims=['ocean_time', 'eta_v', 'xi_v'])

zstart = zeta_ini.isel(ocean_time=[0])
xr_zeta = xr.DataArray(zstart, coords=[ini_time, wini_ds.eta_rho, wini_ds.xi_rho],
                       dims=['ocean_time', 'eta_rho', 'xi_rho'])


# In[39]:


# Add datasets to imported write dataset

wini_ds['temp'] = xr_temp
wini_ds['salt'] = xr_salt
wini_ds['u'] = xr_u
wini_ds['v'] = xr_v
wini_ds['ubar'] = xr_ubar
wini_ds['vbar'] = xr_vbar
wini_ds['zeta'] = xr_zeta
wini_ds['ocean_time'] = xr_time


# In[40]:


# Assign attributes to new variables in dataset

wini_ds.ocean_time.attrs['long_name'] = 'time since initialization, 2020-01-01 00:00:00'
wini_ds.ocean_time.attrs['units'] = 'days'
wini_ds.ocean_time.attrs['field'] = 'ocean_time, scalar, series'

wini_ds.temp.attrs['_FillValue'] = -30000
wini_ds.temp.attrs['long_name'] = 'potential temperature'
wini_ds.temp.attrs['units'] = 'degrees Celsius'
wini_ds.temp.attrs['field'] = 'temperature, scalar, series'

wini_ds.salt.attrs['_FillValue'] = -30000
wini_ds.salt.attrs['long_name'] = 'salinity'
wini_ds.salt.attrs['units'] = 'PSU'
wini_ds.salt.attrs['field'] = 'salinity, scalar, series'

wini_ds.zeta.attrs['_FillValue'] = -30000
wini_ds.zeta.attrs['long_name'] = 'free-surface'
wini_ds.zeta.attrs['units'] = 'meter'
wini_ds.zeta.attrs['field'] = 'free-surface, scalar, series'

wini_ds.u.attrs['_FillValue'] = -30000
wini_ds.u.attrs['long_name'] = '3D u-momentum component'
wini_ds.u.attrs['units'] = 'meter second-1'
wini_ds.u.attrs['field'] = 'u-velocity, scalar, series'

wini_ds.v.attrs['_FillValue'] = -30000
wini_ds.v.attrs['long_name'] = '3D v-momentum component'
wini_ds.v.attrs['units'] = 'meter second-1'
wini_ds.v.attrs['field'] = 'v-velocity, scalar, series'

wini_ds.ubar.attrs['_FillValue'] = -30000
wini_ds.ubar.attrs['long_name'] = '2D u-momentum component'
wini_ds.ubar.attrs['units'] = 'meter second-1'
wini_ds.ubar.attrs['field'] = 'ubar-velocity, scalar, series'

wini_ds.vbar.attrs['_FillValue'] = -30000
wini_ds.vbar.attrs['long_name'] = '2D v-momentum component'
wini_ds.vbar.attrs['units'] = 'meter second-1'
wini_ds.vbar.attrs['field'] = 'vbar-velocity, scalar, series'


# In[41]:


# Rename data arrays
wini_ds.ocean_time.rename('ocean_time')
wini_ds.temp.rename('temp')
wini_ds.salt.rename('salt')
wini_ds.zeta.rename('zeta')
wini_ds.u.rename('u')
wini_ds.v.rename('v')
wini_ds.ubar.rename('ubar')
wini_ds.vbar.rename('vbar')


# In[42]:


# Write NetCDF file

wini_ds.to_netcdf(write_ini_file, mode='a', format='NETCDF4', engine='netcdf4')


# ## Create climatology files from initial conditions

# In[43]:


# Copy grid file for climatology files
rootdir = '/global/cfs/cdirs/m4304/kehinson/coupling/oneway_offline/BayofBengal/'
write_clm_file = rootdir + 'bayofbengal_clm_v2_remapped_20260316.nc'

wclm_ds = xr.open_dataset(nugrdpath)
shutil.copy(grdfile, write_clm_file)


# In[44]:


# Write variables to xarray DataArrays

xr_time = xr.DataArray(ocean_time, coords=[ocean_time], dims=['ocean_time'])

xr_temp = xr.DataArray(temp_ini, coords=[ocean_time, wclm_ds.s_rho, wclm_ds.eta_rho, wclm_ds.xi_rho],
             dims=['ocean_time', 's_rho', 'eta_rho', 'xi_rho'])

xr_salt = xr.DataArray(salt_ini, coords=[ocean_time, wclm_ds.s_rho, wclm_ds.eta_rho, wclm_ds.xi_rho],
             dims=['ocean_time', 's_rho', 'eta_rho', 'xi_rho'])

xr_u = xr.DataArray(u_ini, coords=[ocean_time, wclm_ds.s_rho, wclm_ds.eta_u, wclm_ds.xi_u],
             dims=['ocean_time', 's_rho', 'eta_u', 'xi_u'])

xr_v = xr.DataArray(v_ini, coords=[ocean_time, wclm_ds.s_rho, wclm_ds.eta_v, wclm_ds.xi_v],
             dims=['ocean_time', 's_rho', 'eta_v', 'xi_v'])

xr_ubar = xr.DataArray(ubar_ini, coords=[ocean_time, wclm_ds.eta_u, wclm_ds.xi_u],
             dims=['ocean_time', 'eta_u', 'xi_u'])

xr_vbar = xr.DataArray(vbar_ini, coords=[ocean_time, wclm_ds.eta_v, wclm_ds.xi_v],
             dims=['ocean_time', 'eta_v', 'xi_v'])

xr_zeta = xr.DataArray(zeta_ini, coords=[ocean_time, wclm_ds.eta_rho, wclm_ds.xi_rho],
                       dims=['ocean_time', 'eta_rho', 'xi_rho'])


# In[45]:


# Add datasets to imported write dataset

wclm_ds['temp'] = xr_temp
wclm_ds['salt'] = xr_salt
wclm_ds['u'] = xr_u
wclm_ds['v'] = xr_v
wclm_ds['ubar'] = xr_ubar
wclm_ds['vbar'] = xr_vbar
wclm_ds['zeta'] = xr_zeta
wclm_ds['ocean_time'] = xr_time


# In[46]:


# Assign attributes to new variables in dataset

wclm_ds.ocean_time.attrs['long_name'] = 'time since initialization, 2020-01-01 00:00:00'
wclm_ds.ocean_time.attrs['units'] = 'days'
wclm_ds.ocean_time.attrs['field'] = 'ocean_time, scalar, series'

wclm_ds.temp.attrs['_FillValue'] = -30000
wclm_ds.temp.attrs['long_name'] = 'potential temperature'
wclm_ds.temp.attrs['units'] = 'degrees Celsius'
wclm_ds.temp.attrs['field'] = 'temperature, scalar, series'

wclm_ds.salt.attrs['_FillValue'] = -30000
wclm_ds.salt.attrs['long_name'] = 'salinity'
wclm_ds.salt.attrs['units'] = 'PSU'
wclm_ds.salt.attrs['field'] = 'salinity, scalar, series'

wclm_ds.zeta.attrs['_FillValue'] = -30000
wclm_ds.zeta.attrs['long_name'] = 'free-surface'
wclm_ds.zeta.attrs['units'] = 'meter'
wclm_ds.zeta.attrs['field'] = 'free-surface, scalar, series'

wclm_ds.u.attrs['_FillValue'] = -30000
wclm_ds.u.attrs['long_name'] = '3D u-momentum component'
wclm_ds.u.attrs['units'] = 'meter second-1'
wclm_ds.u.attrs['field'] = 'u-velocity, scalar, series'

wclm_ds.v.attrs['_FillValue'] = -30000
wclm_ds.v.attrs['long_name'] = '3D v-momentum component'
wclm_ds.v.attrs['units'] = 'meter second-1'
wclm_ds.v.attrs['field'] = 'v-velocity, scalar, series'

wclm_ds.ubar.attrs['_FillValue'] = -30000
wclm_ds.ubar.attrs['long_name'] = '2D u-momentum component'
wclm_ds.ubar.attrs['units'] = 'meter second-1'
wclm_ds.ubar.attrs['field'] = 'ubar-velocity, scalar, series'

wclm_ds.vbar.attrs['_FillValue'] = -30000
wclm_ds.vbar.attrs['long_name'] = '2D v-momentum component'
wclm_ds.vbar.attrs['units'] = 'meter second-1'
wclm_ds.vbar.attrs['field'] = 'vbar-velocity, scalar, series'


# In[47]:


# Rename data arrays
wclm_ds.ocean_time.rename('ocean_time')
wclm_ds.temp.rename('temp')
wclm_ds.salt.rename('salt')
wclm_ds.zeta.rename('zeta')
wclm_ds.u.rename('u')
wclm_ds.v.rename('v')
wclm_ds.ubar.rename('ubar')
wclm_ds.vbar.rename('vbar')


# In[ ]:


# Write NetCDF file

wclm_ds.to_netcdf(write_clm_file, mode='a', format='NETCDF4', engine='netcdf4')


# # End of Code
