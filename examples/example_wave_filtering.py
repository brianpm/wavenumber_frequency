"""Wave-filter the bundled twice-daily OLR, in the spirit of Wheeler & Kiladis (1999) Fig. 7.

Two ways to use wave_filtering.py:
  1. filter_wave(): one call; averages over latitude and applies a wavenumber-period box.
  2. The building blocks, to keep latitude and use a dispersion-curve mask.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import xarray as xr

import wave_filtering as wf

HERE = Path(__file__).resolve().parent
SPD = 2  # samples per day
# The time coordinate must be numeric (here: days), so do not decode it.
olr = xr.open_dataset(HERE.parent / "data" / "OLR.12hr_2yrs.wheeler.nc", decode_times=False)["olr"]

# 1. Kelvin band of the 10S-10N mean -> (time, lon)
kelvin = wf.filter_wave(olr, "kelvin", spd=SPD, lat_bounds=(-10, 10))

# 2. Kelvin waves at every latitude, bounded by the 8-90 m dispersion curves -> (time, lat, lon)
x = olr.sel(lat=slice(-30, 30)).transpose("time", "lat", "lon")
padded, ntime = wf.prepare_for_filter(x, pad_zeros=700)  # remove the time mean, zero-pad in time
z = wf.fft_spacetime(padded, spd=SPD)                     # complex spectrum (frequency, lat, wavenumber)
mask = wf.build_dispersion_mask(z.wavenumber, z.frequency, "kelvin")
kelvin_3d = wf.trim_padding(wf.apply_mask_ifft(z, mask), ntime, x.time, x.lon)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
first = kelvin.isel(time=slice(0, 120 * SPD))
m1 = ax1.pcolormesh(first.lon, first.time - first.time[0], first, cmap="RdBu_r", vmin=-30, vmax=30)
ax1.set(title="Kelvin-filtered OLR, 10S-10N mean", xlabel="longitude", ylabel="day")
fig.colorbar(m1, ax=ax1, label="W m$^{-2}$")
std = kelvin_3d.std("time")
m2 = ax2.pcolormesh(std.lon, std.lat, std, cmap="viridis")
ax2.set(title="Std. dev. of Kelvin-filtered OLR at each latitude", xlabel="longitude", ylabel="latitude")
fig.colorbar(m2, ax=ax2, label="W m$^{-2}$")
fig.savefig(HERE / "example_wave_filtering_plot.png", dpi=110)
