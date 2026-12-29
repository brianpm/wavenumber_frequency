"""Checks of input handling and indexing in wavenumber_frequency_functions.

Dimension order, latitude selection, missing values, odd segment lengths, tapers,
the zero-frequency row in the smoothing functions, and the order of the dispersion curves.

Each check prints one ``PASS/FAIL`` line; exit status is nonzero if any fail.
"""
import logging
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the modules are in the repo root

root_level = logging.getLogger().level
import wavenumber_frequency_functions as wf

FAIL = 0


def report(name, ok, metric=""):
    global FAIL
    FAIL += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {metric}")


def raises(fn, text):
    """True if fn() raises a ValueError whose message contains text."""
    try:
        fn()
    except ValueError as err:
        return text in str(err)
    return False


report("import_leaves_root_logger_alone",
       logging.getLogger().level == root_level and not logging.getLogger().handlers)

rng = np.random.default_rng(0)
NT, NLON = 400, 72
LATS = np.arange(-15, 16, 2.5)
data = xr.DataArray(rng.standard_normal((NT, LATS.size, NLON)), dims=("time", "lat", "lon"),
                    coords={"time": np.arange(NT), "lat": LATS, "lon": np.arange(NLON) * 360 / NLON})
ref = wf.spacetime_power(data)
report("output_is_float", ref.dtype == np.float64, str(ref.dtype))

# --- dimension order and latitude handling
for order in (("time", "lon", "lat"), ("lat", "lon", "time")):
    report(f"dim_order_{'_'.join(order)}", np.allclose(wf.spacetime_power(data.transpose(*order)), ref))
moved = wf.rmvAnnualCycle(data.transpose("lat", "time", "lon"), 1, 1 / 96).transpose(*data.dims)
report("rmvAnnualCycle_time_not_first", np.allclose(moved, wf.rmvAnnualCycle(data, 1, 1 / 96)))

inner = wf.spacetime_power(data.sel(lat=slice(-10, 10)))
north_to_south = data.isel(lat=slice(None, None, -1))
report("latitude_bounds_north_to_south",
       np.allclose(wf.spacetime_power(north_to_south, latitude_bounds=(-10, 10)), inner))
report("latitude_bounds_list", np.allclose(wf.spacetime_power(data, latitude_bounds=[-10, 10]), inner))
report("latitude_bounds_empty_raises",
       raises(lambda: wf.spacetime_power(data, latitude_bounds=(40, 50)), "No latitudes"))
one = wf.spacetime_power(data.sel(lat=[0.0]))
report("single_latitude", one.dims == ("wavenumber", "frequency"), str(one.dims))

# --- missing values
holed = data.copy()
holed[5, 2, 3] = np.nan
report("missing_values_raise", raises(lambda: wf.spacetime_power(holed), "missing values"))

# --- too little data for one segment, or segments that do not advance
report("short_data_raises", raises(lambda: wf.spacetime_power(data.isel(time=slice(0, 90))), "fewer than one segment"))
report("no_stride_raises", raises(lambda: wf.spacetime_power(data, segsize=96, noverlap=96), "stride"))

# --- resolveWavesHayashi (complex fft in, power out) agrees with spacetime_power
seg = data.isel(time=slice(0, 96)).transpose("lat", "lon", "time")
zfft = xr.DataArray(np.fft.fft2(seg.values, axes=(1, 2)) / (NLON * 96), dims=("lat", "wavenumber", "frequency"),
                    coords={"lat": LATS, "wavenumber": np.fft.fftfreq(NLON, 1 / NLON), "frequency": np.fft.fftfreq(96, 1)})
hay = wf.resolveWavesHayashi(zfft, 96, 1)
k3 = np.cos(3 * np.deg2rad(data.lon.values)[None, :, None] - 2 * np.pi * 5 / 96 * np.arange(96)[None, None, :]) * np.ones((LATS.size, 1, 1))
zk3 = zfft.copy(data=np.fft.fft2(k3, axes=(1, 2)) / (NLON * 96))
pk = wf.resolveWavesHayashi(zk3, 96, 1).isel(lat=0)
pk = pk.where(pk == pk.max(), drop=True)
report("resolveWavesHayashi_direction", hay.dtype == np.float64 and hay.shape == (LATS.size, NLON + 1, 97)
       and sorted(zip(pk.wavenumber.values.tolist(), np.round(pk.frequency.values, 4).tolist())) == [(-3, -0.0521), (3, 0.0521)],
       f"eastward k=3 wave peaks at (k, f) = {sorted(zip(pk.wavenumber.values.tolist(), np.round(pk.frequency.values, 4).tolist()))}")

# --- the whole-record detrend only matters for the low-frequency filter
report("linear_trend_removed", np.allclose(wf.spacetime_power(data + 0.01 * data.time), ref))

# --- odd number of samples per segment: a wave of 5 cycles per 95-day segment, eastward at k=3
t = np.arange(NT)[:, None, None]
lon = np.deg2rad(data.lon.values)[None, None, :]
wave = data.copy(data=np.cos(3 * lon - 2 * np.pi * 5 / 95 * t) * np.ones((1, LATS.size, 1)))
odd = wf.spacetime_power(wave, segsize=95, noverlap=60)
pos = odd.sel(frequency=slice(1e-9, None))
peak = pos.where(pos == pos.max(), drop=True)
ok = (odd.sizes["frequency"] == 95 and int(peak.wavenumber[0]) == 3
      and np.isclose(float(peak.frequency[0]), 5 / 95)
      and np.allclose(odd.values, odd.values[::-1, ::-1]))
report("odd_segment_length", ok,
       f"{odd.sizes['frequency']} frequencies, peak k={int(peak.wavenumber[0])}, f={float(peak.frequency[0]):.4f}")

# --- normalization: with odd sizes (no repeated Nyquist values) the power sums to the
#     mean square of the detrended, tapered segments, summed over latitude (Parseval)
from scipy.signal import detrend
odd_field = data.isel(lon=slice(0, 71), time=slice(0, 385))
total = float(wf.spacetime_power(odd_field, segsize=95, noverlap=60, time_taper=0.3).sum())
taper = wf.split_hann_taper(95, 0.3)[:, None, None]
segments = [detrend(odd_field.values[i:i + 95], axis=0) * taper for i in range(0, 385 - 95 + 1, 35)]
expect = float(np.mean([(seg ** 2).mean(axis=(0, 2)).sum() for seg in segments]))
report("power_sums_to_mean_square", np.isclose(total, expect, rtol=1e-10), f"{total:.6f} vs {expect:.6f} from {len(segments)} segments")

# --- tapers
ok = all(np.allclose(wf.split_hann_taper(n, f), wf.split_hann_taper(n, f)[::-1])
         for n in (95, 96) for f in (0.0, 0.02, 0.1, 0.5, 1.0))
report("taper_symmetric", ok)
report("taper_zero_is_no_taper", np.array_equal(wf.split_hann_taper(96, 0.0), np.ones(96)))
report("taper_full_is_hann", np.allclose(wf.split_hann_taper(96, 1.0), np.hanning(96))
       and np.allclose(wf.split_hann_taper(95, 1.0), np.hanning(95)))
report("time_taper_zero_runs", wf.spacetime_power(data, time_taper=0).shape == ref.shape)

# --- smoothing: only the zero-frequency row is left alone, wherever it is
positive = ref.sel(frequency=slice(0, None))
smooth = wf.smooth_wavefreq(positive, nsmooth=5, freq_name="frequency")
same = [float(f) for f in positive.frequency.values
        if np.allclose(smooth.sel(frequency=f), positive.sel(frequency=f))]
report("smooth_positive_frequencies", same == [0.0], f"unsmoothed rows at frequency {same}")
no_zero = ref.sel(frequency=slice(0.05, None))
smooth = wf.smooth_wavefreq(no_zero, nsmooth=5, freq_name="frequency")
report("smooth_without_zero_frequency", not np.isclose(smooth, no_zero).all(axis=0).any())
report("smooth_nsmooth_counts_passes",
       np.array_equal(wf.smooth_wavefreq(ref, nsmooth=0, freq_name="frequency"), ref, equal_nan=True))

# --- frequency-dependent smoothing
cut = ref.sel(frequency=slice(-0.4, 0.4))  # no frequency falls in the last default band
report("freq_dependent_empty_band",
       wf.smooth_wavefreq_frequency_dependent(cut, freq_name="frequency").shape == cut.shape)
# 6-hourly spectrum: the Nyquist row (2 cpd) is on the last band boundary and belongs to that band
spec = xr.DataArray(rng.random((73, 385)), dims=("wavenumber", "frequency"),
                    coords={"wavenumber": np.arange(-36, 37), "frequency": np.linspace(-2, 2, 385)})
passes = {n: wf.smooth_wavefreq_frequency_dependent(spec, freq_name="frequency", nsmooth_bands=[n, n, n])
          for n in (1, 3)}
mixed = wf.smooth_wavefreq_frequency_dependent(spec, freq_name="frequency", nsmooth_bands=[3, 2, 1])
report("freq_dependent_nyquist_in_last_band",
       np.allclose(mixed.isel(frequency=-1), passes[1].isel(frequency=-1))
       and not np.allclose(mixed.isel(frequency=-1), passes[3].isel(frequency=-1)))

# --- dispersion curves follow the order of Ahe; index 4 is the Kelvin wave, frequency = k c
depths = [50, 25, 12]
freq, wavenum = wf.genDispersionCurves(Ahe=depths)
k = wavenum[4, :, 0] / wf.radius  # [rad/m] at the equator
found = (freq[4, :, 0] * 2 * np.pi / 86400 / k) ** 2 / wf.g
report("dispersion_depth_order", np.allclose(found, depths), f"Kelvin equivalent depths {np.round(found, 2)}")
report("dispersion_no_solution_is_nan", np.isnan(freq).any() and not (freq == 1e20).any())

# --- genDispersionCurves agrees with the separately coded dispersion functions
swk = wavenum[0, 0]  # the same 50 wavenumbers for every wave and depth
ok = all(np.allclose(freq[i, j], fn(0, swk, he), equal_nan=True)
         for j, he in enumerate(depths)
         for i, fn in ((3, wf.eq_rossby_wave_dispersion), (4, wf.kelvin_wave_dispersion)))
west = swk < 0  # the MRG wave is index 0, and only westward
ok = ok and all(np.allclose(freq[0, j, west], wf.mrg_wave_dispersion(0, swk[west], he)) for j, he in enumerate(depths))
report("dispersion_curves_agree", ok)

# --- wave masks: symmetric about the origin, with a choice of propagation direction
wn = xr.DataArray(np.arange(-36, 37), dims="wavenumber", coords={"wavenumber": np.arange(-36, 37)})
fr = xr.DataArray(np.linspace(-0.5, 0.5, 97), dims="frequency", coords={"frequency": np.linspace(-0.5, 0.5, 97)})
eastward = (wn * fr > 0).values  # (k, f) and (-k, -f) are the same eastward wave
for name, fn, natural in (("kelvin", wf.kelvin_wave_mask, "eastward"), ("er", wf.equatorial_rossby_wave_mask, "westward"),
                          ("mrg", wf.mrg_wave_mask, "westward")):
    m = {d: fn(wn, fr, direction=d).values.astype(bool) for d in ("eastward", "westward", "both")}
    ok = (np.array_equal(fn(wn, fr).values.astype(bool), m[natural]) and m[natural].any()
          and not (m["eastward"] & ~eastward).any() and not (m["westward"] & eastward).any()
          and np.array_equal(m["westward"], m["eastward"][::-1])  # mirror image in wavenumber
          and np.array_equal(m["both"], m["eastward"] | m["westward"])
          and all(np.array_equal(v, v[::-1, ::-1]) for v in m.values()))
    report(f"mask_direction_{name}", ok, f"default {natural}, {int(m[natural].sum())} points")
report("mask_bad_direction_raises", raises(lambda: wf.kelvin_wave_mask(wn, fr, direction="up"), "direction"))

# --- parametric backgrounds do not depend on the order of the dimensions
positive_spec = spec + 1 / (0.05 + np.abs(spec.frequency))
for method in ("polynomial", "rednoise", "hybrid"):
    a = wf.estimate_background_parametric(positive_spec, method=method, freq_name="frequency")
    b = wf.estimate_background_parametric(positive_spec.T, method=method, freq_name="frequency")
    report(f"background_{method}_dim_order", b.dims == positive_spec.T.dims and np.allclose(a, b.T, equal_nan=True, rtol=1e-9)
           and bool(a.sel(frequency=0).isnull().all()) and int(a.isnull().sum()) == a.sizes["wavenumber"])
try:
    wf.smooth_wavefreq(positive_spec.values, freq_ax=1)
    ok = False
except TypeError:
    ok = True
report("smoothing_needs_dataarray", ok)

sys.exit(FAIL != 0)
