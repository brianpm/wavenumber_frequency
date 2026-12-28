"""Checks for regional spectra in spacetime_power (regional, lon_taper) and odd longitude counts.

Synthetic daily fields with one zonally propagating wave of known global wavenumber and
period. Each check prints one ``PASS/FAIL`` line; exit status is nonzero if any fail.
"""
import logging
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the modules are in the repo root
from wavenumber_frequency_functions import spacetime_power, split_hann_taper

logging.disable(logging.CRITICAL)

NT, PERIOD = 1095, 8.0  # days; 1/8 cpd is an exact bin of the 96-day segments
KW = dict(segsize=96, noverlap=60, spd=1, lataggreg="mean")
FAIL = 0


def report(name, ok, metric):
    global FAIL
    FAIL += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {metric}")


def wave(k, direction, lon):
    """(time, lat, lon) field: global wavenumber k moving east (+1) or west (-1), plus weak noise."""
    t = np.arange(NT)[:, None, None]
    lat = np.array([-2.5, 0.0, 2.5])
    x = np.cos(k * np.radians(lon)[None, None, :] - direction * 2 * np.pi * t / PERIOD)
    x = x * np.ones((1, lat.size, 1)) + 0.05 * np.random.default_rng(0).standard_normal((NT, lat.size, lon.size))
    return xr.DataArray(x, dims=("time", "lat", "lon"), coords={"time": np.arange(NT), "lat": lat, "lon": lon})


def peak(p):
    """(wavenumber, frequency) of maximum power at positive frequency."""
    p = p.where(p.frequency > 0, drop=True)
    i = p.argmax(dim=("wavenumber", "frequency"))
    return float(p.wavenumber[i["wavenumber"]]), float(p.frequency[i["frequency"]])


GLOBAL = np.arange(0, 360, 2.5)        # 144 points
WINDOW = np.arange(0, 120, 2.5)        # 48 points, 120 degrees

# 1. Global data: unchanged by regional=True (conversion factor is 1)
for d, name in ((+1, "east"), (-1, "west")):
    x = wave(6, d, GLOBAL)
    a, b = spacetime_power(x, **KW), spacetime_power(x, regional=True, **KW)
    ok = peak(a) == (d * 6.0, 0.125) and a.identical(b)
    report(f"global_{name}", ok, f"peak={peak(a)}, regional=True identical={a.identical(b)}")

# 2. 120-degree window, global wavenumber 5 (1.67 cycles in the window): the default counts
#    cycles per domain; regional=True reports integer planetary wavenumber.
for d, name in ((+1, "east"), (-1, "west")):
    x = wave(5, d, WINDOW)
    local = spacetime_power(x, **KW)
    glob = spacetime_power(x, regional=True, lon_taper=1.0, **KW)
    ok = (peak(local) == (d * 2.0, 0.125) and peak(glob) == (d * 5.0, 0.125)
          and glob.wavenumber.values.tolist() == list(range(-72, 73)))
    report(f"regional_{name}", ok, f"default peak={peak(local)}, regional peak={peak(glob)}")

# 3. regional=True is the spectrum of the global field multiplied by a window that is zero
#    outside the domain (Dias et al. 2013), and every third wavenumber of it is the
#    cycles-per-domain spectrum of the tapered window, scaled by (48/144)**2.
full = wave(5, +1, GLOBAL)
sector = dict(lon=slice(60, 179.9))
hann = xr.DataArray(np.hanning(48), dims="lon", coords={"lon": full.lon.sel(**sector)})
regional = spacetime_power(full.sel(**sector), regional=True, lon_taper=1.0, **KW)
windowed_global = spacetime_power(full * hann.reindex(lon=full.lon, fill_value=0.0), **KW)
per_domain = spacetime_power(full.sel(**sector) * hann, **KW)
err1 = float(abs(regional - windowed_global).max() / windowed_global.max())
ratio = regional.sel(wavenumber=per_domain.wavenumber.values * 3).values / per_domain.values
err2 = float(abs(ratio / (48 / 144) ** 2 - 1).max())
report("regional_equals_windowed_global", err1 < 1e-12 and err2 < 1e-9,
       f"vs windowed global field: {err1:.1e}; vs cycles-per-domain spectrum: {err2:.1e}")

# 4. The zonal taper cuts the leakage into the opposite propagation direction.
x = wave(5, +1, WINDOW)
share = {}
for label, frac in (("none", None), ("hann", 1.0)):
    row = spacetime_power(x, regional=True, lon_taper=frac, **KW).sel(frequency=0.125)
    share[label] = float(row.where(row.wavenumber < 0).sum() / row.sum())
report("lon_taper_leakage", share["hann"] < 0.1 * share["none"],
       f"westward share of power at 1/8 cpd: no taper {share['none']:.4f}, Hann {share['hann']:.4f}")

# 5. Odd number of longitudes (no Nyquist wavenumber)
for d, name in ((+1, "east"), (-1, "west")):
    p = spacetime_power(wave(6, d, np.arange(143) * 360 / 143), **KW)
    ok = peak(p) == (d * 6.0, 0.125) and p.wavenumber.values.tolist() == list(range(-71, 72))
    report(f"odd_nlon_{name}", ok, f"peak={peak(p)}, wavenumbers {int(p.wavenumber[0])}..{int(p.wavenumber[-1])}")

# 6. regional=True refuses unevenly spaced longitudes
try:
    spacetime_power(wave(6, +1, np.r_[WINDOW[:-1], 130.0]), regional=True, **KW)
    raised = False
except ValueError:
    raised = True
report("regional_uneven_lon", raised, "uneven longitudes raise ValueError")

# 7. time_taper: 1.0 is a full Hann window; the default is unchanged; Dias & Kiladis (2014)
#    settings (44-day segments overlapping by 10 days, Hann in time and longitude) run.
x = wave(6, +1, WINDOW)
dk = spacetime_power(x, segsize=44, noverlap=10, spd=1, lataggreg="mean", regional=True, lon_taper=1.0, time_taper=1.0)
ok = (np.allclose(split_hann_taper(44, 1.0), np.hanning(44))
      and spacetime_power(x, **KW).identical(spacetime_power(x, time_taper=0.1, **KW))
      and peak(dk)[0] == 6.0 and abs(peak(dk)[1] - 0.125) <= 0.5 / 44)
report("time_taper", ok, f"Hann/Hann 44-day spectrum peak={peak(dk)}")

print(f"\n=== {'all passed' if FAIL == 0 else f'{FAIL} failed'} ===")
sys.exit(FAIL != 0)
