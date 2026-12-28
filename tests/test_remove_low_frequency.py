"""Checks that rmvLowFrq removes periods longer than one segment at any sampling rate.

Each check prints one ``PASS/FAIL`` line; exit status is nonzero if any fail.
"""
import logging
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the modules are in the repo root
from wavenumber_frequency_functions import rmvAnnualCycle, spacetime_power

logging.disable(logging.CRITICAL)

NDAYS, SEGDAYS = 960, 96
FAIL = 0


def report(name, ok, metric):
    global FAIL
    FAIL += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {metric}")


def standing(period, spd, nlon=8):
    """(time, lat, lon) field oscillating with the given period in days."""
    t = np.arange(NDAYS * spd) / spd
    x = np.cos(2 * np.pi * t / period)[:, None, None] * np.ones((1, 3, nlon))
    return xr.DataArray(x, dims=("time", "lat", "lon"),
                        coords={"lat": [-2.5, 0.0, 2.5], "lon": np.arange(nlon) * 360 / nlon})


for spd in (1, 2, 4, 8):
    # 1. rmvAnnualCycle with fCrit = 1/96 cpd: periods longer than 96 days go, shorter ones stay
    kept = {p: float(rmvAnnualCycle(standing(p, spd), spd, 1 / SEGDAYS).var()) > 0.25
            for p in (480, 160, 80, 60, 48, 30, 16)}
    report(f"rmvAnnualCycle spd={spd}", kept == {480: False, 160: False, 80: True, 60: True, 48: True, 30: True, 16: True},
           "kept periods (days): " + ", ".join(str(p) for p, k in kept.items() if k))

    # 2. through spacetime_power: a 48-day oscillation survives rmvLowFrq, a 480-day one does not
    kw = dict(segsize=SEGDAYS, noverlap=60, spd=spd, lataggreg="mean")
    with_48 = spacetime_power(standing(48, spd), rmvLowFrq=True, **kw).sel(frequency=1 / 48, method="nearest").sum().item()
    without_48 = spacetime_power(standing(48, spd), **kw).sel(frequency=1 / 48, method="nearest").sum().item()
    slow_removed = spacetime_power(standing(480, spd), rmvLowFrq=True, **kw).sum().item()
    slow_kept = spacetime_power(standing(480, spd), **kw).sum().item()
    report(f"spacetime_power spd={spd}", np.isclose(with_48, without_48, rtol=1e-4) and slow_removed < 1e-3 * slow_kept,
           f"power with/without rmvLowFrq: 48-day = {with_48 / without_48:.6f}, 480-day = {slow_removed / slow_kept:.1e}")

print(f"\n=== {'all passed' if FAIL == 0 else f'{FAIL} failed'} ===")
sys.exit(FAIL != 0)
