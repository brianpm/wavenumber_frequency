"""Correctness checks for wave_filtering.py.

Each check prints one ``PASS/FAIL metric=…`` line. Runs on the bundled
``OLR.12hr_2yrs.wheeler.nc`` test dataset (730 timesteps of 12-hourly OLR, spd=2).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # the modules are in the repo root

from wave_filtering import (
    RIOS_BERRIOS_FILTERS,
    apply_mask_ifft,
    build_box_mask,
    build_dispersion_box_mask,
    build_dispersion_mask,
    dispersion_freq_cpd,
    fft_spacetime,
    filter_wave,
    prepare_for_filter,
    trim_padding,
    wave_variance,
    wave_variance_dispersion,
)

TEST_NC = HERE.parent / "data" / "OLR.12hr_2yrs.wheeler.nc"
SPD = 2.0  # OLR test file is 12-hourly
PAD = 700
CHECKPOINT_DIR = HERE / "output"  # mask-overlay plots; ignored by git

PASS = 0
FAIL = 0


def report(name: str, ok: bool, metric: str) -> None:
    global PASS, FAIL
    tag = "PASS" if ok else "FAIL"
    if ok:
        PASS += 1
    else:
        FAIL += 1
    print(f"[{tag}] {name}: {metric}")


def load_olr_merid(last_n: int | None = None) -> xr.DataArray:
    ds = xr.open_dataset(TEST_NC, decode_times=False)
    da = ds["olr"].sel(lat=slice(-10, 10)).mean("lat")
    if last_n is not None:
        da = da.isel(time=slice(-last_n, None))
    return da


# ─── Check 1: round-trip identity ────────────────────────────────────────────
def check_round_trip():
    da = load_olr_merid()
    padded, n_orig = prepare_for_filter(da, pad_zeros=PAD, detrend=False, remove_mean=True)
    z = fft_spacetime(padded, spd=SPD)
    # mask all-ones → ifft(fft(x)) == x
    mask = xr.DataArray(
        np.ones((z.sizes["frequency"], z.sizes["wavenumber"])),
        dims=("frequency", "wavenumber"),
        coords={"frequency": z.frequency, "wavenumber": z.wavenumber},
    )
    recovered = apply_mask_ifft(z, mask)
    rel = float(np.max(np.abs(recovered.values - padded.values))
                / max(np.ptp(padded.values), 1e-30))
    report("round_trip_identity", rel < 1e-10, f"max_rel_err={rel:.2e}")


# ─── Check 2: Parseval on the padded filtered field ──────────────────────────
def check_parseval():
    da = load_olr_merid()
    padded, n_orig = prepare_for_filter(da, pad_zeros=PAD, remove_mean=True)
    z = fft_spacetime(padded, spd=SPD)
    nt_pad = z.sizes["frequency"]
    nx = z.sizes["wavenumber"]

    worst = 0.0
    for wt, spec in RIOS_BERRIOS_FILTERS.items():
        m = build_box_mask(z.wavenumber, z.frequency, **spec)
        y = apply_mask_ifft(z, m)
        energy_space = float(np.sum(y.values ** 2))
        spec_sq = np.abs(z.values * m.values) ** 2
        energy_spec = float(spec_sq.sum() / (nt_pad * nx))
        rel = abs(energy_space - energy_spec) / max(energy_space, 1e-30)
        worst = max(worst, rel)
    report("parseval_consistency", worst < 1e-8, f"max_rel_err={worst:.2e}")


# ─── Check 3: linearity ──────────────────────────────────────────────────────
def check_linearity():
    da = load_olr_merid()
    # Build two independent fields of the same shape.
    rng = np.random.default_rng(0)
    a = da.copy(deep=True)
    b = da.copy(deep=True)
    b.values = rng.standard_normal(b.shape) * float(a.std())

    worst = 0.0
    for wt in RIOS_BERRIOS_FILTERS:
        fa = filter_wave(a, wt, spd=SPD, pad_zeros=PAD)
        fb = filter_wave(b, wt, spd=SPD, pad_zeros=PAD)
        fab = filter_wave(a + b, wt, spd=SPD, pad_zeros=PAD)
        diff = float(np.max(np.abs(fab.values - (fa.values + fb.values))))
        ref = float(np.ptp(fab.values))
        rel = diff / max(ref, 1e-30)
        worst = max(worst, rel)
    report("linearity", worst < 1e-10, f"max_rel_err={worst:.2e}")


# ─── Check 4: mask-all identity (mask=1 except the single DC mode) ───────────
def check_mask_all():
    da = load_olr_merid()
    padded, n_orig = prepare_for_filter(da, pad_zeros=PAD, remove_mean=True)
    z = fft_spacetime(padded, spd=SPD)
    nf = z.sizes["frequency"]
    nk = z.sizes["wavenumber"]
    mask_vals = np.ones((nf, nk))
    # Zero ONLY the single DC mode (f=0 AND k=0), not the whole f=0 row or k=0 column.
    # Removing k=0 would drop the zonal-mean time series (nonzero even after mean-removal).
    f_arr = z.frequency.values
    k_arr = z.wavenumber.values
    i_f0 = int(np.where(f_arr == 0)[0][0])
    i_k0 = int(np.where(k_arr == 0)[0][0])
    mask_vals[i_f0, i_k0] = 0.0
    mask = xr.DataArray(mask_vals, dims=("frequency", "wavenumber"),
                        coords={"frequency": f_arr, "wavenumber": k_arr})
    y = apply_mask_ifft(z, mask)
    diff = float(np.max(np.abs(y.values - padded.values)))
    rel = diff / max(np.ptp(padded.values), 1e-30)
    report("mask_all_identity", rel < 1e-10, f"max_rel_err={rel:.2e}")


# ─── Check 5: subset/energy-containment bounds ───────────────────────────────
def check_band_bounds():
    """Each wave band's variance must be ≤ union variance ≤ total variance.

    Note: the Rios-Berrios advective and WIG boxes overlap in (westward, k=4-14,
    T=2.5-4.5), so sum(var_wt) > var_union in general. The invariant that
    definitely holds is the subset property: each mask ⊂ union, so each filtered
    field has variance ≤ the union-filtered variance, which in turn ≤ total.
    """
    da = load_olr_merid()
    padded, n_orig = prepare_for_filter(da, pad_zeros=PAD, remove_mean=True)
    z = fft_spacetime(padded, spd=SPD)

    masks = {wt: build_box_mask(z.wavenumber, z.frequency, **spec)
             for wt, spec in RIOS_BERRIOS_FILTERS.items()}
    overlap = sum(m.values for m in masks.values())

    vars_ = {}
    for wt, m in masks.items():
        y = apply_mask_ifft(z, m)
        y_trim = trim_padding(y, n_orig, reference_time=da.time, reference_lon=da.lon)
        vars_[wt] = float((y_trim ** 2).mean())

    union_mask = xr.DataArray(
        (overlap > 0).astype(float), dims=("frequency", "wavenumber"),
        coords={"frequency": z.frequency, "wavenumber": z.wavenumber},
    )
    y_u = apply_mask_ifft(z, union_mask)
    y_u_trim = trim_padding(y_u, n_orig, reference_time=da.time, reference_lon=da.lon)
    var_union = float((y_u_trim ** 2).mean())
    merid_anom = da - da.mean("time")
    var_total = float((merid_anom ** 2).mean())

    subset_ok = all(v <= var_union * (1 + 1e-10) for v in vars_.values())
    containment_ok = var_union <= var_total * (1 + 1e-10)
    ok = subset_ok and containment_ok
    worst_wt = max(vars_, key=vars_.get)
    report(
        "band_bounds",
        ok,
        f"max_var_wt={vars_[worst_wt]:.3f} ({worst_wt}) "
        f"<= var_union={var_union:.3f} <= var_total={var_total:.3f}",
    )


# ─── Check 6: cross-package against tropical_diagnostics.spacetime.kf_filter ─
def check_cross_package():
    try:
        from tropical_diagnostics.spacetime import kf_filter
    except Exception as e:
        report("cross_package_tropdiag", False, f"import_error={e}")
        return

    # 100-day chunk for speed. pad_zeros=0 so both codes operate on the raw block.
    nday = 100
    ntime = int(nday * SPD)
    da = load_olr_merid(last_n=ntime)

    # Ours — Kelvin with no zero-padding
    k_ours = filter_wave(da, "kelvin", spd=SPD, pad_zeros=0, remove_mean=True)
    v_ours = float((k_ours ** 2).mean())

    # Theirs — same k/period bounds, hMin=hMax=-9999 disables dispersion bounds.
    arr = (da - da.mean("time")).values
    k_theirs_arr = kf_filter(
        arr, obsPerDay=int(SPD),
        tMin=2.5, tMax=20.0, kMin=1, kMax=14,
        hMin=-9999, hMax=-9999, waveName="Kelvin",
    )
    v_theirs = float(np.mean(k_theirs_arr ** 2))

    rel = abs(v_ours - v_theirs) / max(v_theirs, 1e-30)
    # 5% tolerance accounts for kf_filter's rfft2+round-at-boundaries vs our
    # fft2+exact-comparison; the two should agree on interior energy tightly
    # but can disagree on which k/f row lands on the mask edge.
    report("cross_package_tropdiag", rel < 0.05,
           f"ours={v_ours:.3f} theirs={v_theirs:.3f} rel_diff={rel:.2%}")


# ─── Check 7: Kelvin phase-speed sanity ──────────────────────────────────────
def check_kelvin_phase_speed():
    # Use a last-100-day block to mimic the paper setup.
    nday = 100
    ntime = int(nday * SPD)
    da = load_olr_merid(last_n=ntime)
    k_filt = filter_wave(da, "kelvin", spd=SPD, pad_zeros=PAD, remove_mean=True)

    # Lag-longitude cross-correlation of the zonal wave pattern.
    # Take the longitude time series at lon=0 reference, correlate against all
    # longitudes at a +1-step time lag; the longitude of maximum correlation gives
    # the distance the wave travelled in one 12-hourly step.
    arr = k_filt.values  # (time, lon)
    nt, nx = arr.shape
    ref = arr[:-1, 0]
    lags = np.zeros(nx)
    ref_std = ref.std()
    for i in range(nx):
        tgt = arr[1:, i]
        s = ref_std * tgt.std()
        lags[i] = (ref * tgt).mean() / s if s > 0 else 0.0

    best_i = int(np.argmax(lags))
    # Convert degrees-per-12h to m/s at the equator.
    lon = da.lon.values
    dlon_deg = lon[best_i] - lon[0] if best_i <= nx // 2 else (lon[best_i] - lon[0]) - 360.0
    dt_sec = (24 * 3600) / SPD  # 12 h = 43200 s
    R_eq = 6.371e6
    c = (dlon_deg * np.pi / 180.0) * R_eq / dt_sec
    ok = 5.0 <= c <= 35.0
    report("kelvin_phase_speed", ok, f"c={c:.1f} m/s (expect ~10-20)")


# ─── Check 8: mask-overlay plot ──────────────────────────────────────────────
def check_mask_overlay_plot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        report("mask_overlay_plot", False, f"matplotlib_import_error={e}")
        return

    da = load_olr_merid()
    padded, _ = prepare_for_filter(da, pad_zeros=PAD, remove_mean=True)
    z = fft_spacetime(padded, spd=SPD)

    # Display on the "plottable" subgrid: positive frequencies, all wavenumbers.
    f = z.frequency.values
    k = z.wavenumber.values
    f_pos = f > 0
    k_sort = np.argsort(k)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    for wt, spec in RIOS_BERRIOS_FILTERS.items():
        m = build_box_mask(z.wavenumber, z.frequency, **spec).values
        m_plot = m[np.ix_(f_pos, k_sort)]
        power = np.abs(z.values[np.ix_(f_pos, k_sort)]) ** 2
        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.pcolormesh(
            k[k_sort], f[f_pos], np.log10(power + 1e-20),
            cmap="Greys", shading="auto",
        )
        ax.contour(k[k_sort], f[f_pos], m_plot, levels=[0.5], colors="red", linewidths=1.5)
        ax.set_xlim(-30, 30)
        ax.set_ylim(0, 0.8)
        ax.set_xlabel("zonal wavenumber")
        ax.set_ylabel("frequency (cycles / day)")
        ax.set_title(f"{wt}: k={spec['k_range']} T={spec['period_range']} d  {spec['direction']}")
        fig.colorbar(im, ax=ax, label="log10 |FFT|²")
        out = CHECKPOINT_DIR / f"mask_overlay_{wt}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=110)
        plt.close(fig)
    report("mask_overlay_plot", True, f"saved 3 PNGs to {CHECKPOINT_DIR}")


# ─── Check: dispersion masks select the right propagation direction ──────────
def check_dispersion_mask_direction():
    """East + west waves inside each he=8-90 m band: only the right one survives."""
    nt, nx = 720, 144  # daily data
    t = np.arange(nt)[:, None]
    x = np.arange(nx)[None, :] * 2 * np.pi / nx
    # wave_type: (zonal wavenumber, period [days], true propagation direction)
    cases = {"kelvin": (5, 6.0, "east"), "er": (3, 30.0, "west"), "mrg": (3, 4.5, "west")}
    for wt, (k, period, direction) in cases.items():
        wave = {"east": 1.0 * np.cos(k * x - 2 * np.pi * t / period),
                "west": 2.0 * np.cos(-k * x - 2 * np.pi * t / period)}
        z = fft_spacetime(xr.DataArray(wave["east"] + wave["west"], dims=("time", "lon")), spd=1.0)
        mask = build_dispersion_mask(z.wavenumber, z.frequency, wt)
        try:
            y = apply_mask_ifft(z, mask).values  # raises if the mask is not Hermitian
        except ValueError as e:
            report(f"dispersion_mask_direction_{wt}", False, str(e))
            continue
        err = {d: float(np.abs(y - w).max()) for d, w in wave.items()}
        report(f"dispersion_mask_direction_{wt}", err[direction] < 1e-6,
               f"max|filtered - {direction}ward wave|={err[direction]:.2e} "
               f"(vs other direction: {min(e for d, e in err.items() if d != direction):.2e})")


# ─── Checks: dispersion-bounded boxes ────────────────────────────────────────
def check_dispersion_curves():
    """dispersion_freq_cpd vs numpy roots of each wave's shallow-water polynomial in omega."""
    from wavenumber_frequency_functions import g, radius, omega  # the constants both modules use
    beta = 2 * omega / radius
    worst = 0.0
    for he in (8.0, 90.0):
        c = np.sqrt(g * he)
        for s in range(1, 15):
            k = s / radius  # magnitude; the westward waves have zonal wavenumber -k
            polys = {  # coefficients, highest power of omega first; the wave is the largest root
                "kelvin": [1.0, -c * k],
                "mrg": [1.0, c * k, -beta * c],
                "wig_n1": [1.0, 0.0, -((c * k) ** 2 + 3 * beta * c), beta * k * c**2],
            }
            for wt, poly in polys.items():
                ref = np.roots(poly).real.max() * 86400 / (2 * np.pi)
                worst = max(worst, abs(float(dispersion_freq_cpd(s, he, wt)) / ref - 1))
    report("dispersion_curves", worst < 1e-9, f"max_rel_err={worst:.2e} vs polynomial roots")


# Synthetic waves for the two checks below: 6-hourly, 360 days, an integer number of
# cycles so each wave sits on one FFT bin. wave_type: (k, cycles in record, direction).
# The wig_n1 wave (k=2, 0.3389 cpd) lies above the exact he=8 m curve (0.336 cpd) but
# below the approximation sqrt(3*beta*c + (c*k)^2) (0.341 cpd), so it also guards the
# exact curve. No wave falls inside another wave type's box.
_SYN = dict(nt=1440, nx=144, spd=4.0, ndays=360)
_SYN_WAVES = {"kelvin": (5, 60, "east"), "advective": (15, 45, "west"),
              "wig_n1": (2, 122, "west"), "mrg": (3, 80, "west")}


def _syn_wave(k, ncyc, direction, t, x):
    return np.cos((1 if direction == "east" else -1) * k * x - 2 * np.pi * ncyc * t / _SYN["ndays"])


def check_dispersion_box_mask():
    """East + west waves inside each dispersion band: only the right one survives."""
    t = (np.arange(_SYN["nt"]) / _SYN["spd"])[:, None]
    x = np.arange(_SYN["nx"])[None, :] * 2 * np.pi / _SYN["nx"]
    for wt, (k, ncyc, direction) in _SYN_WAVES.items():
        wave = {"east": 1.0 * _syn_wave(k, ncyc, "east", t, x),
                "west": 2.0 * _syn_wave(k, ncyc, "west", t, x)}
        z = fft_spacetime(xr.DataArray(wave["east"] + wave["west"], dims=("time", "lon")),
                          spd=_SYN["spd"])
        mask = build_dispersion_box_mask(z.wavenumber, z.frequency, wt)
        err = float(np.abs(apply_mask_ifft(z, mask).values - wave[direction]).max())
        report(f"dispersion_box_mask_{wt}", err < 1e-6,
               f"max|filtered - {direction}ward wave|={err:.2e}")
    # The Kelvin and MRG bands must match the separately coded build_dispersion_mask.
    ndiff = sum(int((build_dispersion_box_mask(z.wavenumber, z.frequency, wt).values
                     != build_dispersion_mask(z.wavenumber, z.frequency, wt).values).sum())
                for wt in ("kelvin", "mrg"))
    report("dispersion_box_mask_vs_dispersion_mask", ndiff == 0, f"differing points={ndiff}")


def check_wave_variance_dispersion():
    """Symmetric Kelvin/advective/WIG waves + an antisymmetric MRG wave: variances recovered."""
    t = (np.arange(_SYN["nt"]) / _SYN["spd"])[:, None, None]
    x = (np.arange(_SYN["nx"]) * 2 * np.pi / _SYN["nx"])[None, None, :]
    lat = np.arange(-15.0, 15.1, 2.5)
    amp = {"kelvin": 3.0, "advective": 1.5, "wig_n1": 1.0, "mrg": 2.0}
    field = sum(amp[wt] * _syn_wave(*spec, t, x)
                * (np.sign(lat) if wt == "mrg" else np.ones_like(lat))[None, :, None]
                for wt, spec in _SYN_WAVES.items())
    da = xr.DataArray(field, dims=("time", "lat", "lon"),
                      coords={"time": t.ravel(), "lat": lat, "lon": np.degrees(x.ravel())})
    expect = {wt: a**2 / 2 for wt, a in amp.items()}
    expect["total"] = sum(v for wt, v in expect.items() if wt != "mrg")  # lat mean cancels MRG
    out = wave_variance_dispersion(da, spd=_SYN["spd"], pad_zeros=0)
    err = max(abs(out[name] - v) for name, v in expect.items())
    report("wave_variance_dispersion", err < 1e-9,
           "max_abs_err={:.2e}; ".format(err) + " ".join(f"{n}={out[n]:.3f}" for n in expect))
    flipped = wave_variance_dispersion(da.isel(lat=slice(None, None, -1)), spd=_SYN["spd"], pad_zeros=0)
    report("wave_variance_dispersion_lat_order", flipped == out, "north-to-south latitudes give the same variances")
    try:
        wave_variance_dispersion(da.sel(lat=da.lat[da.lat >= 0]), spd=_SYN["spd"], pad_zeros=0)
        raised = False
    except ValueError:
        raised = True
    report("wave_variance_dispersion_lat_guard", raised, "one hemisphere only raises ValueError")


# ─── Checks: input handling ──────────────────────────────────────────────────
def _raises(fn, text, exc=ValueError):
    """True if fn() raises exc (default ValueError) with a message that contains text."""
    try:
        fn()
    except exc as e:
        return text in str(e)
    return False


def check_input_handling():
    """Missing values, latitude order, time coordinate types, attributes, bad arguments."""
    rng = np.random.default_rng(0)
    lats = np.arange(-15, 16, 2.5)
    da = xr.DataArray(rng.standard_normal((730, lats.size, 72)), dims=("time", "lat", "lon"),
                      coords={"time": np.arange(730) / 2, "lat": lats, "lon": np.arange(72) * 5.0},
                      name="olr", attrs={"units": "W m-2"})
    da["time"].attrs["units"] = "days since 2000-01-01"
    kw = dict(spd=2.0, lat_bounds=(-10, 10))
    ref = filter_wave(da, "kelvin", **kw)

    report("attrs_kept", ref.attrs.get("units") == "W m-2" and ref.time.attrs == da.time.attrs
           and ref.attrs["wave_type"] == "kelvin", f"attrs {sorted(ref.attrs)}")

    flipped = da.isel(lat=slice(None, None, -1))
    report("lat_north_to_south", np.allclose(filter_wave(flipped, "kelvin", **kw), ref)
           and np.allclose(wave_variance(flipped, spd=2.0).filtered_variance, wave_variance(da, spd=2.0).filtered_variance)
           and wave_variance_dispersion(flipped, 2.0) == wave_variance_dispersion(da, 2.0),
           "same results as south to north")
    report("lat_bounds_empty", _raises(lambda: filter_wave(da, "kelvin", spd=2.0, lat_bounds=(40, 50)), "no latitudes"),
           "raises ValueError")

    holed = da.mean("lat")
    holed[5, 3] = np.nan
    report("missing_values", _raises(lambda: filter_wave(holed, "kelvin", spd=2.0), "missing values"), "raises ValueError")

    # decoded time coordinates: datetime64 and cftime
    times = {"datetime64": xr.date_range("2000-01-01", periods=730, freq="12h"),
             "cftime": xr.date_range("2000-01-01", periods=730, freq="12h", calendar="noleap", use_cftime=True)}
    for name, t in times.items():
        out = filter_wave(da.assign_coords(time=t), "kelvin", **kw)
        report(f"time_{name}", np.allclose(out.values, ref.values) and out.time.values[0] == t[0],
               f"same result, time coordinate {type(out.time.values[0]).__name__}")

    report("unknown_wave_type", _raises(lambda: filter_wave(da, "mjo", **kw), "unknown wave_type"), "raises ValueError")

    z = fft_spacetime(prepare_for_filter(da.mean("lat"))[0], 2.0)
    off = build_box_mask(z.wavenumber, z.frequency * (1 + 1e-12), (1, 14), (2.5, 20.0), "eastward")
    report("mask_on_another_grid", _raises(lambda: apply_mask_ifft(z, off), ""), "raises ValueError")
    half = build_box_mask(z.wavenumber, z.frequency, (1, 14), (2.5, 20.0), "eastward")
    report("mask_not_hermitian", _raises(lambda: apply_mask_ifft(z, half.where(half.frequency > 0, 0)), "Hermitian"),
           "raises ValueError")


def check_regional_longitudes():
    """The wavenumber is cycles per 360 degrees, whatever the longitudes span."""
    print("\n[regional_longitudes]")
    lon = np.arange(0, 180, 2.5)            # half the circle
    t = np.arange(480) / 4.0                # days, 4 per day: 20 periods

    def wave(cycles):                       # eastward, 6-day period, `cycles` across the domain
        vals = np.cos(2 * np.pi * (cycles * lon[None, :] / 180.0 - t[:, None] / 6.0))
        return xr.DataArray(vals, dims=("time", "lon"), coords={"time": t, "lon": lon})

    z = fft_spacetime(wave(4), spd=4.0)
    report("regional_wavenumbers", np.array_equal(np.sort(np.abs(z.wavenumber.values))[:3], [0, 2, 2]),
           f"spacing {np.diff(np.sort(z.wavenumber.values))[0]} for 180 degrees")
    kept = float(filter_wave(wave(4), "kelvin", spd=4.0, pad_zeros=0).var()) / float(wave(4).var())
    gone = float(filter_wave(wave(10), "kelvin", spd=4.0, pad_zeros=0).var()) / float(wave(10).var())
    report("regional_kelvin_box", kept > 0.99 and gone < 1e-20,
           f"wavenumber 8 kept {kept:.4f}, wavenumber 20 kept {gone:.1e} (box is 1-14)")

    whole = wave(4).isel(lon=slice(0, 4)).assign_coords(lon=[0.0, 90.0, 180.0, 270.0])
    report("global_wavenumbers_integer", fft_spacetime(whole, 4.0).wavenumber.dtype.kind == "i"
           and fft_spacetime(wave(4).drop_vars("lon"), 4.0).wavenumber.dtype.kind == "i",
           "full circle, and no lon coordinate")
    cyclic = wave(4).isel(lon=slice(0, 5)).assign_coords(lon=[0.0, 90.0, 180.0, 270.0, 360.0])
    report("cyclic_point_raises", _raises(lambda: fft_spacetime(cyclic, 4.0), "more than a full circle"),
           "raises ValueError")
    report("spd_required", all(_raises(lambda f=f: f(wave(4)), "spd", TypeError)
                               for f in (lambda d: filter_wave(d, "kelvin"), wave_variance)),
           "filter_wave and wave_variance raise TypeError without spd")


def check_nyquist_in_box():
    """Daily data: the wig_n1 box (periods from 1.8 days) reaches the Nyquist frequency."""
    rng = np.random.default_rng(1)
    for nt in (730, 731):  # even and odd padded lengths
        da = xr.DataArray(rng.standard_normal((nt, 72)), dims=("time", "lon"),
                          coords={"time": np.arange(nt), "lon": np.arange(72) * 5.0})
        z = fft_spacetime(prepare_for_filter(da, pad_zeros=PAD)[0], 1.0)
        nyquist = float(np.abs(z.frequency).max())
        ok = True
        for wt, spec in RIOS_BERRIOS_FILTERS.items():
            m = build_box_mask(z.wavenumber, z.frequency, **spec)
            partner = m.values[np.ix_((-np.arange(m.shape[0])) % m.shape[0], (-np.arange(m.shape[1])) % m.shape[1])]
            ok = ok and np.array_equal(m.values, partner)  # Hermitian
            filter_wave(da, wt, spd=1.0, pad_zeros=PAD)   # raises if the result is not real
        if (nt + PAD) % 2 == 0:
            # only an even length has a row at exactly the Nyquist frequency: a wave there
            # has no direction, so it is in a 'both' box but not in an eastward or westward one
            one_way = build_box_mask(z.wavenumber, z.frequency, **RIOS_BERRIOS_FILTERS["wig_n1"])
            both = build_box_mask(z.wavenumber, z.frequency, (1, 14), (1.8, 4.5), "both")
            ok = ok and one_way.sel(frequency=-nyquist).sum() == 0 and both.sel(frequency=-nyquist).sum() > 0
        report(f"nyquist_in_box_{nt + PAD}_samples", bool(ok),
               f"all named boxes Hermitian and filter; highest frequency {nyquist:.4f} cpd")


def main():
    checks = [
        check_input_handling,
        check_nyquist_in_box,
        check_regional_longitudes,
        check_round_trip,
        check_parseval,
        check_linearity,
        check_mask_all,
        check_band_bounds,
        check_cross_package,
        check_kelvin_phase_speed,
        check_dispersion_mask_direction,
        check_dispersion_curves,
        check_dispersion_box_mask,
        check_wave_variance_dispersion,
        check_mask_overlay_plot,
    ]
    print(f"=== wave_filtering correctness checks (input: {TEST_NC.name}) ===\n")
    for c in checks:
        try:
            c()
        except Exception as e:
            global FAIL
            FAIL += 1
            print(f"[FAIL] {c.__name__}: exception={type(e).__name__}: {e}")
    print(f"\n=== {PASS} passed, {FAIL} failed ===")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
