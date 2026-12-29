"""Filter a field to one equatorial wave type, in wavenumber-frequency space.

The filter transforms the data in time and longitude, sets the spectrum to
zero outside the region of a wave, and transforms back:

1. `prepare_for_filter`: remove the time mean and pad with zeros in time
2. `fft_spacetime`: 2-D Fourier transform
3. `build_box_mask`, `build_dispersion_mask` or
   `build_dispersion_box_mask`: the region of the spectrum to keep
4. `apply_mask_ifft`: apply the mask and transform back
5. `trim_padding`: remove the padding

`filter_wave` does all of this for a box in wavenumber and period, after
averaging over latitude. `wave_variance` and `wave_variance_dispersion`
return the variance of the filtered fields.

The method and the boxes in `RIOS_BERRIOS_FILTERS` are those of Rios-Berrios
et al. (2022, JAMES 14, e2021MS002902, section 2.2.2), who use boxes that
are not bounded by dispersion curves. `build_dispersion_mask` gives the
regions of Wheeler and Kiladis (1999) between two dispersion curves, and
`build_dispersion_box_mask` the part of a box between two such curves.

Sign convention
---------------
The spectrum from `fft_spacetime` is the output of ``numpy.fft.fft2`` over
time and longitude of a real field, in which

- an eastward wave, exp(i(kx - wt)), is at negative frequency and positive
  wavenumber, and at its conjugate (positive frequency, negative wavenumber);
- a westward wave, exp(i(kx + wt)), is at positive frequency and positive
  wavenumber, and at its conjugate.

So a wave is eastward where ``sign(k) * sign(f) < 0`` and westward where
``sign(k) * sign(f) > 0``. This is the opposite of the convention of
``wavenumber_frequency_functions.spacetime_power``. All masks made by this
module use the convention of `fft_spacetime`.

A mask must be Hermitian for the filtered field to be real: it must have
the same value at (k, f) and at (-k, -f).
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import xarray as xr
from scipy.signal import detrend as _detrend

import wavenumber_frequency_functions as _wkf


RIOS_BERRIOS_FILTERS: Mapping[str, Mapping] = {
    "kelvin":    dict(k_range=(1, 14),  period_range=(2.5, 20.0), direction="eastward"),
    "advective": dict(k_range=(4, 28),  period_range=(2.5, 20.0), direction="westward"),
    "wig_n1":    dict(k_range=(1, 14),  period_range=(1.8, 4.5),  direction="westward"),
    # MRG (Yanai) n=0 box: Wheeler & Kiladis (1999), Kiladis et al. (2009) he=8-90 m westward branch.
    # Overlaps advective (k=4-10, T=3-9.6 d) intentionally — consistent with existing filter design.
    "mrg":       dict(k_range=(1, 10),  period_range=(3.0, 9.6),  direction="westward"),
}
"""The filter boxes of Rios-Berrios et al. (2022, section 2.2.2), by wave type.

Each is a set of arguments for `build_box_mask`: the range of zonal
wavenumber, the range of period in days, and the propagation direction.
The 'mrg' box is not from that paper; it is the westward n = 0 branch for
equivalent depths of 8 to 90 m, after Wheeler and Kiladis (1999) and
Kiladis et al. (2009).
"""


def _select_lats(data: xr.DataArray, lat_bounds) -> xr.DataArray:
    """Select latitudes, ordered south to north.

    Parameters
    ----------
    data : xarray.DataArray
        Data with a ``lat`` dimension, in either order.
    lat_bounds : pair of float or None
        Southern and northern limit, inclusive. None selects all latitudes.

    Returns
    -------
    xarray.DataArray
        `data` at the selected latitudes, ordered south to north.

    Raises
    ------
    ValueError
        If no latitude is within `lat_bounds`.
    """
    data = data.sortby("lat")
    if lat_bounds is not None:
        lo, hi = sorted(lat_bounds)
        data = data.sel(lat=slice(lo, hi))
    if data.sizes["lat"] == 0:
        raise ValueError(f"no latitudes within lat_bounds={lat_bounds}")
    return data


def prepare_for_filter(
    data: xr.DataArray,
    pad_zeros: int = 700,
    detrend: bool = False,
    remove_mean: bool = True,
) -> tuple[xr.DataArray, int]:
    """Remove the time mean and pad the data with zeros in time.

    Parameters
    ----------
    data : xarray.DataArray
        Data with a ``time`` dimension, evenly sampled in time and without
        missing values. The time coordinate can be of any type.
    pad_zeros : int, default 700
        Number of zeros (time steps, not days) to append to the end of the
        time dimension.
    detrend : bool, default False
        If True, remove the linear trend in time. This also removes the mean.
    remove_mean : bool, default True
        If True, remove the time mean.

    Returns
    -------
    padded : xarray.DataArray
        The padded data, as 64-bit floats, with the dimensions, name and
        attributes of `data`. Its time coordinate is the integers from 0;
        `trim_padding` puts the original one back.
    n_time : int
        Number of time steps of `data`, before padding.

    Raises
    ------
    ValueError
        If `data` has no ``time`` dimension, or has missing values.

    Notes
    -----
    The zeros are appended after the data, as in Wheeler and Weickmann (2001)
    and Rios-Berrios et al. (2022). Padding raises the frequency resolution of
    the transform, so that the edges of a filter band fall closer to the
    periods asked for.
    """
    if "time" not in data.dims:
        raise ValueError(f"input must have a 'time' dim; got {data.dims}")

    time_axis = data.dims.index("time")
    n_time = data.sizes["time"]
    arr = data.values.astype(np.float64, copy=True)
    if np.isnan(arr).any():
        raise ValueError("input has missing values; fill or interpolate them first")

    if detrend:
        arr = _detrend(arr, axis=time_axis, type="linear")
    if remove_mean:
        arr = arr - arr.mean(axis=time_axis, keepdims=True)

    if pad_zeros > 0:
        pad_shape = list(arr.shape)
        pad_shape[time_axis] = pad_zeros
        pad = np.zeros(pad_shape, dtype=arr.dtype)
        arr = np.concatenate([arr, pad], axis=time_axis)

    # The padded series gets an integer time index, so the time coordinate of the
    # input can be of any type; trim_padding puts the original coordinate back.
    coords = {d: data.coords[d] for d in data.dims if d != "time"}
    coords["time"] = np.arange(n_time + pad_zeros)
    padded = xr.DataArray(arr, dims=data.dims, coords=coords, name=data.name)
    padded.attrs.update(data.attrs)
    return padded, n_time


def fft_spacetime(data_padded: xr.DataArray, spd: float) -> xr.DataArray:
    """Fourier transform a field in time and longitude.

    Parameters
    ----------
    data_padded : xarray.DataArray
        Data with ``time`` and ``lon`` dimensions, usually from
        `prepare_for_filter`. Any other dimension, such as ``lat``, is kept.
    spd : float
        Sampling rate, in samples per day.

    Returns
    -------
    xarray.DataArray
        The complex spectrum, with ``time`` replaced by ``frequency`` and
        ``lon`` by ``wavenumber``, in the same positions.

        ``frequency`` is in cycles per day and ``wavenumber`` is the
        planetary wavenumber, in cycles per 360 degrees of longitude. Both
        are in the order of ``numpy.fft.fftfreq``.

    Raises
    ------
    ValueError
        If `data_padded` lacks a ``time`` or a ``lon`` dimension, or if its
        longitudes span more than 360 degrees.

    Notes
    -----
    The spectrum is the output of ``numpy.fft.fft2``, without normalization.
    In it, eastward waves have wavenumber and frequency of opposite signs; see
    the module documentation.

    The extent of the data in longitude is the number of longitudes times
    their spacing, taken from the ``lon`` coordinate, which must be in
    degrees and evenly spaced. For data on the full circle the wavenumbers
    are the integers. For data on part of it they are multiples of
    360 / extent: 0, 2, 4, ... for 180 degrees of longitude. Without a
    ``lon`` coordinate the data is taken to span the full circle.

    The transform treats the data as periodic in longitude. Regional data
    is not, so a field filtered from it is unreliable near its eastern and
    western edges.
    """
    for d in ("time", "lon"):
        if d not in data_padded.dims:
            raise ValueError(f"input must have '{d}' dim; got {data_padded.dims}")
    t_ax = data_padded.dims.index("time")
    x_ax = data_padded.dims.index("lon")

    nt = data_padded.sizes["time"]
    nx = data_padded.sizes["lon"]

    z = np.fft.fft2(data_padded.values, axes=(t_ax, x_ax))

    freq = np.fft.fftfreq(nt, d=1.0 / spd)          # cycles per day
    wavenumber = np.fft.fftfreq(nx, d=1.0 / nx)     # cycles across the data
    wavenumber = np.rint(wavenumber).astype(np.int64)
    if "lon" in data_padded.coords and nx > 1:
        # median: one jump in the coordinate (e.g. 357.5 to 0) does not matter.
        # Rounded so that single-precision longitudes still give integers.
        dlon = abs(float(np.median(np.diff(data_padded["lon"].values))))
        extent = round(nx * dlon, 3)
        if extent > 360:
            raise ValueError(
                f"longitudes span {extent} degrees, more than a full circle; "
                "remove any repeated (cyclic) longitude"
            )
        if extent != 360:
            wavenumber = wavenumber * (360.0 / extent)

    # Replace time/lon coords with frequency/wavenumber
    rename = {"time": "frequency", "lon": "wavenumber"}
    new_coords = {d: data_padded.coords[d] for d in data_padded.dims if d not in rename}
    new_coords.update(frequency=freq, wavenumber=wavenumber)
    return xr.DataArray(z, dims=[rename.get(d, d) for d in data_padded.dims], coords=new_coords)


def build_box_mask(
    wavenumber: np.ndarray | xr.DataArray,
    frequency: np.ndarray | xr.DataArray,
    k_range: tuple[float, float],
    period_range: tuple[float, float],
    direction: str,
) -> xr.DataArray:
    """Mask of a box in wavenumber and period.

    Parameters
    ----------
    wavenumber : array-like
        Wavenumbers of the spectrum, such as ``z.wavenumber`` for a spectrum
        ``z`` from `fft_spacetime`.
    frequency : array-like
        Frequencies of the spectrum, in cycles per day, such as ``z.frequency``.
    k_range : pair of float
        Smallest and largest zonal wavenumber of the box, as magnitudes,
        inclusive.
    period_range : pair of float
        Shortest and longest period of the box, in days, inclusive.
    direction : {'eastward', 'westward', 'both'}
        Propagation direction to keep.

    Returns
    -------
    xarray.DataArray
        1.0 inside the box and 0.0 outside, with dimensions
        (``frequency``, ``wavenumber``). The attributes record `k_range`,
        `period_range` and `direction`.

    Raises
    ------
    ValueError
        If `direction` is not one of the three values.

    Notes
    -----
    The mask is in the layout of `fft_spacetime`, where eastward waves have
    wavenumber and frequency of opposite signs, and it is Hermitian.

    The zero frequency and the zero wavenumber are never in the box. Nor, for
    'eastward' and 'westward', is a Nyquist frequency or wavenumber, which is
    present when the number of time steps or longitudes is even: a wave there
    has no direction.
    """
    k = np.asarray(wavenumber)
    f = np.asarray(frequency)
    K, F = np.meshgrid(k, f)  # K,F have shape (nfreq, nwave)

    k_min, k_max = k_range
    T_min, T_max = period_range
    f_lo, f_hi = 1.0 / T_max, 1.0 / T_min

    abs_k = np.abs(K)
    abs_f = np.abs(F)
    in_k = (abs_k >= k_min) & (abs_k <= k_max)
    in_f = (abs_f >= f_lo) & (abs_f <= f_hi)
    nonzero = (K != 0) & (F != 0)

    if direction == "eastward":
        dir_mask = (K * F) < 0
    elif direction == "westward":
        dir_mask = (K * F) > 0
    elif direction == "both":
        dir_mask = np.ones_like(K, dtype=bool)
    else:
        raise ValueError(f"direction must be eastward/westward/both; got {direction!r}")
    if direction != "both":
        # An axis of even length has a Nyquist frequency (or wavenumber) of one sign
        # only. A wave there has no direction, and selecting it for one sign of k
        # would make the mask non-Hermitian, so leave it out.
        dir_mask = dir_mask & np.isin(-F, f) & np.isin(-K, k)

    mask = (in_k & in_f & nonzero & dir_mask).astype(np.float64)
    return xr.DataArray(
        mask,
        dims=("frequency", "wavenumber"),
        coords={"frequency": f, "wavenumber": k},
        attrs=dict(k_range=k_range, period_range=period_range, direction=direction),
    )


def apply_mask_ifft(
    fft_data: xr.DataArray,
    mask: xr.DataArray,
    imag_tol: float = 1e-8,
) -> xr.DataArray:
    """Apply a mask to a spectrum and transform back to time and longitude.

    Parameters
    ----------
    fft_data : xarray.DataArray
        Complex spectrum from `fft_spacetime`.
    mask : xarray.DataArray
        Mask with ``frequency`` and ``wavenumber`` dimensions, on exactly the
        frequencies and wavenumbers of `fft_data`. It is broadcast over any
        other dimension of `fft_data`, such as ``lat``.
    imag_tol : float, default 1e-8
        Largest imaginary part allowed in the result, as a fraction of the
        range of the real part.

    Returns
    -------
    xarray.DataArray
        The filtered field (real), with ``frequency`` replaced by ``time`` and
        ``wavenumber`` by ``lon``. The ``time`` and ``lon`` coordinates are
        integers from 0; `trim_padding` puts the original ones back.

    Raises
    ------
    ValueError
        If the mask is not on the frequencies and wavenumbers of `fft_data`,
        or if the result has an imaginary part larger than `imag_tol` allows,
        which means that the mask is not Hermitian.
    """
    t_ax = fft_data.dims.index("frequency")
    x_ax = fft_data.dims.index("wavenumber")

    # Broadcast mask onto fft_data (adds any extra dims like 'lat' automatically).
    # The mask must be on the wavenumbers and frequencies of fft_data exactly.
    with xr.set_options(arithmetic_join="exact"):
        masked = fft_data * mask
    y = np.fft.ifft2(masked.values, axes=(t_ax, x_ax))

    real_range = np.ptp(y.real)
    imag_amp = float(np.max(np.abs(y.imag)))
    # Amplitude of the largest harmonic of the input: a floor for the comparison, so
    # that a band holding nothing but roundoff is not reported as a bad mask.
    floor = np.abs(fft_data.values).max() / (fft_data.sizes["frequency"] * fft_data.sizes["wavenumber"])
    if imag_amp > imag_tol * max(real_range, floor):
        raise ValueError(
            f"inverse FFT imaginary residual too large: {imag_amp:.3e} "
            f"(real range {real_range:.3e}) — mask likely not Hermitian symmetric"
        )

    # Caller restores the time and lon coords via trim_padding; here they are integer indices.
    rename = {"frequency": "time", "wavenumber": "lon"}
    coords = {d: fft_data.coords[d] for d in fft_data.dims if d not in rename}
    coords.update(time=np.arange(fft_data.sizes["frequency"]), lon=np.arange(fft_data.sizes["wavenumber"]))
    return xr.DataArray(y.real, dims=[rename.get(d, d) for d in fft_data.dims], coords=coords)


def trim_padding(
    filtered: xr.DataArray,
    original_len: int,
    reference_time: xr.DataArray,
    reference_lon: xr.DataArray,
) -> xr.DataArray:
    """Remove the padding and restore the time and longitude coordinates.

    Parameters
    ----------
    filtered : xarray.DataArray
        Filtered field from `apply_mask_ifft`.
    original_len : int
        Number of time steps before padding, as returned by
        `prepare_for_filter`.
    reference_time : array-like
        Time coordinate of the original data.
    reference_lon : array-like
        Longitude coordinate of the original data.

    Returns
    -------
    xarray.DataArray
        The first `original_len` time steps of `filtered`, with the two
        coordinates, and their attributes, restored.
    """
    out = filtered.isel(time=slice(0, original_len))
    out = out.assign_coords(time=np.asarray(reference_time), lon=np.asarray(reference_lon))
    for name, ref in (("time", reference_time), ("lon", reference_lon)):
        out[name].attrs.update(getattr(ref, "attrs", {}))
    return out


def filter_wave(
    data: xr.DataArray,
    wave_type: str,
    spd: float,
    pad_zeros: int = 700,
    detrend: bool = False,
    remove_mean: bool = True,
    lat_bounds: tuple[float, float] | None = None,
    filter_spec: Mapping | None = None,
) -> xr.DataArray:
    """Filter a field to one wave band: a box in wavenumber and period.

    Parameters
    ----------
    data : xarray.DataArray
        Data with ``time`` and ``lon`` dimensions and, optionally, ``lat``. It
        must be evenly sampled in time and without missing values. The
        longitudes, in degrees and evenly spaced, can span the full latitude
        circle or part of it; see `fft_spacetime`.
    wave_type : str
        Name of a box in `RIOS_BERRIOS_FILTERS`: 'kelvin', 'advective',
        'wig_n1' or 'mrg'. If `filter_spec` is given, any name, which is only
        used to label the result.
    spd : float
        Sampling rate of `data`, in samples per day.
    pad_zeros : int, default 700
        Number of zeros (time steps) appended in time before the transform.
    detrend : bool, default False
        If True, remove the linear trend in time first.
    remove_mean : bool, default True
        If True, remove the time mean first.
    lat_bounds : pair of float, optional
        Southern and northern limit, inclusive, of the latitudes to average
        over. The default is all latitudes. Not used if `data` has no ``lat``
        dimension.
    filter_spec : mapping, optional
        A box to use in place of a named one, with the keys ``k_range``,
        ``period_range`` and ``direction``; see `build_box_mask`.

    Returns
    -------
    xarray.DataArray
        The filtered field, with the ``time`` and ``lon`` dimensions and
        coordinates of `data`. Its name is that of `data` followed by
        ``_<wave_type>``. Its attributes are those of `data`, with the box and
        the settings added.

    Raises
    ------
    ValueError
        If `wave_type` is not a named box and `filter_spec` is not given, if
        no latitude is within `lat_bounds`, or if the data has missing values
        after the average over latitude.

    See Also
    --------
    build_dispersion_mask : a region bounded by dispersion curves, which can
        be used with `apply_mask_ifft` in place of a box.

    Notes
    -----
    If `data` has a ``lat`` dimension, it is first averaged over the
    latitudes, without weights. An option to weight the average by area is
    planned. To keep the latitude dimension, or to weight the average
    yourself, use `prepare_for_filter`, `fft_spacetime`, `apply_mask_ifft`
    and `trim_padding` directly.

    Examples
    --------
    >>> kelvin = filter_wave(olr, "kelvin", spd=2, lat_bounds=(-10, 10))

    A box of your own, here for the MJO:

    >>> mjo = filter_wave(
    ...     olr, "mjo", spd=2, lat_bounds=(-10, 10),
    ...     filter_spec=dict(k_range=(1, 5), period_range=(30, 96), direction="eastward"),
    ... )
    """
    if filter_spec is None and wave_type not in RIOS_BERRIOS_FILTERS:
        raise ValueError(
            f"unknown wave_type {wave_type!r}: use one of {list(RIOS_BERRIOS_FILTERS)} "
            "or give filter_spec"
        )
    spec = filter_spec or RIOS_BERRIOS_FILTERS[wave_type]
    attrs = dict(data.attrs)  # e.g. units, which the filtered field shares

    if "lat" in data.dims:
        data = _select_lats(data, lat_bounds).mean(dim="lat")

    padded, n_time_orig = prepare_for_filter(
        data, pad_zeros=pad_zeros, detrend=detrend, remove_mean=remove_mean,
    )
    z = fft_spacetime(padded, spd=spd)
    mask = build_box_mask(z.wavenumber, z.frequency, **spec)
    filtered_padded = apply_mask_ifft(z, mask)
    out = trim_padding(
        filtered_padded,
        original_len=n_time_orig,
        reference_time=data.time,
        reference_lon=data.lon,
    )
    out.name = f"{data.name or 'field'}_{wave_type}"
    out.attrs.update(
        attrs,
        wave_type=wave_type,
        k_range=tuple(spec["k_range"]),
        period_range=tuple(spec["period_range"]),
        direction=spec["direction"],
        pad_zeros=pad_zeros,
        spd=spd,
    )
    return out


def wave_variance(
    data: xr.DataArray,
    spd: float,
    wave_types: Sequence[str] = tuple(RIOS_BERRIOS_FILTERS.keys()),
    pad_zeros: int = 700,
    lat_bounds: tuple[float, float] | None = (-10, 10),
    detrend: bool = False,
) -> xr.Dataset:
    """Variance of a field and of its wave-filtered parts.

    The field is averaged over latitude and filtered with each of the named
    boxes of `RIOS_BERRIOS_FILTERS`.

    Parameters
    ----------
    data : xarray.DataArray
        Data with ``time`` and ``lon`` dimensions and, optionally, ``lat``;
        see `filter_wave`.
    spd : float
        Sampling rate of `data`, in samples per day.
    wave_types : sequence of str, optional
        Names of the boxes in `RIOS_BERRIOS_FILTERS` to use. The default is
        all of them.
    pad_zeros : int, default 700
        Number of zeros (time steps) appended in time before the transform.
    lat_bounds : pair of float or None, default (-10, 10)
        Southern and northern limit, inclusive, of the latitudes to average
        over. None uses all latitudes.
    detrend : bool, default False
        If True, remove the linear trend in time before filtering.

    Returns
    -------
    xarray.Dataset
        With the variables

        - ``total_variance``: variance of the latitude-mean field about its
          time mean, over time and longitude;
        - ``filtered_variance``: variance of each filtered field, along the
          dimension ``wave_type``.

        The attributes record the settings.

    Raises
    ------
    ValueError
        If no latitude is within `lat_bounds`, or if the data has missing
        values after the average over latitude.

    See Also
    --------
    wave_variance_dispersion : the same with boxes bounded by dispersion curves.

    Notes
    -----
    The westward boxes overlap one another, and the boxes do not cover the
    whole spectrum, so the filtered variances do not add up to the total.

    An average over latitudes that are symmetric about the equator removes
    antisymmetric waves such as the MRG wave. `wave_variance_dispersion`
    filters that wave from the antisymmetric part of the field.

    The average over latitude has no weights. An option to weight it by
    area is planned.

    This function returns a Dataset and `wave_variance_dispersion` a dict.
    A future version may make the two the same.
    """
    if "lat" in data.dims:
        merid = _select_lats(data, lat_bounds).mean(dim="lat")
    else:
        merid = data

    total_var = float(((merid - merid.mean(dim="time")) ** 2).mean().values)

    padded, n_orig = prepare_for_filter(merid, pad_zeros=pad_zeros, detrend=detrend)
    z = fft_spacetime(padded, spd=spd)
    var_by_type = []
    for wt in wave_types:
        mask = build_box_mask(z.wavenumber, z.frequency, **RIOS_BERRIOS_FILTERS[wt])
        f = apply_mask_ifft(z, mask).isel(time=slice(0, n_orig))
        var_by_type.append(float((f ** 2).mean().values))  # filtered field has zero mean

    out = xr.Dataset(
        data_vars=dict(
            total_variance=xr.DataArray(total_var),
            filtered_variance=xr.DataArray(
                np.asarray(var_by_type), dims=("wave_type",),
                coords={"wave_type": list(wave_types)},
            ),
        ),
        attrs=dict(
            spd=spd, pad_zeros=pad_zeros,
            lat_bounds=str(lat_bounds), detrend=int(bool(detrend)),
        ),
    )
    return out


# ─── Future-proof: Wheeler-Kiladis dispersion-curve masks ──────────────────────

def build_dispersion_mask(
    wavenumber: np.ndarray | xr.DataArray,
    frequency: np.ndarray | xr.DataArray,
    wave_type: str,
) -> xr.DataArray:
    """Mask of the region of a wave between two dispersion curves.

    These are the regions of ``kelvin_wave_mask``,
    ``equatorial_rossby_wave_mask`` and ``mrg_wave_mask`` in
    ``wavenumber_frequency_functions``, between the dispersion curves for
    equivalent depths of 8 m and 90 m, as in Wheeler and Kiladis (1999).

    Parameters
    ----------
    wavenumber : array-like
        Wavenumbers of the spectrum, such as ``z.wavenumber`` for a spectrum
        ``z`` from `fft_spacetime`.
    frequency : array-like
        Frequencies of the spectrum, in cycles per day, such as ``z.frequency``.
    wave_type : {'kelvin', 'er', 'mrg'}
        The wave: Kelvin, equatorial Rossby or mixed Rossby-gravity.

    Returns
    -------
    xarray.DataArray
        1.0 inside the region and 0.0 outside, with dimensions
        (``frequency``, ``wavenumber``).

    Raises
    ------
    ValueError
        If `wave_type` is not one of the three values.

    Notes
    -----
    The mask is in the layout of `fft_spacetime`, where eastward waves have
    wavenumber and frequency of opposite signs, and it is Hermitian, so it can
    be passed to `apply_mask_ifft`.

    Examples
    --------
    Filter a (time, lat, lon) field to Kelvin waves, keeping the latitudes:

    >>> padded, ntime = prepare_for_filter(x, pad_zeros=700)
    >>> z = fft_spacetime(padded, spd=2)
    >>> mask = build_dispersion_mask(z.wavenumber, z.frequency, "kelvin")
    >>> kelvin = trim_padding(apply_mask_ifft(z, mask), ntime, x.time, x.lon)
    """
    wn_da = wavenumber if isinstance(wavenumber, xr.DataArray) else xr.DataArray(
        wavenumber, dims=("wavenumber",), coords={"wavenumber": wavenumber},
    )
    freq_da = frequency if isinstance(frequency, xr.DataArray) else xr.DataArray(
        frequency, dims=("frequency",), coords={"frequency": frequency},
    )
    builders = {
        "kelvin": _wkf.kelvin_wave_mask,
        "er": _wkf.equatorial_rossby_wave_mask,
        "mrg": _wkf.mrg_wave_mask,
    }
    try:
        builder = builders[wave_type]
    except KeyError as e:
        raise ValueError(
            f"dispersion mask only supported for {list(builders)}; got {wave_type!r}"
        ) from e
    # The builders use the Hayashi/plotting convention (+k eastward for f > 0), the
    # opposite of the numpy.fft.fft2 layout used here (module docstring), so evaluate
    # them at -k. The builders' masks are symmetric about the origin, so the result
    # is Hermitian. Coordinates stay those of the inputs.
    m = builder(-wn_da, freq_da)
    return m.astype(np.float64).transpose("frequency", "wavenumber")


# ─── Dispersion-bounded boxes ──────────────────────────────────────────────────
# A k-T box applied to a meridional-mean field admits background power away from the
# wave's dispersion curve, and a mean over latitudes symmetric about the equator
# cancels antisymmetric modes such as the MRG wave. The functions below bound the
# Kelvin, WIG n=1 and MRG boxes by two equivalent-depth dispersion curves and filter
# MRG from the antisymmetric projection 0.5*(northern mean - southern mean).
# The advective band has no shallow-water curve and keeps its box.

_G, _R, _OMEGA = _wkf.g, _wkf.radius, _wkf.omega  # gravity, Earth's radius, rotation rate
_BETA = 2 * _OMEGA / _R
EQUIV_DEPTH = (8.0, 90.0)
"""Equivalent depths, in meters, that bound the wave bands of Wheeler and Kiladis (1999)."""


def dispersion_freq_cpd(s, he, wave_type):
    """Frequency of an equatorial wave from its shallow-water dispersion relation.

    Parameters
    ----------
    s : array-like
        Zonal wavenumber, as a magnitude: the number of waves around the
        equator.
    he : float
        Equivalent depth, in meters.
    wave_type : {'kelvin', 'wig_n1', 'mrg'}
        The wave: Kelvin, n = 1 westward inertia-gravity, or mixed
        Rossby-gravity.

    Returns
    -------
    numpy.ndarray
        Frequency in cycles per day, positive.

    Raises
    ------
    ValueError
        If `wave_type` is not one of the three values.

    Notes
    -----
    With ``c = sqrt(g * he)``, k the wavenumber in radians per meter and beta
    the gradient of the Coriolis parameter at the equator, the angular
    frequency w is

    - Kelvin: ``w = c * k``
    - MRG, the westward branch of n = 0:
      ``w = c * (-k / 2 + sqrt(k**2 / 4 + beta / c))``
    - westward inertia-gravity, n = 1: the largest root of
      ``w**3 - (c**2 * k**2 + 3 * beta * c) * w + beta * k * c**2 = 0``.
      The common approximation ``w = sqrt(c**2 * k**2 + 3 * beta * c)``, which
      drops the last term, is 1 to 8 percent too high for equivalent depths of
      8 to 90 m.
    """
    c = np.sqrt(_G * he)
    k = np.asarray(s, dtype=float) / _R
    if wave_type == "kelvin":       # eastward
        w = c * k
    elif wave_type == "wig_n1":     # westward inertio-gravity, n=1
        # Exact n=1 relation w^2/c^2 - k^2 - beta*k/w = 3*beta/c with k -> -|k| is the
        # cubic w^3 - p*w + q = 0. Its three real roots are WIG > ER > 0 > -EIG; this is
        # the largest (trigonometric solution). Dropping q gives the common approximation
        # w = sqrt(p), which is 1-8% too high for he = 8-90 m.
        p = (c * k) ** 2 + 3 * _BETA * c
        q = _BETA * k * c ** 2
        w = 2 * np.sqrt(p / 3) * np.cos(np.arccos(-1.5 * q / p * np.sqrt(3 / p)) / 3)
    elif wave_type == "mrg":        # westward branch of n=0
        w = c * (-k / 2 + np.sqrt(k ** 2 / 4 + _BETA / c))
    else:
        raise ValueError(f"no dispersion curve for {wave_type!r}")
    return w * 86400 / (2 * np.pi)


def build_dispersion_box_mask(wavenumber, frequency, wave_type, he=EQUIV_DEPTH):
    """Mask of the part of a box that lies between two dispersion curves.

    Parameters
    ----------
    wavenumber : array-like
        Wavenumbers of the spectrum, such as ``z.wavenumber`` for a spectrum
        ``z`` from `fft_spacetime`.
    frequency : array-like
        Frequencies of the spectrum, in cycles per day, such as ``z.frequency``.
    wave_type : {'kelvin', 'advective', 'wig_n1', 'mrg'}
        Name of a box in `RIOS_BERRIOS_FILTERS`.
    he : pair of float, default `EQUIV_DEPTH`
        Equivalent depths of the two dispersion curves, in meters.

    Returns
    -------
    xarray.DataArray
        1.0 inside the region and 0.0 outside, with dimensions
        (``frequency``, ``wavenumber``). The attributes are those of the box,
        with the equivalent depths added. For 'advective', which has no
        dispersion curve, the result is the box itself.

    Notes
    -----
    The region is the box of `build_box_mask` where the frequency is also
    between the frequencies that `dispersion_freq_cpd` gives for the two
    equivalent depths, inclusive. The mask is in the layout of `fft_spacetime`
    and is Hermitian.
    """
    spec = RIOS_BERRIOS_FILTERS[wave_type]
    box = build_box_mask(wavenumber, frequency, spec["k_range"], spec["period_range"],
                         spec["direction"])
    if wave_type == "advective":
        return box
    K, F = np.meshgrid(np.abs(np.asarray(wavenumber)), np.abs(np.asarray(frequency)))
    f1, f2 = (dispersion_freq_cpd(K, h, wave_type) for h in he)
    band = (F >= np.minimum(f1, f2)) & (F <= np.maximum(f1, f2))
    out = box.copy(data=box.values * band)
    out.attrs.update(equivalent_depth_m=list(he))
    return out


def wave_variance_dispersion(data, spd, pad_zeros=700, lat_bounds=(-10, 10),
                             wave_types=("kelvin", "advective", "wig_n1", "mrg")):
    """Variance of a field in wave bands bounded by dispersion curves.

    Parameters
    ----------
    data : xarray.DataArray
        Data with dimensions ``time``, ``lat`` and ``lon``, evenly sampled in
        time and without missing values.
    spd : float
        Sampling rate of `data`, in samples per day.
    pad_zeros : int, default 700
        Number of zeros (time steps) appended in time before the transform.
    lat_bounds : pair of float, default (-10, 10)
        Southern and northern limit, inclusive, of the latitudes to use. The
        latitudes within them must be symmetric about the equator.
    wave_types : sequence of str, optional
        Names of the boxes in `RIOS_BERRIOS_FILTERS` to use. The default is
        all of them.

    Returns
    -------
    dict
        ``total`` is the variance of the latitude-mean field about its time
        mean. Each name in `wave_types` gives the variance of the field
        filtered with `build_dispersion_box_mask` for that wave.

    Raises
    ------
    ValueError
        If the latitudes within `lat_bounds` are not symmetric about the
        equator or do not cover both hemispheres, or if the data has missing
        values.

    See Also
    --------
    wave_variance : the same with plain boxes, as in Rios-Berrios et al. (2022).

    Notes
    -----
    A box applied to the latitude-mean field admits background power away from
    the dispersion curve of the wave, and a mean over latitudes that are
    symmetric about the equator removes antisymmetric waves. So, here, the
    Kelvin, n = 1 westward inertia-gravity and MRG boxes are bounded by two
    dispersion curves, and the MRG wave is filtered from the antisymmetric
    part of the field, half the difference between the mean of the northern
    latitudes and the mean of the southern latitudes. The other waves are
    filtered from the mean over all the latitudes. The advective band has no
    dispersion curve and keeps its box.

    The averages over latitude have no weights. An option to weight them by
    area is planned.

    This function returns a dict and `wave_variance` a Dataset. A future
    version may make the two the same.
    """
    d = _select_lats(data, lat_bounds).astype("float64")
    lat = d.lat.values
    if not (lat > 0).any() or not np.allclose(lat, -lat[::-1]):
        raise ValueError(
            f"latitudes within {lat_bounds} must be symmetric about the "
            f"equator and cover both hemispheres; got {lat}"
        )
    sym = d.mean("lat")
    anti = 0.5 * (d.sel(lat=lat[lat > 0]).mean("lat") - d.sel(lat=lat[lat < 0]).mean("lat"))
    out = {"total": float(((sym - sym.mean("time")) ** 2).mean())}
    ffts = {}
    for name, fld in (("sym", sym), ("anti", anti)):
        padded, n_orig = prepare_for_filter(fld.transpose("time", "lon"), pad_zeros=pad_zeros)
        ffts[name] = (fft_spacetime(padded, spd), n_orig)
    for wt in wave_types:
        z, n_orig = ffts["anti" if wt == "mrg" else "sym"]
        mask = build_dispersion_box_mask(z.wavenumber.values, z.frequency.values, wt)
        y = apply_mask_ifft(z, mask).isel(time=slice(0, n_orig))
        out[wt] = float((y ** 2).mean())
    return out
