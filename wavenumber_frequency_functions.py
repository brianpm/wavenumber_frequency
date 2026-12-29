"""Wavenumber-frequency (Wheeler-Kiladis) spectra with xarray.

`spacetime_power` computes the space-time power spectrum of a (time, lat, lon)
field, following NCL's ``wkSpaceTime``. The other functions estimate the
background spectrum (`smooth_wavefreq`, `smooth_wavefreq_frequency_dependent`,
`estimate_background_parametric`), give the shallow-water dispersion curves of
equatorial waves (`genDispersionCurves`, ``*_wave_dispersion``) and mask the
regions of the spectrum that belong to a wave (``*_wave_mask``).

Conventions
-----------
Spectra have the dimensions ``wavenumber`` (zonal wavenumber) and ``frequency``
(cycles per day). A wave propagates eastward where wavenumber and frequency
have the same sign, and westward where the signs differ. The spectrum of real
data is symmetric about the origin: (k, f) and (-k, -f) are the same wave.

References
----------
Wheeler, M., and G. N. Kiladis, 1999: Convectively coupled equatorial waves:
Analysis of clouds and temperature in the wavenumber-frequency domain.
J. Atmos. Sci., 56, 374-399.
"""
import xarray as xr
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import convolve2d, detrend
import logging

logger = logging.getLogger(__name__)

# module data
radius = 6.37122e06  # [m]   average radius of earth
g = 9.80665  # [m/s^2] gravity at 45 deg lat used by the WMO
omega = 7.292e-05  # [1/s] earth's angular vel


def decompose2SymAsym(arr):
    """Put the symmetric and antisymmetric parts of a field in one array.

    Follows the NCL convention: the returned array holds the part of the field
    that is symmetric about the equator in the Southern Hemisphere, and the
    antisymmetric part in the Northern Hemisphere.

    Parameters
    ----------
    arr : xarray.DataArray
        Field with a ``lat`` dimension. The latitudes must be symmetric about
        the equator.

    Returns
    -------
    xarray.DataArray
        Array with the shape and coordinates of `arr`. South of the equator it
        is the symmetric part, ``0.5 * (arr(lat) + arr(-lat))``, and north of
        the equator the antisymmetric part, ``0.5 * (arr(lat) - arr(-lat))``.
        A latitude exactly on the equator keeps the values of `arr`.

    Notes
    -----
    The results are indistinguishable from NCL's ``decompose2SymAsym``.
    """
    lat_dim = arr.dims.index("lat")
    # flag to follow NCL convention and put symmetric component in SH
    # & asymmetric in NH
    # method: use flip to reverse latitude, put in DataArray for coords, use loc/isel
    # to assign to negative/positive latitudes (exact equator is left alone)
    data_sym = 0.5 * (arr.values + np.flip(arr.values, axis=lat_dim))
    data_asy = 0.5 * (arr.values - np.flip(arr.values, axis=lat_dim))
    data_sym = xr.DataArray(data_sym, dims=arr.dims, coords=arr.coords)
    data_asy = xr.DataArray(data_asy, dims=arr.dims, coords=arr.coords)
    out = arr.copy()  # might not be best to copy, but is safe
    out.loc[{"lat": arr["lat"][arr["lat"] < 0]}] = data_sym.isel(lat=data_sym.lat < 0)
    out.loc[{"lat": arr["lat"][arr["lat"] > 0]}] = data_asy.isel(lat=data_asy.lat > 0)
    return out


def rmvAnnualCycle(data, spd, fCrit):
    """Remove frequencies lower than `fCrit` from the data, keeping the time mean.

    Parameters
    ----------
    data : xarray.DataArray
        Data with a ``time`` dimension, evenly sampled in time and without
        missing values.
    spd : int or float
        Sampling rate, in samples per day.
    fCrit : float
        Cutoff frequency in cycles per day. Frequencies lower than this are
        removed, other than the zero frequency.

    Returns
    -------
    xarray.DataArray
        The filtered data, with the dimensions and coordinates of `data`.

    Notes
    -----
    The data is Fourier transformed in time, the coefficients of the low
    frequencies are set to zero, and the result is transformed back. The zero
    frequency is the time mean and is kept.

    This reproduces the results of NCL's ``rmvAnnualCycle``.
    """
    dimz = data.sizes
    ntim = dimz["time"]
    time_ax = list(data.dims).index("time")
    # Uses the complex FFT, returns the negative frequencies too, but they
    # should be redundant b/c they are conjugate of positive ones.
    cf = np.fft.fft(data.values, axis=time_ax)
    freq = np.fft.fftfreq(ntim, 1 / spd)  # cycles per day
    low = (freq != 0) & (np.abs(freq) < fCrit)  # keeps the mean
    cf[(slice(None),) * time_ax + (low,)] = 0.0
    z = np.fft.ifft(cf, n=ntim, axis=time_ax)
    z = xr.DataArray(z.real, dims=data.dims, coords=data.coords)
    return z


def convolvePosNeg(arr, k, dim, boundary_index):
    """Convolve a 2-D array with a kernel, separately on each side of one index.

    Parameters
    ----------
    arr : numpy.ndarray
        2-D array of data.
    k : numpy.ndarray
        2-D kernel.
    dim : int
        Axis of `arr` along which to split it.
    boundary_index : int or None
        Position along `dim` at which to split. If None, the whole array is
        convolved without splitting.

    Returns
    -------
    numpy.ndarray
        Copy of `arr` in which the part before `boundary_index` and the part
        after it have each been convolved with `k`. The values at
        `boundary_index` are those of `arr`.

    Notes
    -----
    Each part is convolved with ``scipy.signal.convolve2d(part, k,
    boundary="symm", mode="same")``: the edges are reflected, so with a
    normalized kernel the sum is preserved.
    """
    oarr = arr.copy()  # maybe not good to make a fresh copy every time?
    if boundary_index is None:
        parts = [slice(None)]
    else:  # [0 : boundary_index) and [boundary_index+1, end]
        parts = [slice(None, boundary_index), slice(boundary_index + 1, None)]
    for part in parts:
        slc = [slice(None)] * arr.ndim
        slc[dim] = part
        slc = tuple(slc)
        if arr[slc].size:  # a side is empty when boundary_index is at an end
            oarr[slc] = convolve2d(arr[slc], k, boundary="symm", mode="same")
    return oarr


def _freq_axis(data, freq_name, freq_ax):
    """Locate the frequency dimension of a spectrum.

    Parameters
    ----------
    data : xarray.DataArray
        The spectrum.
    freq_name : str or None
        Name of the frequency dimension.
    freq_ax : int or None
        Axis number of the frequency dimension, used if `freq_name` is None.

    Returns
    -------
    axis : int
        Axis number of the frequency dimension.
    name : str
        Name of the frequency dimension.
    nzero : int or None
        Index of the zero frequency, or None if the frequency coordinate does
        not contain zero. Without a coordinate, the middle index is returned.

    Raises
    ------
    TypeError
        If `data` is not a DataArray.
    ValueError
        If both `freq_name` and `freq_ax` are None.
    """
    if not isinstance(data, xr.DataArray):
        raise TypeError(f"data must be an xarray.DataArray, not {type(data).__name__}")
    if freq_name is None:
        if freq_ax is None:
            raise ValueError("need freq_name or freq_ax to find the frequency dimension")
        freq_name = data.dims[freq_ax]
    if freq_name in data.coords:
        zero = np.flatnonzero(data[freq_name].values == 0)
        nzero = int(zero[0]) if zero.size else None
    else:
        nzero = data.sizes[freq_name] // 2  # no coordinate: assume a centered axis
    return data.dims.index(freq_name), freq_name, nzero


def simple_smooth_kernel():
    """Return a small smoothing kernel, a 5-point stencil.

    Returns
    -------
    numpy.ndarray
        The 3 x 3 array ``[[0, 1, 0], [1, 4, 1], [0, 1, 0]] / 8``.
    """
    kern = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]])
    return kern / kern.sum()


def smooth_wavefreq(data, kern=None, nsmooth=None, freq_ax=None, freq_name=None):
    """Smooth a wavenumber-frequency spectrum by repeated convolution.

    A heavily smoothed spectrum is the usual estimate of the background, by
    which the raw spectrum is divided to show the wave signals.

    Parameters
    ----------
    data : xarray.DataArray
        2-D spectrum, with a wavenumber and a frequency dimension in either
        order. For the output of ``spacetime_power(..., dosymmetries=True)``,
        smooth each component or their mean.
    kern : numpy.ndarray, optional
        2-D smoothing kernel. The default is `simple_smooth_kernel`.
    nsmooth : int, optional
        Number of times to apply the kernel. The default is 20.
    freq_ax : int, optional
        Axis number of the frequency dimension. Needed if `freq_name` is not
        given.
    freq_name : str, optional
        Name of the frequency dimension. Preferred over `freq_ax`.

    Returns
    -------
    xarray.DataArray
        The smoothed spectrum, with the dimensions and coordinates of `data`.

    Raises
    ------
    TypeError
        If `data` is not a DataArray.
    ValueError
        If neither `freq_name` nor `freq_ax` is given.

    Notes
    -----
    The positive and the negative frequencies are smoothed separately, and the
    zero frequency is left as it is. The zero frequency is located from the
    frequency coordinate; if the coordinate does not contain zero, the whole
    array is smoothed together.

    Examples
    --------
    >>> power = spacetime_power(data, dosymmetries=True)
    >>> background = smooth_wavefreq(power.mean("component"), nsmooth=50, freq_name="frequency")
    >>> normalized = power / background
    """
    if kern is None:
        kern = simple_smooth_kernel()
    if nsmooth is None:
        nsmooth = 20
    axnum, _, nzero = _freq_axis(data, freq_name, freq_ax)
    # convolvePosNeg skips the 0-frequency (mean). The convolution is strictly 2D and
    # the boundary condition is symmetric --> if kernel is normalized, preserves the sum.
    smthNpass = data.values.copy()
    for i in range(nsmooth):
        smthNpass = convolvePosNeg(smthNpass, kern, axnum, nzero)
    return xr.DataArray(smthNpass, dims=data.dims, coords=data.coords)


def smooth_wavefreq_frequency_dependent(data, kern=None, freq_bands=None, nsmooth_bands=None, freq_ax=None, freq_name=None):
    """Smooth a wavenumber-frequency spectrum, more heavily at low frequencies.

    Different numbers of smoothing passes are applied in different frequency
    bands, following the approach of the ``tropical_diagnostics`` package. More
    smoothing at low frequencies helps the background follow the spectral
    envelope where sharp drop-offs cause artifacts with uniform smoothing.

    Parameters
    ----------
    data : xarray.DataArray
        2-D spectrum, with a wavenumber and a frequency dimension in either
        order.
    kern : numpy.ndarray, optional
        2-D smoothing kernel. The default is `simple_smooth_kernel`.
    freq_bands : sequence of float, optional
        Boundaries of the frequency bands, in cycles per day and increasing.
        The default, ``[0.0, 0.2, 0.5, 2.0]``, makes three bands: below 0.2,
        0.2 to 0.5, and 0.5 and above. A band includes its lower boundary. The
        first and the last band are open-ended: frequencies below the first
        boundary belong to the first band, and frequencies at or above the last
        boundary belong to the last band.
    nsmooth_bands : sequence of int, optional
        Number of smoothing passes in each band; one fewer value than
        `freq_bands`. The default is ``[100, 50, 20]``.
    freq_ax : int, optional
        Axis number of the frequency dimension. Needed if `freq_name` is not
        given.
    freq_name : str, optional
        Name of the frequency dimension. Preferred over `freq_ax`.

    Returns
    -------
    xarray.DataArray
        The smoothed spectrum, with the dimensions and coordinates of `data`.

    Raises
    ------
    TypeError
        If `data` is not a DataArray.
    ValueError
        If neither `freq_name` nor `freq_ax` is given, or if the lengths of
        `freq_bands` and `nsmooth_bands` are inconsistent.

    Notes
    -----
    The bands apply to the absolute value of the frequency. As in
    `smooth_wavefreq`, positive and negative frequencies are smoothed
    separately and the zero frequency is left as it is.

    The whole array is smoothed with the kernel pass after pass. Each band
    keeps the values the array had after that band's number of passes.

    Examples
    --------
    >>> background = smooth_wavefreq_frequency_dependent(spectrum, freq_name="frequency")

    Custom frequency bands and numbers of passes:

    >>> background = smooth_wavefreq_frequency_dependent(
    ...     spectrum,
    ...     freq_bands=[0.0, 0.1, 0.3, 1.0],
    ...     nsmooth_bands=[150, 75, 30],
    ...     freq_name="frequency",
    ... )
    """
    # Set defaults
    if kern is None:
        kern = simple_smooth_kernel()

    if freq_bands is None:
        # Default bands based on tropical_diagnostics approach
        freq_bands = [0.0, 0.2, 0.5, 2.0]

    if nsmooth_bands is None:
        # Default: more smoothing at low frequencies
        nsmooth_bands = [100, 50, 20]

    # Validate inputs
    if len(nsmooth_bands) != len(freq_bands) - 1:
        raise ValueError(
            f"nsmooth_bands length ({len(nsmooth_bands)}) must be "
            f"len(freq_bands) - 1 ({len(freq_bands) - 1})"
        )

    # Get frequency dimension info
    axnum, freq_name, nzero = _freq_axis(data, freq_name, freq_ax)
    freq_coord = data[freq_name].values

    # Create mapping of frequency index to target smoothing passes
    freq_abs = np.abs(freq_coord)
    # digitize on the interior boundaries, so the first and last bands are open-ended
    target_smoothing = np.asarray(nsmooth_bands)[np.digitize(freq_abs, freq_bands[1:-1])]

    # Initialize with input data
    result = data.values.copy()

    # Apply smoothing incrementally
    # Start with minimum smoothing, then add more for bands that need it
    smoothing_levels = sorted(set(nsmooth_bands))
    saved_states = {}

    for level_idx, current_level in enumerate(smoothing_levels):
        if level_idx == 0:
            # Apply initial smoothing passes
            n_passes = current_level
        else:
            # Apply additional passes beyond previous level
            n_passes = current_level - smoothing_levels[level_idx - 1]

        # Apply n_passes of smoothing to entire array
        for _ in range(n_passes):
            result = convolvePosNeg(result, kern, axnum, nzero)

        # If this is not the maximum level, we need to save this state
        # for frequencies that should have exactly this much smoothing
        if level_idx < len(smoothing_levels) - 1:
            # Identify which frequencies should stop at this level
            freq_mask = (target_smoothing == current_level)

            if np.any(freq_mask):
                # Save current smoothed state for these frequencies
                # We'll need to restore them after further smoothing
                slc = [slice(None)] * result.ndim
                slc[axnum] = freq_mask
                # Store this in a temporary array for later restoration
                saved_states[current_level] = result[tuple(slc)].copy()

    # Now restore the saved states for frequencies that needed less smoothing
    if len(smoothing_levels) > 1:
        for level in smoothing_levels[:-1]:  # Skip the maximum level
            freq_mask = (target_smoothing == level)
            if np.any(freq_mask):
                slc = [slice(None)] * result.ndim
                slc[axnum] = freq_mask
                result[tuple(slc)] = saved_states[level]

    return xr.DataArray(result, dims=data.dims, coords=data.coords)


def estimate_background_parametric(data, method='polynomial', poly_degree=3,
                                   initial_smooth_passes=20, freq_ax=None, freq_name=None):
    """Estimate the background spectrum by fitting a smooth model.

    A parametric model can follow a gradual spectral envelope better than
    smoothing alone, especially when the spectrum has sharp features at low
    frequencies.

    Parameters
    ----------
    data : xarray.DataArray
        2-D spectrum, with a wavenumber and a frequency dimension in either
        order.
    method : {'polynomial', 'rednoise', 'hybrid'}, default 'polynomial'
        The model to fit:

        - 'polynomial': a 2-D polynomial in wavenumber and frequency, fit to
          the logarithm of the spectrum.
        - 'rednoise': a power law in frequency, fit separately at each
          wavenumber.
        - 'hybrid': a 2-D polynomial (of degree 2 at most) fit to frequencies
          up to 0.05 cycles per day, blended into the smoothed spectrum, which
          is used alone above about 0.08 cycles per day.
    poly_degree : int, default 3
        Degree of the polynomial for the 'polynomial' and 'hybrid' methods. A
        higher degree follows more of the structure of the spectrum.
    initial_smooth_passes : int, default 20
        Number of passes of `smooth_wavefreq` applied before the fit, to remove
        the wave signals.
    freq_ax : int, optional
        Axis number of the frequency dimension. Needed if `freq_name` is not
        given.
    freq_name : str, optional
        Name of the frequency dimension. Preferred over `freq_ax`.

    Returns
    -------
    xarray.DataArray
        The background spectrum, with the dimensions and coordinates of `data`.
        It is NaN at the zero frequency.

    Raises
    ------
    TypeError
        If `data` is not a DataArray.
    ValueError
        If `method` is not one of the three above, if `data` is not 2-D, or if
        neither `freq_name` nor `freq_ax` is given.

    Notes
    -----
    The spectrum is first smoothed with `smooth_wavefreq`, and the model is
    fit to the smoothed spectrum. The fits use the absolute value of the
    frequency, and leave out the zero frequency and any values that are not
    positive and finite.

    The polynomial model is ``log(P) = sum of c_ij * k**i * f**j`` over
    ``i + j <= poly_degree``, where k is the wavenumber and f the frequency.
    The power law is ``P = A * f**slope``, a straight line in log(P) against
    log(f).

    Examples
    --------
    >>> background = estimate_background_parametric(
    ...     spectrum, method="polynomial", poly_degree=3, freq_name="frequency"
    ... )
    >>> background = estimate_background_parametric(spectrum, method="hybrid", freq_name="frequency")
    """
    if method not in ("polynomial", "rednoise", "hybrid"):
        raise ValueError(f"Unknown method: {method}")
    axnum, freq_dim_name, nzero = _freq_axis(data, freq_name, freq_ax)
    if data.ndim != 2:
        raise ValueError(f"data must be 2-D (wavenumber and frequency); got dims {data.dims}")
    # the fits use the absolute frequency (symmetric about zero)
    freq_abs = np.abs(data[freq_dim_name].values)
    wn_coord = data[data.dims[1 - axnum]].values

    # Step 1: Apply initial smoothing to remove wave features
    logger.info(f"Applying {initial_smooth_passes} smoothing passes")
    smoothed = smooth_wavefreq(data, nsmooth=initial_smooth_passes, freq_name=freq_dim_name)

    # Step 2: Fit the model. The fits work on (wavenumber, frequency) arrays.
    logger.info(f"Fitting the {method} background model")
    values = np.moveaxis(smoothed.values, axnum, -1)
    if method == "polynomial":
        background = _fit_polynomial_background(values, wn_coord, freq_abs, poly_degree)
    elif method == "rednoise":
        background = _fit_rednoise_background(values, freq_abs)
    else:
        background = _fit_hybrid_background(values, wn_coord, freq_abs, poly_degree)

    if nzero is not None:
        background[:, nzero] = np.nan  # zero frequency is not part of the background
    return smoothed.copy(data=np.moveaxis(background, -1, axnum))


def _poly2d_terms(wn, freq, degree):
    """Evaluate the terms of a 2-D polynomial.

    Parameters
    ----------
    wn, freq : numpy.ndarray
        The two variables, of the same shape.
    degree : int
        Degree of the polynomial.

    Returns
    -------
    numpy.ndarray
        ``wn**i * freq**j`` for all ``i + j <= degree``, along a new last axis.
    """
    return np.stack(
        [wn**i * freq ** (total - i) for total in range(degree + 1) for i in range(total + 1)],
        axis=-1,
    )


def _fit_log_polynomial(values, wn, freq, valid, degree):
    """Fit a 2-D polynomial to the logarithm of a spectrum by least squares.

    Parameters
    ----------
    values : numpy.ndarray
        The spectrum.
    wn, freq : numpy.ndarray
        Wavenumber and frequency of each value, with the shape of `values`.
        They should be scaled to order 1, for numerical stability.
    valid : numpy.ndarray of bool
        The values to fit; they must be positive.
    degree : int
        Degree of the polynomial.

    Returns
    -------
    numpy.ndarray
        exp(polynomial), evaluated at every point of `values`.
    """
    # log(P) = c00 + c10*k + c01*f + c20*k^2 + c11*k*f + c02*f^2 + ...
    coeffs = np.linalg.lstsq(
        _poly2d_terms(wn[valid], freq[valid], degree), np.log(values[valid]), rcond=None
    )[0]
    return np.exp(_poly2d_terms(wn, freq, degree) @ coeffs)


def _fit_polynomial_background(values, wn_coord, freq_abs, degree):
    """Fit a 2-D polynomial to the logarithm of a spectrum.

    Parameters
    ----------
    values : numpy.ndarray
        Spectrum with dimensions (wavenumber, frequency).
    wn_coord : numpy.ndarray
        The wavenumbers.
    freq_abs : numpy.ndarray
        The absolute values of the frequencies.
    degree : int
        Degree of the polynomial.

    Returns
    -------
    numpy.ndarray
        The fitted background, with the shape of `values`.
    """
    wn_mesh, freq_mesh = np.meshgrid(wn_coord, freq_abs, indexing="ij")
    # Exclude zero frequency and any NaN/inf values
    valid = (freq_mesh > 0) & np.isfinite(values) & (values > 0)
    return _fit_log_polynomial(
        values, wn_mesh / np.max(np.abs(wn_coord)), freq_mesh / np.max(freq_abs), valid, degree
    )


def _fit_rednoise_background(values, freq_abs):
    """Fit a power law in frequency at each wavenumber.

    Parameters
    ----------
    values : numpy.ndarray
        Spectrum with dimensions (wavenumber, frequency).
    freq_abs : numpy.ndarray
        The absolute values of the frequencies.

    Returns
    -------
    numpy.ndarray
        The fitted background, with the shape of `values`. A wavenumber with
        fewer than four values to fit gets the mean of its spectrum.

    Notes
    -----
    The model is ``P(f) = A * f**slope``, which is a straight line in log(P)
    against log(f); that line is what is fit.
    """
    background = np.empty_like(values)
    for i, spectrum in enumerate(values):
        valid = (freq_abs > 0) & np.isfinite(spectrum) & (spectrum > 0)
        if valid.sum() > 3:
            slope, intercept = np.polyfit(np.log(freq_abs[valid]), np.log(spectrum[valid]), 1)
            background[i] = np.exp(slope * np.log(freq_abs + 1e-10) + intercept)
        else:
            background[i] = np.nanmean(spectrum)
    return background


def _fit_hybrid_background(values, wn_coord, freq_abs, poly_degree):
    """Fit a polynomial at very low frequency and blend it into the spectrum.

    Parameters
    ----------
    values : numpy.ndarray
        Smoothed spectrum with dimensions (wavenumber, frequency).
    wn_coord : numpy.ndarray
        The wavenumbers.
    freq_abs : numpy.ndarray
        The absolute values of the frequencies, in cycles per day.
    poly_degree : int
        Degree of the polynomial; at most degree 2 is used.

    Returns
    -------
    numpy.ndarray
        The polynomial fit at frequencies up to 0.05 cycles per day, changing
        over to `values` by about 0.08 cycles per day. If fewer than 10 values
        are available for the fit, a copy of `values`.
    """
    # Only fit to very low frequencies to avoid polynomial extrapolation issues
    f_fit_max = 0.05  # Only fit polynomial to frequencies below 0.05 cpd
    f_transition = 0.08  # Blend to pure smoothing by 0.08 cpd

    wn_mesh, freq_mesh = np.meshgrid(wn_coord, freq_abs, indexing="ij")
    valid = (freq_mesh > 0) & (freq_mesh <= f_fit_max) & np.isfinite(values) & (values > 0)
    if valid.sum() < 10:
        # Not enough points, just return smoothed
        return values.copy()

    # Use simpler polynomial (degree 2 or less) to avoid overfitting
    poly_bg = _fit_log_polynomial(
        values, wn_mesh / np.max(np.abs(wn_coord)), freq_mesh / f_fit_max, valid, min(poly_degree, 2)
    )

    # Blend: polynomial at very low freq, transition to smoothed; the weights are
    # smoothed in frequency to avoid sharp transitions
    weights = np.clip((freq_mesh - f_fit_max) / (f_transition - f_fit_max), 0, 1)
    weights = gaussian_filter1d(weights, sigma=2, axis=-1)
    return (1 - weights) * poly_bg + weights * values


def resolveWavesHayashi(varfft: xr.DataArray, nDayWin: int, spd: int) -> xr.DataArray:
    """Convert a space-time Fourier transform to power ordered by propagation direction.

    This is a translation of the reordering in NCL's ``wkSpaceTime``, after
    Hayashi (1971).

    Parameters
    ----------
    varfft : xarray.DataArray
        Complex Fourier coefficients of a real field, in the order returned by
        ``numpy.fft``, for example from ``numpy.fft.fft2`` over longitude and
        time. The last two dimensions must be ``wavenumber`` and ``frequency``,
        in that order, and every dimension needs a coordinate.
    nDayWin : int
        Length in days of the segment that was transformed.
    spd : int
        Samples per day. Not used, because the number of frequencies is taken
        from `varfft`; kept so that existing calls still work.

    Returns
    -------
    xarray.DataArray
        The power, ``abs(varfft)**2``, with the dimensions of `varfft`. The
        ``wavenumber`` coordinate runs from -M//2 to M//2, where M is the
        number of wavenumbers of `varfft`, and the ``frequency`` coordinate, in
        cycles per day, from -N//2 to N//2 cycles per segment, where N is the
        number of frequencies of `varfft`. When M or N is even, that dimension
        is one longer than in `varfft`, because the Nyquist value is at both
        ends.

    Raises
    ------
    ValueError
        If `varfft` does not have exactly one coordinate for each dimension.

    Notes
    -----
    In the result, eastward waves have wavenumber and frequency of the same
    sign, and westward waves have opposite signs. The result is symmetric
    about the origin.

    ``numpy.fft`` places a wave exp(i(kx + wt)), which propagates westward for
    positive k and w, at positive wavenumber and frequency. The wavenumber of
    the transform is therefore not the eastward or westward wavenumber, and
    ``numpy.fft.fftshift`` does not give the propagation direction.

    Only the non-negative wavenumbers of `varfft` are read; the others are
    redundant for a real field.

    References
    ----------
    Hayashi, Y., 1971: A generalized method of resolving disturbances into
    progressive and retrogressive waves by space Fourier and time
    cross-spectral analyses. J. Meteor. Soc. Japan, 49, 125-128.
    """
    # -------------------------------------------------------------
    # Special reordering to resolve the Progressive and Retrogressive waves
    # Reference: Hayashi, Y.
    #    A Generalized Method of Resolving Disturbances into
    #    Progressive and Retrogressive Waves by Space and
    #    Fourier and Time Cross-Spectral Analysis
    #    J. Meteor. Soc. Japan, 1971, 49: 125-128.
    # -------------------------------------------------------------

    # in NCL varfft is dimensioned (2,mlon,nSampWin), but the first dim doesn't matter b/c python supports complex numbers.
    #
    # Create array PEE(NL+1,NT+1) which contains the (real) power spectrum.
    # all the following assume indexing starting with 0
    # In this array (PEE), the negative wavenumbers will be from pn=0 to NL/2-1 (left).
    # The positive wavenumbers will be for pn=NL/2+1 to NL (right).
    # Negative frequencies will be from pt=0 to NT/2-1 (left).
    # Positive frequencies will be from pt=NT/2+1 to NT  (right).
    # Information about zonal mean will be for pn=NL/2 (middle).
    # Information about time mean will be for pt=NT/2 (middle).
    # Information about the Nyquist Frequency is at pt=0 and pt=NT
    #

    # In PEE, define the
    # WESTWARD waves to be either
    #          positive frequency and negative wavenumber
    #          OR
    #          negative freq and positive wavenumber.
    # EASTWARD waves are either positive freq and positive wavenumber
    #          OR negative freq and negative wavenumber.

    # Note that frequencies are returned from fftpack are ordered like so
    #    input_time_pos [ 0    1   2    3     4      5    6   7  ]
    #    ouput_fft_coef [mean 1/7 2/7  3/7 nyquist -3/7 -2/7 -1/7]
    #                    mean,pos freq to nyq,neg freq hi to lo
    #
    # Rearrange the coef array to give you power array of freq and wave number east/west
    # Note east/west wave number *NOT* eq to fft wavenumber see Hayashi '71
    # Hence, NCL's 'cfftf_frq_reorder' can *not* be used.
    # BPM: This goes for np.fft.fftshift
    #
    # For ffts that return the coefficients as described above, here is the algorithm
    # coeff array varfft(2,n,t)   dimensioned (2,0:numlon-1,0:numtim-1)
    # new space/time pee(2,pn,pt) dimensioned (2,0:numlon  ,0:numtim  )
    #
    # NOTE: one larger in both freq/space dims
    # the initial index of 2 is for the real (indx 0) and imag (indx 1) parts of the array
    #
    #
    #    if  |  0 <= pn <= numlon/2-1    then    | numlon/2 <= n <= 1
    #        |  0 <= pt < numtim/2-1             | numtim/2 <= t <= numtim-1
    #
    #    if  |  0         <= pn <= numlon/2-1    then    | numlon/2 <= n <= 1
    #        |  numtime/2 <= pt <= numtim                | 0        <= t <= numtim/2
    #
    #    if  |  numlon/2  <= pn <= numlon    then    | 0  <= n <= numlon/2
    #        |  0         <= pt <= numtim/2          | numtim/2 <= t <= 0
    #
    #    if  |  numlon/2   <= pn <= numlon    then    | 0        <= n <= numlon/2
    #        |  numtim/2+1 <= pt <= numtim            | numtim-1 <= t <= numtim/2

    # local variables : dimvf, numlon, N, varspacetime, pee, wave, freq

    logger.debug(f"[Hayashi] nDayWin: {nDayWin}, spd: {spd}")
    dimnames = varfft.dims
    mlon = len(varfft["wavenumber"])  # number of longitudes = numer of wavenumbers
    logger.debug(f"[Hayashi] input dims is {dimnames}, {varfft.shape}, dtype {varfft.dtype}")
    if len(dimnames) != len(varfft.coords):
        logger.error("The size of varfft.coords is incorrect.")
        raise ValueError("STOP")

    # this is a reordering, use Ellipsis to allow arbitrary number of dimensions,
    # but we insist that the wavenumber and frequency dims are rightmost.
    # Create the real power spectrum pee = sqrt(real^2+imag^2)^2;
    # only the non-negative fft wavenumbers are needed.
    pee = np.abs(varfft.values[..., : mlon // 2 + 1, :]) ** 2
    pee, wave, nfreq = _hayashi_reorder(pee)
    # add meta data for use upon return
    odims = list(dimnames)
    odims[-2] = "wavenumber"
    odims[-1] = "frequency"
    ocoords = {c: varfft[c] for c in varfft.coords if c not in ("wavenumber", "frequency")}
    ocoords["wavenumber"] = wave
    ocoords["frequency"] = nfreq / nDayWin
    return xr.DataArray(pee, dims=odims, coords=ocoords)


def _hayashi_reorder(power):
    """Reorder power from fft order to propagation direction.

    Parameters
    ----------
    power : numpy.ndarray
        Power (real), in ``numpy.fft`` order. The two last axes are the
        wavenumber, with the non-negative wavenumbers 0 to M//2 only (as from
        ``rfft``, or the first M//2 + 1 of ``fft``), and the frequency, with
        all N frequencies.

    Returns
    -------
    power : numpy.ndarray
        The reordered power, with wavenumbers -M//2 to M//2 and frequencies
        -N//2 to N//2 on the two last axes. For an even M or N the Nyquist
        value is at both ends; for an odd one there is no Nyquist value.
    wavenumber : numpy.ndarray
        The wavenumbers, -M//2 to M//2.
    frequency : numpy.ndarray
        The frequencies, -N//2 to N//2, in cycles per segment.

    See Also
    --------
    resolveWavesHayashi : describes the convention.
    """
    kmax = power.shape[-2] - 1
    N = power.shape[-1]
    nfreq = np.arange(-(N // 2), N // 2 + 1)
    # negative wavenumbers (westward for positive frequency): fft (k, w) -> (-k, w)
    west = power[..., kmax:0:-1, :][..., nfreq % N]
    # positive wavenumbers (eastward for positive frequency): fft (k, -w) -> (k, w)
    east = power[..., (-nfreq) % N]
    return np.concatenate([west, east], axis=-2), np.arange(-kmax, kmax + 1), nfreq


def split_hann_taper(series_length, fraction):
    """Weights of a split cosine bell (Hann) taper.

    Parameters
    ----------
    series_length : int
        Number of points in the series to taper.
    fraction : float
        Fraction of the series to taper, half of it at each end. With 0 there
        is no taper, and with 1.0 the taper is a full Hann window.

    Returns
    -------
    numpy.ndarray
        Weights of length `series_length`. They rise from 0 at each end to 1,
        and are 1 over the untapered middle of the series.

    Notes
    -----
    The two ends are the two halves of ``numpy.hanning(n)``, where n is
    ``fraction * series_length`` rounded to an integer. If fewer than two
    points would be tapered, all weights are 1.

    The weights taper a series to zero. To taper a series ``X`` to its mean,
    use ``(X - X.mean()) * weights + X.mean()``.

    NCL's ``taper`` is also a split cosine bell, but its weights differ
    slightly from these.

    Examples
    --------
    >>> split_hann_taper(10, 0.4)
    array([0.  , 0.75, 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 0.75, 0.  ])
    """
    npts = int(np.rint(fraction * series_length))  # total size of taper
    half = npts // 2  # points tapered at each end
    series_taper = np.ones(series_length)
    if half:  # fraction of 0 (or less than 2 points) is no taper
        taper = np.hanning(npts)
        series_taper[:half] = taper[:half]
        series_taper[-half:] = taper[-half:]
    return series_taper


def spacetime_power(
    data,
    segsize=96,
    noverlap=60,
    spd=1,
    latitude_bounds=None,
    dosymmetries=False,
    rmvLowFrq=False,
    lataggreg='sum',
    regional=False,
    lon_taper=None,
    time_taper=0.1,
):
    """Wavenumber-frequency power spectrum, following Wheeler and Kiladis (1999).

    The data is divided into overlapping segments in time. Each segment is
    Fourier transformed in longitude and time at every latitude, and the power
    is averaged over the segments and combined over the latitudes. The method
    follows NCL's ``wkSpaceTime``.

    Parameters
    ----------
    data : xarray.DataArray
        Data with dimensions named ``time``, ``lat`` and ``lon``, in any order.
        It must be evenly sampled in time (the time coordinate is not used),
        have no missing values, and be in memory.
    segsize : int, default 96
        Length of each segment, in days.
    noverlap : int, default 60
        Overlap between one segment and the next, in days. It must be less
        than `segsize`.
    spd : int, default 1
        Sampling rate of `data`, in samples per day (1 for daily data, 4 for
        6-hourly data).
    latitude_bounds : pair of float, optional
        ``(south, north)``. Only the latitudes between them, inclusive, are
        used. The default is to use all latitudes.
    dosymmetries : bool, default False
        If True, return the spectra of the parts of the data that are
        symmetric and antisymmetric about the equator, along a ``component``
        dimension. The latitudes used must be symmetric about the equator.
    rmvLowFrq : bool, default False
        If True, remove periods longer than one segment (frequencies lower
        than ``1 / segsize`` cycles per day) from the whole record before it
        is divided into segments.
    lataggreg : {'sum', 'mean'}, default 'sum'
        How to combine the spectra of the latitudes. NCL uses the sum; the
        mean does not depend on the number of latitudes.
    regional : bool, default False
        If True, the data covers only part of a latitude circle (120 degrees
        of longitude, for example). The data is treated as a global field that
        is zero outside the domain: it is zero-padded in longitude to the full
        circle before the transform, so that the wavenumber coordinate is the
        planetary wavenumber, as for global data. With ``lon_taper=1.0`` this
        is the localized spectrum of Dias et al. (2013) and Dias and Kiladis
        (2014). The resolution is still 360 / (extent in degrees) wavenumbers
        (3 for 120 degrees), so neighbouring wavenumbers are not independent.
        The longitudes must be evenly spaced, in degrees, with a spacing that
        divides 360. With the default, the data is taken to span the full
        circle, and the wavenumber coordinate counts cycles per domain.
    lon_taper : float, optional
        Fraction of the longitude points to taper toward zero with a split
        cosine bell, half at each end; 1.0 is a full Hann window. A regional
        domain is not periodic in longitude, and tapering reduces the leakage
        across wavenumbers that results. Tapering lowers the total power. The
        default is no taper.
    time_taper : float, default 0.1
        Fraction of each segment to taper in time with a split cosine bell,
        half at each end. The default follows NCL. 1.0 is a full Hann window,
        as used together with ``lon_taper=1.0`` by Dias and Kiladis (2014).

    Returns
    -------
    xarray.DataArray
        The power, with dimensions (``wavenumber``, ``frequency``), or
        (``component``, ``wavenumber``, ``frequency``) if `dosymmetries` is
        True; ``component`` is then 'symmetric' or 'antisymmetric'.

        ``wavenumber`` runs from -M//2 to M//2, where M is the number of
        longitudes (of the full circle, if `regional` is True). ``frequency``
        is in cycles per day and runs from ``-spd / 2`` to ``spd / 2`` in steps
        of ``1 / segsize``. Eastward waves have wavenumber and frequency of the
        same sign, and the spectrum is symmetric about the origin.

    Raises
    ------
    ValueError
        If the data has missing values or fewer time steps than one segment,
        if `noverlap` is not less than `segsize`, if no latitude lies within
        `latitude_bounds`, if `lataggreg` is not 'sum' or 'mean', or if
        `regional` is True and the longitudes are not as described above.

    See Also
    --------
    smooth_wavefreq : estimate the background from the result.
    genDispersionCurves : dispersion curves to draw on the spectrum.

    Notes
    -----
    The steps are:

    1. Select the latitudes within `latitude_bounds`.
    2. If `rmvLowFrq` is True, remove the linear trend of the whole record
       (keeping its mean, as NCL does) and then the low frequencies, with
       `rmvAnnualCycle`.
    3. If `dosymmetries` is True, replace the data by its symmetric and
       antisymmetric parts, with `decompose2SymAsym`.
    4. For each segment: remove its mean and linear trend, taper it in time
       (and in longitude, if `lon_taper` is given), Fourier transform it in
       longitude and time, and take the squared magnitude.
    5. Average the power over the segments.
    6. Reorder the power by propagation direction, after Hayashi (1971); see
       `resolveWavesHayashi`.
    7. Combine the latitudes with `lataggreg`. With `dosymmetries`, the
       southern latitudes give the symmetric component and the northern ones
       the antisymmetric component, each multiplied by 2 because it comes from
       one hemisphere.

    The transform is divided by the number of longitudes and by the number of
    time steps in a segment. The power summed over all wavenumbers and
    frequencies of the transform is then the mean square of the tapered
    segments. In the result, the Nyquist wavenumber and the Nyquist frequency
    each appear at both ends of their dimension when the number of longitudes
    or of time steps per segment is even.

    The result is the "raw" spectrum. The usual next step is to estimate a
    smooth background from it and divide the raw spectrum by the background.

    References
    ----------
    Wheeler, M., and G. N. Kiladis, 1999: Convectively coupled equatorial
    waves: Analysis of clouds and temperature in the wavenumber-frequency
    domain. J. Atmos. Sci., 56, 374-399.

    Hayashi, Y., 1971: A generalized method of resolving disturbances into
    progressive and retrogressive waves by space Fourier and time
    cross-spectral analyses. J. Meteor. Soc. Japan, 49, 125-128.

    Dias, J., S. Leroux, S. N. Tulich, and G. N. Kiladis, 2013: How systematic
    is organized tropical convection within the MJO? Geophys. Res. Lett., 40,
    1420-1425, doi:10.1002/grl.50308.

    Dias, J., and G. N. Kiladis, 2014: Influence of the basic state zonal flow
    on convectively coupled equatorial waves. Geophys. Res. Lett., 41,
    6904-6913, doi:10.1002/2014GL061476.

    Examples
    --------
    Twice-daily data, with the symmetric and antisymmetric spectra normalized
    by a smoothed background:

    >>> power = spacetime_power(
    ...     olr, segsize=96, noverlap=60, spd=2, latitude_bounds=(-15, 15),
    ...     dosymmetries=True, rmvLowFrq=True,
    ... )
    >>> background = smooth_wavefreq(power.mean("component"), nsmooth=50, freq_name="frequency")
    >>> symmetric = (power / background).sel(component="symmetric")
    """

    # everything below works on (time, lat, lon), by axis number
    data = data.transpose("time", "lat", "lon")
    if data.isnull().any():
        raise ValueError(
            "spacetime_power cannot handle missing values; fill or interpolate them first."
        )

    # convert from days to time steps
    segsize = spd*segsize
    noverlap = spd*noverlap

    if regional:
        dlon = np.diff(data["lon"].values)
        n_circle = int(round(360 / abs(dlon[0])))  # longitudes in a full circle
        if (
            not np.allclose(dlon, dlon[0])
            or not np.isclose(n_circle * abs(dlon[0]), 360)
            or data.sizes["lon"] > n_circle
        ):
            raise ValueError(
                "regional=True needs evenly spaced longitudes in degrees, with a spacing that "
                f"divides 360 and at most one full circle; got spacing {dlon.min()} to "
                f"{dlon.max()} and {data.sizes['lon']} points"
            )

    if latitude_bounds is not None:
        slat, nlat = sorted(latitude_bounds)
        # sort so the slice also works for latitudes ordered north to south
        data = data.sortby("lat").sel(lat=slice(slat, nlat))
        if data.sizes["lat"] == 0:
            raise ValueError(f"No latitudes between {slat} and {nlat}.")
        logger.info(f"Data reduced by latitude bounds. Size is {data.sizes}")

    # "Remove dominant signals"

    # filter low-frequencies
    if rmvLowFrq:
        # "detrend" the data (uses scipy.signal.detrend), but keep the mean, as NCL does.
        # Only needed for the filter: without it, the linear detrend of each segment
        # (below) removes any linear trend anyway.
        xmean = data.mean(dim="time")
        xdetr = detrend(data.values, axis=0, type="linear")
        xdetr = xr.DataArray(xdetr, dims=data.dims, coords=data.coords)
        xdetr += xmean  # put the mean back in
        # --> Tested and confirmed that this approach gives same answer as NCL
        # segsize is in time steps here, so this is 1 / (segment length in days)
        data = rmvAnnualCycle(xdetr, spd, spd / segsize)
        # --> Tested and confirmed that this function gives same answer as NCL

    lon_size = data.sizes["lon"]
    if dosymmetries:
        data = decompose2SymAsym(data)
    # testing: pass -- Gets the same result as NCL.

    # 2. Overlapping segments. WK99 use 96-day segments and recommend "2-month" overlap.
    stride = segsize - noverlap
    if stride <= 0:
        raise ValueError(
            f"Inconsistent segsize and noverlap: the stride is {stride} time steps, but must be > 0."
        )
    starts = range(0, data.sizes["time"] - segsize + 1, stride)
    if len(starts) == 0:
        raise ValueError(
            f"The data has {data.sizes['time']} time steps, fewer than one segment ({segsize})."
        )
    logger.debug(f"[spacetime_power] {len(starts)} segments of {segsize} time steps")

    # 3. Taper in time to make the signal periodic, as required for FFT.
    # Each segment has its mean removed (by the detrend), so a taper going to 0
    # is equivalent to a taper going to the mean.
    taper = split_hann_taper(segsize, time_taper)[:, np.newaxis, np.newaxis]  # default 0.1 is close to NCL's 10% taper
    if lon_taper:
        taper = taper * split_hann_taper(lon_size, lon_taper)

    # n_wave > lon_size zero-pads in longitude (regional=True)
    n_wave = n_circle if regional else lon_size

    # 4. One segment at a time: detrend, taper, transform, and accumulate the power,
    # so memory use does not grow with the number of segments.
    # The data is real, so the transform in longitude only needs the non-negative
    # wavenumbers (rfft); these are all that the Hayashi reordering uses.
    x = data.values
    power = 0.0
    for start in starts:
        seg = detrend(x[start : start + segsize], axis=0, type="linear") * taper
        z = np.fft.rfft2(seg, s=(segsize, n_wave), axes=(0, 2))  # (frequency, lat, wavenumber)
        power = power + (z.real**2 + z.imag**2)
    # mean over segments, and normalize the transform by the dimension sizes
    power = power / (len(starts) * (n_wave * segsize) ** 2)

    # NOTE: with this normalization, the power spectral density should
    #       be calculated as power * dlon * dt * lon_size * segsize
    #       where dt = 1/spd, so dt*segsize=[length of segment in time]
    #       and dlon = lon[1]-lon[0] (= size of longitude dimension in degrees)
    #       _When only the positive frequencies are used, also multiply by 2._
    # AND: the integral of the power spectral density is then equal to the variance
    #      of the tapered segments; for suitably large segsize, the tapering
    #      shouldn't matter much. (see scripts/parseval_test.py)

    # 5. The FFT is returned in ``standard order``, with negative frequencies in the
    # second half of the array. The usual np.fft.fftshift is INCORRECT TO GET THE
    # PROPAGATION DIRECTION OF ZONAL WAVES (it ends up opposite in wavenumber), so
    # apply the reordering per Hayashi to get the correct wave propagation convention.
    power, wave, nfreq = _hayashi_reorder(np.moveaxis(power, 0, -1))
    z_pee = xr.DataArray(
        power,
        dims=("lat", "wavenumber", "frequency"),
        coords={"lat": data["lat"], "wavenumber": wave, "frequency": nfreq * spd / segsize},
    )

    # combine over latitude
    # OUTPUT DEPENDS ON SYMMETRIES
    if dosymmetries:
        # multipy by 2 b/c we only used one hemisphere
        z_symmetric = 2.0 * z_pee.isel(lat=z_pee.lat < 0)
        z_symmetric = _apply_lat_aggregation(z_symmetric, lataggreg)
        z_symmetric.name = "power"
        z_antisymmetric = 2.0 * z_pee.isel(lat=z_pee.lat > 0)
        z_antisymmetric = _apply_lat_aggregation(z_antisymmetric, lataggreg)
        z_antisymmetric.name = "power"
        z_final = xr.concat([z_symmetric, z_antisymmetric], "component")
        z_final = z_final.assign_coords({"component": ["symmetric", "antisymmetric"]})
    else:
        z_final = _apply_lat_aggregation(z_pee, lataggreg)
    return z_final

def _apply_lat_aggregation(d, lataggreg):
    """Combine the latitudes of `d` with the sum or the mean.

    Parameters
    ----------
    d : xarray.DataArray
        Array with a ``lat`` dimension.
    lataggreg : {'sum', 'mean'}
        The operation.

    Returns
    -------
    xarray.DataArray
        `d` reduced over ``lat``.
    """
    if lataggreg == 'sum':
        r = d.sum(dim='lat')
    elif lataggreg == 'mean':
        r = d.mean(dim='lat')
    else:
        raise ValueError(f"lataggreg set to {lataggreg}, must be `mean` or `sum`")
    return r


def genDispersionCurves(nWaveType=6, nPlanetaryWave=50, rlat=0, Ahe=(50, 25, 12)):
    """Shallow-water dispersion curves of equatorial waves.

    The curves are meant to be drawn on a wavenumber-frequency spectrum. The
    function closely follows NCL's ``genDispersionCurves``.

    Parameters
    ----------
    nWaveType : int, default 6
        Number of wave types to compute, in the order given in the Notes.
    nPlanetaryWave : int, default 50
        Number of wavenumbers, evenly spaced from 20 to -20.
    rlat : float, default 0
        Latitude, in radians.
    Ahe : sequence of float, default (50, 25, 12)
        Equivalent depths, in meters.

    Returns
    -------
    Afreq : numpy.ndarray
        Frequency in cycles per day, with shape
        (`nWaveType`, ``len(Ahe)``, `nPlanetaryWave`). It is NaN where a wave
        has no solution at a wavenumber.
    Apzwn : numpy.ndarray
        Zonal wavenumber, with the same shape.

    Notes
    -----
    The wave types, along the first dimension, are

    0. mixed Rossby-gravity (MRG) wave; zero and negative wavenumbers only
    1. n = 0 eastward inertia-gravity (EIG) wave; zero and positive
       wavenumbers only
    2. n = 2 inertia-gravity (IG) wave
    3. n = 1 equatorial Rossby (ER) wave; negative wavenumbers only
    4. Kelvin wave
    5. n = 1 inertia-gravity (IG) wave

    Waves 0 to 2 are antisymmetric about the equator and waves 3 to 5 are
    symmetric. The second dimension follows the order of `Ahe`.

    The Kelvin curve is given at all wavenumbers; at negative wavenumbers its
    frequency is negative.

    Examples
    --------
    >>> freq, wavenumber = genDispersionCurves()
    >>> for wave in (3, 4, 5):  # the symmetric waves
    ...     for depth in range(3):
    ...         ax.plot(wavenumber[wave, depth], freq[wave, depth])
    """
    nEquivDepth = len(Ahe)  # this was an input originally, but I don't know why.
    pi = np.pi
    # U     = 0.0   # NOT USED, so Commented
    # Un    = 0.0   # since Un = U*T/L  # NOT USED, so Commented
    ll = 2.0 * pi * radius * np.cos(np.abs(rlat))
    Beta = 2.0 * omega * np.cos(np.abs(rlat)) / radius
    fillval = np.nan  # where a wave has no solution at a wavenumber

    # NOTE: original code used a variable called del,
    #       I just replace that with `dell` because `del` is a python keyword.

    # Initialize the output arrays
    Afreq = np.empty((nWaveType, nEquivDepth, nPlanetaryWave))
    Apzwn = np.empty((nWaveType, nEquivDepth, nPlanetaryWave))

    for ww in range(1, nWaveType + 1):
        for ed, he in enumerate(Ahe):
            # this loops through the specified equivalent depths
            # ed provides index to fill in output array, while
            # he is the current equivalent depth
            # T = 1./np.sqrt(Beta)*(g*he)**(0.25) This is close to pre-factor of the dispersion relation, but is not used.
            c = np.sqrt(g * he)  # phase speed

            for wn in range(1, nPlanetaryWave + 1):
                s = -20.0 * (wn - 1) * 2.0 / (nPlanetaryWave - 1) + 20.0
                k = 2.0 * np.pi * s / ll

                # Anti-symmetric curves
                if ww == 1:  # MRG wave
                    if k < 0:
                        dell = np.sqrt(1.0 + (4.0 * Beta) / (k**2 * c))
                        deif = k * c * (0.5 - 0.5 * dell)

                    if k == 0:
                        deif = np.sqrt(c * Beta)

                    if k > 0:
                        deif = fillval

                if ww == 2:  # n=0 IG wave
                    if k < 0:
                        deif = fillval

                    if k == 0:
                        deif = np.sqrt(c * Beta)

                    if k > 0:
                        dell = np.sqrt(1.0 + (4.0 * Beta) / (k**2 * c))
                        deif = k * c * (0.5 + 0.5 * dell)

                if ww == 3:  # n=2 IG wave
                    n = 2.0
                    dell = Beta * c
                    deif = np.sqrt((2.0 * n + 1.0) * dell + (g * he) * k**2)
                    # do some corrections to the above calculated frequency.......
                    for i in range(1, 5 + 1):
                        deif = np.sqrt(
                            (2.0 * n + 1.0) * dell
                            + (g * he) * k**2
                            + g * he * Beta * k / deif
                        )

                # symmetric curves
                if ww == 4:  # n=1 ER wave
                    n = 1.0
                    if k < 0.0:
                        dell = (Beta / c) * (2.0 * n + 1.0)
                        deif = -Beta * k / (k**2 + dell)
                    else:
                        deif = fillval

                if ww == 5:  # Kelvin wave
                    deif = k * c

                if ww == 6:  # n=1 IG wave
                    n = 1.0
                    dell = Beta * c
                    deif = np.sqrt((2.0 * n + 1.0) * dell + (g * he) * k**2)
                    # do some corrections to the above calculated frequency
                    for i in range(1, 5 + 1):
                        deif = np.sqrt(
                            (2.0 * n + 1.0) * dell
                            + (g * he) * k**2
                            + g * he * Beta * k / deif
                        )

                # ed is already 0-based (from enumerate), unlike ww and wn
                Apzwn[ww - 1, ed, wn - 1] = s
                # [rad/s] -> cycles per day (U = 0, so no Doppler shift k*U)
                Afreq[ww - 1, ed, wn - 1] = deif * 86400.0 / (2.0 * pi)
    return Afreq, Apzwn


def get_params(lat, radius=radius, omega=omega):
    """Latitude in radians, length of the latitude circle, and beta.

    Parameters
    ----------
    lat : float
        Latitude, in degrees.
    radius : float, optional
        Radius of the planet, in meters. The default is the Earth's.
    omega : float, optional
        Angular velocity of the planet, in radians per second. The default is
        the Earth's.

    Returns
    -------
    latr : float
        Absolute value of the latitude, in radians.
    perimeter : float
        Length of the latitude circle, in meters.
    beta : float
        ``2 * omega * cos(lat) / radius``, in 1/(m s).
    """
    pi = np.pi
    latr = np.radians(np.absolute(lat))
    perimeter = 2.0 * pi * radius * np.cos(latr)  # meters around latitude
    beta = 2.0 * omega * np.cos(latr) / radius
    return latr, perimeter, beta


def get_dispersion_curves(
    wavenumber_dim, dispersion_relation, lat, min_edepth, max_edepth
):
    """Dispersion curves of one wave for two equivalent depths.

    Parameters
    ----------
    wavenumber_dim : array-like
        Zonal wavenumbers, 1-D.
    dispersion_relation : callable
        Function of (latitude, wavenumber, equivalent depth) that returns the
        frequency, such as `kelvin_wave_dispersion`.
    lat : float
        Latitude, in degrees.
    min_edepth, max_edepth : float
        The two equivalent depths, in meters.

    Returns
    -------
    f1, f2 : xarray.DataArray
        Frequency at each wavenumber for `min_edepth` and for `max_edepth`,
        with the dimension ``wavenumber``.
    """
    wavenumber_array = xr.DataArray(wavenumber_dim, dims=["wavenumber"])
    f1 = dispersion_relation(lat, wavenumber_array, min_edepth)
    f2 = dispersion_relation(lat, wavenumber_array, max_edepth)
    return f1, f2


def kelvin_wave_dispersion(latitude, wavenumber, equivalent_depth):
    """Frequency of the Kelvin wave.

    Parameters
    ----------
    latitude : float
        Latitude, in degrees.
    wavenumber : array-like
        Zonal wavenumber: the number of waves around the latitude circle.
    equivalent_depth : float
        Equivalent depth, in meters.

    Returns
    -------
    array-like
        Frequency in cycles per day, of the same type as `wavenumber`. It has
        the sign of the wavenumber, which is eastward propagation.

    Notes
    -----
    The angular frequency is ``c * k``, where ``c = sqrt(g * equivalent_depth)``
    and k is the wavenumber in radians per meter.
    """
    latr, perimeter, beta = get_params(latitude)
    # When wavenumber is an array, k & angular_frequency are arrays
    k = 2.0 * np.pi * wavenumber / perimeter  # wavenumber in [rad m^{-1}]
    angular_frequency = np.sqrt(g * equivalent_depth) * k  # [rad s^{-1}]
    with np.errstate(divide="ignore", invalid="ignore"):
        period = (2.0 * np.pi) / (angular_frequency * 86400.0)
    frequency = 1 / period  # cycles per day
    return frequency


def eq_rossby_wave_dispersion(latitude, wavenumber, equivalent_depth):
    """Frequency of the n = 1 equatorial Rossby wave.

    Parameters
    ----------
    latitude : float
        Latitude, in degrees.
    wavenumber : array-like
        Zonal wavenumber: the number of waves around the latitude circle.
    equivalent_depth : float
        Equivalent depth, in meters.

    Returns
    -------
    array-like
        Frequency in cycles per day, of the same type as `wavenumber`. It is
        positive at negative wavenumbers (westward propagation) and NaN at
        zero and positive wavenumbers.

    Notes
    -----
    The angular frequency is ``-beta * k / (k**2 + (2 * n + 1) * beta / c)``
    with n = 1, where ``c = sqrt(g * equivalent_depth)`` and k is the
    wavenumber in radians per meter.

    In Gehne's code (``tropical_diagnostics``), a solver finds the roots of
    another dispersion relation, with reference to Wheeler and Nguyen (their
    equation 13). It is not clear whether that is because they use the
    primitive equations rather than the shallow-water equations.
    """
    n = 1.0  # This should probably actually be an integer
    latr, perimeter, beta = get_params(latitude)
    k = 2.0 * np.pi * wavenumber / perimeter  # wavenumber in [rad m^{-1}]
    c = np.sqrt(g * equivalent_depth)  # phase speed, m/s
    angular_frequency = (-1 * beta * k) / (
        k * k + ((2 * n + 1) * beta) / c
    )  # [rad s^{-1}]
    period = (2.0 * np.pi) / (angular_frequency * 86400.0)
    frequency = 1 / period  # cycles per day
    return xr.where(k < 0, frequency, np.nan)


def mrg_wave_dispersion(latitude, wavenumber, equivalent_depth):
    """Frequency of the mixed Rossby-gravity (MRG) wave.

    Parameters
    ----------
    latitude : float
        Latitude, in degrees.
    wavenumber : array-like
        Zonal wavenumber: the number of waves around the latitude circle.
    equivalent_depth : float
        Equivalent depth, in meters.

    Returns
    -------
    array-like
        Frequency in cycles per day, of the same type as `wavenumber`. It is
        positive at negative wavenumbers (westward propagation) and negative
        at positive wavenumbers, which is the same westward wave. It is NaN at
        wavenumber zero.

    Notes
    -----
    The angular frequency is ``0.5 * c * k * (1 - sqrt(1 + 4 * beta / (k**2 * c)))``,
    where ``c = sqrt(g * equivalent_depth)`` and k is the wavenumber in radians
    per meter. This is one of the two roots of the n = 0 solution; the other,
    with a plus sign in front of the square root, is the eastward
    inertia-gravity (EIG) wave.
    """
    # note: the dispersion is nearly identical to eig0
    # because they are the positive and negative roots for the n=0
    # solution.
    latr, perimeter, beta = get_params(latitude)
    k = 2.0 * np.pi * wavenumber / perimeter  # wavenumber in [rad m^{-1}]
    c = np.sqrt(g * equivalent_depth)
    angular_frequency = 0.5 * c * k * (1 - np.sqrt(1 + (4 * beta / (k**2 * c))))
    # ..............................^................................
    # change to + for the eastward IG0 wave.
    period = (2 * np.pi) / (angular_frequency * 86400)
    frequency = 1 / period
    return frequency  # xr.where(k<0,frequency, np.nan)


def _dispersion_band_mask(
    wavenumber_dim,
    frequency_dim,
    dispersion_relation,
    natural_direction,
    direction,
    wavenum_range,
    period_range=None,
    edepth_range=(8, 90),
    lat=0,
):
    """Mask of the region between two dispersion curves of one wave.

    Parameters
    ----------
    wavenumber_dim, frequency_dim : xarray.DataArray
        The wavenumber and frequency coordinates, each 1-D.
    dispersion_relation : callable
        Function of (latitude, wavenumber, equivalent depth) that returns the
        frequency in cycles per day.
    natural_direction : {'eastward', 'westward'}
        Direction in which the wave propagates according to
        `dispersion_relation`.
    direction : {'eastward', 'westward', 'both'}
        Direction to select.
    wavenum_range : pair of float
        Smallest and largest absolute wavenumber.
    period_range : pair of float, optional
        Shortest and longest period, in days. The default is no limit.
    edepth_range : pair of float, default (8, 90)
        Equivalent depths of the two curves, in meters.
    lat : float, default 0
        Latitude, in degrees.

    Returns
    -------
    xarray.DataArray
        1 inside the region and 0 outside.

    Raises
    ------
    ValueError
        If `direction` is not one of the three values.

    See Also
    --------
    kelvin_wave_mask : describes the conventions.
    """
    if direction not in ("eastward", "westward", "both"):
        raise ValueError(f"direction must be 'eastward', 'westward' or 'both'; got {direction!r}")
    wn, freq = xr.broadcast(wavenumber_dim, frequency_dim)

    def band(k, f):
        # between the dispersion curves for the two equivalent depths
        f1, f2 = (dispersion_relation(lat, k, edepth) for edepth in edepth_range)
        return (f > np.minimum(f1, f2)) & (f < np.maximum(f1, f2))

    # Each region is paired with its image under (k, f) -> (-k, -f), which is the
    # same wave: the spectrum is symmetric about the origin.
    mask = xr.zeros_like(wn, dtype=bool)
    if direction in (natural_direction, "both"):
        mask = mask | band(wn, freq) | band(-wn, -freq)
    if direction != natural_direction:  # the mirror image in wavenumber
        mask = mask | band(-wn, freq) | band(wn, -freq)
    mask = mask & (np.abs(wn) >= wavenum_range[0]) & (np.abs(wn) <= wavenum_range[1])
    if period_range is not None:
        mask = mask & (np.abs(freq) >= 1 / period_range[1]) & (np.abs(freq) <= 1 / period_range[0])
    return mask.astype(int)


def kelvin_wave_mask(wavenumber_dim, frequency_dim, direction="eastward"):
    """Mask of the Kelvin-wave region of a wavenumber-frequency spectrum.

    The region lies between the Kelvin-wave dispersion curves for equivalent
    depths of 8 m and 90 m, at wavenumbers 1 to 14 and periods of 2.5 to 20
    days.

    Parameters
    ----------
    wavenumber_dim : xarray.DataArray
        The wavenumber coordinate of the spectrum, such as ``power.wavenumber``.
    frequency_dim : xarray.DataArray
        The frequency coordinate of the spectrum, in cycles per day, such as
        ``power.frequency``.
    direction : {'eastward', 'westward', 'both'}, default 'eastward'
        Propagation direction to select. Kelvin waves propagate eastward.
        'westward' selects the mirror image of the region in wavenumber, where
        there are no Kelvin waves, for comparison; 'both' selects the two.

    Returns
    -------
    xarray.DataArray
        1 inside the region and 0 outside, with the dimensions and coordinates
        of the two inputs.

    Raises
    ------
    ValueError
        If `direction` is not 'eastward', 'westward' or 'both'.

    Notes
    -----
    The mask uses the convention of `spacetime_power`: eastward waves have
    wavenumber and frequency of the same sign. Like the spectrum, the mask is
    symmetric about the origin: a region at (k, f) is repeated at (-k, -f),
    which is the same wave. To count each wave once, when summing power for
    example, use the positive frequencies only.

    Examples
    --------
    >>> mask = kelvin_wave_mask(power.wavenumber, power.frequency)
    >>> kelvin_power = power.where(mask == 1).sel(frequency=slice(0, None)).sum()
    """
    # Equivalent depths 8 m & 90 m, wavenumbers 1-14, periods 2.5-20 days.
    # The period limits are not really needed b/c the dispersion curves bound frequency.
    return _dispersion_band_mask(
        wavenumber_dim, frequency_dim, kelvin_wave_dispersion, "eastward", direction,
        wavenum_range=(1, 14), period_range=(2.5, 20),
    )


def equatorial_rossby_wave_mask(wavenumber_dim, frequency_dim, direction="westward"):
    """Mask of the equatorial Rossby wave region of a wavenumber-frequency spectrum.

    The region lies between the n = 1 equatorial Rossby wave dispersion curves
    for equivalent depths of 8 m and 90 m, at wavenumbers 1 to 10.

    Parameters
    ----------
    wavenumber_dim : xarray.DataArray
        The wavenumber coordinate of the spectrum, such as ``power.wavenumber``.
    frequency_dim : xarray.DataArray
        The frequency coordinate of the spectrum, in cycles per day, such as
        ``power.frequency``.
    direction : {'eastward', 'westward', 'both'}, default 'westward'
        Propagation direction to select. Equatorial Rossby waves propagate
        westward. 'eastward' selects the mirror image of the region in
        wavenumber, for comparison; 'both' selects the two.

    Returns
    -------
    xarray.DataArray
        1 inside the region and 0 outside, with the dimensions and coordinates
        of the two inputs.

    Raises
    ------
    ValueError
        If `direction` is not 'eastward', 'westward' or 'both'.

    See Also
    --------
    kelvin_wave_mask : describes the conventions, which are the same here.
    """
    # Equivalent depths 8 m & 90 m, wavenumbers 1-10.
    return _dispersion_band_mask(
        wavenumber_dim, frequency_dim, eq_rossby_wave_dispersion, "westward", direction,
        wavenum_range=(1, 10),
    )


def mrg_wave_mask(wavenumber_dim, frequency_dim, direction="westward"):
    """Mask of the mixed Rossby-gravity (MRG) wave region of a wavenumber-frequency spectrum.

    The region lies between the MRG wave dispersion curves for equivalent
    depths of 8 m and 90 m, at wavenumbers 1 to 10.

    Parameters
    ----------
    wavenumber_dim : xarray.DataArray
        The wavenumber coordinate of the spectrum, such as ``power.wavenumber``.
    frequency_dim : xarray.DataArray
        The frequency coordinate of the spectrum, in cycles per day, such as
        ``power.frequency``.
    direction : {'eastward', 'westward', 'both'}, default 'westward'
        Propagation direction to select. MRG waves propagate westward.
        'eastward' selects the mirror image of the region in wavenumber, for
        comparison; 'both' selects the two. The mirror image is not the region
        of the n = 0 eastward inertia-gravity wave.

    Returns
    -------
    xarray.DataArray
        1 inside the region and 0 outside, with the dimensions and coordinates
        of the two inputs.

    Raises
    ------
    ValueError
        If `direction` is not 'eastward', 'westward' or 'both'.

    See Also
    --------
    kelvin_wave_mask : describes the conventions, which are the same here.
    """
    # Equivalent depths 8 m & 90 m, wavenumbers 1-10.
    return _dispersion_band_mask(
        wavenumber_dim, frequency_dim, mrg_wave_dispersion, "westward", direction,
        wavenum_range=(1, 10),
    )


def wv_block_wave_mask(
    wavenumber_dim, frequency_dim, min_wav, max_wav, min_freq, max_freq
):
    """Mask of a rectangle in wavenumber and frequency.

    Parameters
    ----------
    wavenumber_dim : xarray.DataArray
        The wavenumber coordinate of the spectrum.
    frequency_dim : xarray.DataArray
        The frequency coordinate of the spectrum.
    min_wav, max_wav : float
        Smallest and largest wavenumber of the rectangle, inclusive and with
        their signs.
    min_freq, max_freq : float
        Lowest and highest frequency of the rectangle, inclusive and with
        their signs.

    Returns
    -------
    xarray.DataArray
        1 inside the rectangle and 0 outside, with the dimensions and
        coordinates of the two inputs.

    Notes
    -----
    Unlike the wave masks, this mask is not repeated at (-k, -f).
    """
    wn, freq = xr.broadcast(wavenumber_dim, frequency_dim)
    mask = xr.where((wn >= min_wav) & (wn <= max_wav), 1, 0)
    mask = xr.where((freq >= min_freq) & (freq <= max_freq), mask, 0)
    return mask
