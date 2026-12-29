# `wavenumber_frequency`

A pretty straightforward implementation of the wavenumber-frequency spectral analysis following Wheeler & Kiladis.

The approach closely follows the NCL implementation. The main difference is that the filtering rule is simpler here. 

## Installation

```
git clone https://github.com/brianpm/wavenumber_frequency.git
cd wavenumber_frequency
pip install -e ".[examples]"
```

This makes the two modules importable from anywhere (`import wavenumber_frequency_functions`, `import wave_filtering`). It needs numpy, scipy and xarray; the `examples` extra adds matplotlib and netCDF4 for the examples, scripts and tests. Without installing, add the repository directory to `PYTHONPATH` or `sys.path`.

## Layout

| Path | Contents |
|---|---|
| `wavenumber_frequency_functions.py` | space-time spectra, background estimates, dispersion curves |
| `wave_filtering.py` | filter a field to one wave type |
| `examples/` | example scripts and the figures they produce |
| `scripts/` | command-line drivers that take a data file as argument |
| `tests/` | check scripts, each run with `python tests/<name>.py` |
| `docs/` | API reference in HTML, built from the docstrings |
| `notebooks/` | exploratory notebooks |
| `data/` | twice-daily OLR test data from NCL |
| `figures/` | spectra from CAM simulations, kept for reference |

## Documentation

Every function has a numpy-style docstring (`help(wf.spacetime_power)`). `docs/` holds the same reference as HTML, made with [pdoc](https://pdoc.dev): open `docs/index.html` in a browser. To rebuild it after changing a docstring, from the repository directory:

```
pip install pdoc
pdoc -d numpy -t docs_template -o docs wavenumber_frequency_functions wave_filtering
```

`docs_template/` gives the pages skymath.org's header, footer, colours and dark mode.

## Spectra

The file `wavenumber_frequency_functions.py` contains all the functions needed to produce "wheeler-kiladis diagrams." There are lots of notes included, including some directly copied from NCL's source code. Every function has a docstring with its arguments, what it returns and its conventions; see for example `help(wf.spacetime_power)`.

A Wheeler-Kiladis diagram takes three steps: compute the raw power, estimate a smooth background from it, and divide one by the other.

```python
import numpy as np
import xarray as xr
import wavenumber_frequency_functions as wf

# the included test data: twice-daily OLR with dimensions (time, lat, lon)
x = xr.open_dataset("data/OLR.12hr_2yrs.wheeler.nc", decode_times=False)["olr"]

# 1. raw power -> (component, wavenumber, frequency)
power = wf.spacetime_power(
    x,
    segsize=96,                 # length of each time segment, in days
    noverlap=65,                # overlap of consecutive segments, in days
    spd=2,                      # samples per day
    latitude_bounds=(-15, 15),
    dosymmetries=True,          # separate symmetric and antisymmetric components
    rmvLowFrq=True,             # remove periods longer than one segment
)

# 2. background: average the two components, then smooth many times
background = wf.smooth_wavefreq(power.mean("component"), kern=wf.simple_smooth_kernel(), nsmooth=50, freq_name="frequency")

# 3. normalized spectra
normalized = power / background
symmetric = normalized.sel(component="symmetric")
antisymmetric = normalized.sel(component="antisymmetric")
```

### Input

`spacetime_power` takes an xarray `DataArray` with dimensions named `time`, `lat` and `lon`, in any order.

- The data is assumed to be evenly sampled in time; the time coordinate is not used, so say how many samples there are per day with `spd`.
- `latitude_bounds` is given as `(south, north)`. For `dosymmetries=True` the latitudes must be symmetric about the equator.
- Missing values raise an error. Fill or interpolate them first.
- The data should be in memory (call `.compute()` on a dask-backed array).

### Options

| Argument | Default | Meaning |
|---|---|---|
| `segsize` | 96 | length of each time segment, in days |
| `noverlap` | 60 | overlap of consecutive segments, in days |
| `spd` | 1 | samples per day (1 for daily means, 4 for 6-hourly data) |
| `latitude_bounds` | `None` | `(south, north)` latitudes to use; all latitudes if not given |
| `dosymmetries` | `False` | split the data into parts that are symmetric and antisymmetric about the equator |
| `rmvLowFrq` | `False` | remove periods longer than one segment (frequencies below `1 / segsize` cycles per day) from the data before it is split into segments |
| `lataggreg` | `'sum'` | how the spectra at each latitude are combined: `'sum'` (as in NCL) or `'mean'` |

`regional`, `lon_taper` and `time_taper` are described under [Regional spectra](#regional-spectra).

### Output

The result is power as a function of `wavenumber` and `frequency`, averaged over the time segments and combined over latitude. With `dosymmetries=True` there is also a `component` dimension with the values `symmetric` and `antisymmetric`.

- `wavenumber` is zonal wavenumber. Positive is eastward, negative is westward.
- `frequency` is in cycles per day and runs from minus to plus the Nyquist frequency (`spd / 2`). The spacing is `1 / segsize`.
- Power at zero frequency is not meaningful, because the mean and trend of each segment are removed. Mask it before plotting.
- The choice of `lataggreg` scales the raw power by a constant and does not change the normalized spectra.

### Background

`smooth_wavefreq` applies a small smoothing kernel (`simple_smooth_kernel`, a 5-point stencil) `nsmooth` times, separately to the positive and negative frequencies. The background should be estimated from the average of the symmetric and antisymmetric power, as above. Two alternatives are included:

```python
# more smoothing passes at low frequency than at high frequency
background = wf.smooth_wavefreq_frequency_dependent(power.mean("component"), freq_name="frequency")

# fit a smooth model: method is 'polynomial', 'rednoise' or 'hybrid'
background = wf.estimate_background_parametric(power.mean("component"), method="polynomial", freq_name="frequency")
```

### Plotting

`genDispersionCurves` returns the shallow-water dispersion curves to draw on the diagram. Both outputs have shape (wave type, equivalent depth, wavenumber); the default equivalent depths are 50, 25 and 12 m. Wave types 0-2 are antisymmetric (MRG, IG, EIG) and 3-5 are symmetric (Kelvin, ER, IG).

```python
import matplotlib.pyplot as plt

z = symmetric.sel(wavenumber=slice(-15, 15), frequency=slice(0.01, 0.8)).transpose("frequency", "wavenumber")
fig, ax = plt.subplots()
img = ax.contourf(z.wavenumber, z.frequency, z, levels=np.linspace(0.2, 3.0, 16), cmap="Spectral_r", extend="both")

swfreq, swwn = wf.genDispersionCurves()             # NaN marks points with no solution
for wave in (3, 4, 5):                               # use (0, 1, 2) for the antisymmetric component
    for depth in range(3):
        ax.plot(swwn[wave, depth], swfreq[wave, depth], color="darkgray")
ax.axvline(0, linestyle="dashed", color="lightgray")
ax.set(xlim=(-15, 15), ylim=(0, 0.8), xlabel="zonal wavenumber", ylabel="frequency (cycles per day)")
fig.colorbar(img)
```

### Examples and scripts

The file `examples/example_analysis_like_ncl.py` does all of the above and tries to reproduce the basic example from NCL. This is probably the place to start. I am even including the data file in the github (`data/OLR.12hr_2yrs.wheeler.nc`), which I obtained from Dennis Shea / NCL. The output for me, using python 3.12, are these two plots:

![symmetric](examples/example_symmetric_plot.png "Symmetric Component")

![anti-symmetric](examples/example_asymmetric_plot.png "Anti-Symmetric Component")

The file `examples/example_analysis_script.py` shows a skeletal start to analysis. I have omitted the data preparation, but it could be as simple as using `x = xarray.open_dataset()['precip']`.

For model output there is a command-line driver. It takes a file, or a directory together with `--hfil` to select the history stream, works out the sampling rate from the time coordinate, saves the raw spectra and the background to a netCDF file, and makes the two plots:

```
python scripts/analysis_like_ncl_save_output.py /path/to/history/files FLUT --hfil h2 --case mycase --ofil spectra_mycase_FLUT.nc
```

### Notes

At this point, I believe this approach produces results that are _very_ similar to NCL. This has only been tested, however, using daily mean precipitation from climate model output and the twice-daily example data. Missing/invalid data is not handled. Other variables should be fine because I do not think there are any hard-coded values or assumptions about the physical units, but I haven't tested.

The module turns on debug logging when it is imported, which makes other libraries verbose too. To quiet it:

```python
import logging
logging.disable(logging.INFO)
```

### Regional spectra

`spacetime_power` can also be given a limited range of longitudes. With `regional=True` the data is treated as a global field that is zero outside the domain (it is zero-padded to the full circle), so the wavenumber coordinate is integer planetary wavenumber, as for global data. Use `lon_taper` to taper the ends of the domain, which is not periodic:

```python
window = x.sel(lon=slice(60, 179))  # 120 degrees of longitude
power = wf.spacetime_power(window, segsize=96, noverlap=60, spd=1, regional=True, lon_taper=1.0)
```

`lon_taper` is the fraction of longitude points tapered with a split cosine bell; 1.0 is a full Hann window. `time_taper` does the same for each time segment (the default, 0.1, follows NCL).

This is the localized spectrum of Dias et al. (2013, doi:10.1002/grl.50308) and Dias and Kiladis (2014, doi:10.1002/2014GL061476). They taper with a Hann window in both time and longitude, using a 120-degree window and 44-day segments that overlap by 10 days:

```python
power = wf.spacetime_power(window, segsize=44, noverlap=10, spd=1, regional=True, lon_taper=1.0, time_taper=1.0)
```

They estimate the background separately for each longitude sector. Things to keep in mind:

- The spectrum is sampled at every integer wavenumber, but the resolution is still 360 divided by the extent of the domain (3 for 120 degrees). Neighbouring wavenumbers are not independent, and planetary-scale signals such as the MJO are not separated from their neighbours.
- The longitudes must be evenly spaced with no jump, and the spacing must divide 360. For a sector that crosses the end of the longitude axis, roll the data first.
- Without `regional=True`, a subset of longitudes is treated as periodic and the wavenumber coordinate counts cycles per domain.
- Tapering and zero-padding lower the total power.

## Wave filtering

The file `wave_filtering.py` filters a field to one wave type and returns it in physical space, as in Figure 7 of Wheeler & Kiladis (1999): Fourier transform in time and longitude, zero everything outside the wave's region of the wavenumber-frequency spectrum, and transform back.

The quickest route is `filter_wave`, which averages over a latitude band and applies a box in wavenumber and period:

```python
import xarray as xr
import wave_filtering as wf

# xarray cannot decode this file's time units ("days since 0-0-0"), so leave them alone
olr = xr.open_dataset("data/OLR.12hr_2yrs.wheeler.nc", decode_times=False)["olr"]

kelvin = wf.filter_wave(olr, "kelvin", spd=2, lat_bounds=(-10, 10))  # (time, lon)
```

The data must be evenly sampled in time, with `spd` samples per day, and have no missing values. The time coordinate can be of any type, and the latitudes in either order. The average over latitude has no weights.

The longitudes can span the full circle or part of it. The wavenumber is always the planetary wavenumber (cycles per 360 degrees), found from the spacing of the `lon` coordinate, so a box means the same scales for regional and global data. The transform treats the data as periodic in longitude, so a field filtered from regional data is unreliable near its eastern and western edges.

The named boxes are those of Rios-Berrios et al. (2022): `kelvin`, `advective`, `wig_n1` and `mrg` (see `RIOS_BERRIOS_FILTERS`). Any other box can be passed with `filter_spec`, for example an MJO band:

```python
mjo = wf.filter_wave(olr, "mjo", spd=2, lat_bounds=(-10, 10),
                     filter_spec=dict(k_range=(1, 5), period_range=(30, 96), direction="eastward"))
```

To keep latitude, or to use a mask bounded by dispersion curves instead of a box, use the pieces that `filter_wave` is built from:

```python
x = olr.sel(lat=slice(-30, 30)).transpose("time", "lat", "lon")
padded, ntime = wf.prepare_for_filter(x, pad_zeros=700)   # remove the time mean, zero-pad in time
z = wf.fft_spacetime(padded, spd=2)                        # complex spectrum (frequency, lat, wavenumber)
mask = wf.build_dispersion_mask(z.wavenumber, z.frequency, "kelvin")
kelvin_3d = wf.trim_padding(wf.apply_mask_ifft(z, mask), ntime, x.time, x.lon)  # (time, lat, lon)
```

The file `examples/example_wave_filtering.py` runs both on the included OLR data:

![wave filtering](examples/example_wave_filtering_plot.png "Kelvin-filtered OLR")

The masks available are:

| Function | Region kept | Wave types |
|---|---|---|
| `build_box_mask` | box in wavenumber and period | any (`RIOS_BERRIOS_FILTERS` or your own bounds) |
| `build_dispersion_mask` | Wheeler-Kiladis region between the 8 m and 90 m equivalent-depth curves | `kelvin`, `er`, `mrg` |
| `build_dispersion_box_mask` | box intersected with the band between two equivalent-depth curves | `kelvin`, `wig_n1`, `mrg` (`advective` keeps its box) |

`wave_variance` and `wave_variance_dispersion` return the variance in each band directly (the first as a Dataset and the second as a dict, which a future version may make the same).

Every function has a docstring with its arguments, what it returns and its conventions; see for example `help(wf.filter_wave)`.

A note on signs: the spectrum from `fft_spacetime` is raw `numpy.fft.fft2` output, where an eastward wave sits at `sign(k) * sign(f) < 0`. That is the opposite of the plotting convention used by `spacetime_power` (positive wavenumber is eastward). All the masks above are already in the `fft_spacetime` layout. If you build your own mask from the plotting convention, flip the sign of the wavenumber first.

`tests/test_wave_filtering.py` checks the filters against synthetic waves and the included OLR data (`python tests/test_wave_filtering.py`). One of its checks compares against the `tropical_diagnostics` package and fails if that package is not installed.
