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
| `notebooks/` | exploratory notebooks |
| `data/` | twice-daily OLR test data from NCL |
| `figures/` | spectra from CAM simulations, kept for reference |

## Spectra

The file `wavenumber_frequency_functions.py` contains all the functions needed to produce "wheeler-kiladis diagrams." There are lots of notes included, including some directly copied from NCL's source code. 


The file `examples/example_analysis_script.py` shows a skeletal start to analysis. I have omitted the data preparation, but it could be as simple as using `x = xarray.open_dataset()['precip']`. 

The file `examples/example_analysis_like_ncl.py` shows an example that tries to reproduce the basic example from NCL. This is probably the place to start. I am even including the data file in the github (`data/OLR.12hr_2yrs.wheeler.nc`), which I obtained from Dennis Shea / NCL. The output for me, using python 3.8, are these two plots:

![symmetric](examples/example_symmetric_plot.png "Symmetric Component")

![anti-symmetric](examples/example_asymmetric_plot.png "Anti-Symmetric Component")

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


At this point, I believe this approach produces results that are _very_ similar to NCL. This has only been tested, however, using daily mean precipitation from climate model output and the twice-daily example data. Missing/invalid data may not be handled correctly. Other variables should be fine because I do not think there are any hard-coded values or assumptions about the physical units, but I haven't tested.

## Wave filtering

The file `wave_filtering.py` filters a field to one wave type and returns it in physical space, as in Figure 7 of Wheeler & Kiladis (1999): Fourier transform in time and longitude, zero everything outside the wave's region of the wavenumber-frequency spectrum, and transform back.

The quickest route is `filter_wave`, which averages over a latitude band and applies a box in wavenumber and period:

```python
import xarray as xr
import wave_filtering as wf

# the time coordinate must be numeric (here: days), so do not decode it
olr = xr.open_dataset("data/OLR.12hr_2yrs.wheeler.nc", decode_times=False)["olr"]

kelvin = wf.filter_wave(olr, "kelvin", spd=2, lat_bounds=(-10, 10))  # (time, lon)
```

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

`wave_variance` and `wave_variance_dispersion` return the variance in each band directly.

A note on signs: the spectrum from `fft_spacetime` is raw `numpy.fft.fft2` output, where an eastward wave sits at `sign(k) * sign(f) < 0`. That is the opposite of the plotting convention used by `spacetime_power` (positive wavenumber is eastward). All the masks above are already in the `fft_spacetime` layout. If you build your own mask from the plotting convention, flip the sign of the wavenumber first.

`tests/test_wave_filtering.py` checks the filters against synthetic waves and the included OLR data (`python tests/test_wave_filtering.py`). One of its checks compares against the `tropical_diagnostics` package and fails if that package is not installed.
