# `wavenumber_frequency`

A pretty straightforward implementation of the wavenumber-frequency spectral analysis following Wheeler & Kiladis.

The approach closely follows the NCL implementation. The main difference is that the filtering rule is simpler here. 

The file `wavenumber_frequency_functions.py` contains all the functions needed to produce "wheeler-kiladis diagrams." There are lots of notes included, including some directly copied from NCL's source code. 


The file `example_analysis_script.py` shows a skeletal start to analysis. I have omitted the data preparation, but it could be as simple as using `x = xarray.open_dataset()['precip']`. 

The file `example_analysis_like_ncl.py` shows an example that tries to reproduce the basic example from NCL. This is probably the place to start. I am even including the data file in the github, which I obtained from Dennis Shea / NCL. The output for me, using python 3.8, are these two plots:

![symmetric](example_symmetric_plot.png "Symmetric Component")

![anti-symmetric](example_asymmetric_plot.png "Anti-Symmetric Component")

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