# PyDoppler

PyDoppler turns phase-resolved spectra of an emission line into a Doppler
tomogram: a map of the emission in velocity space. It uses maximum-entropy
tomography with a floating default, after Henk Spruit's code.

> [!IMPORTANT]
> This is a fork of [alymantara/pydoppler](https://github.com/alymantara/pydoppler).
> It is **not** the `pydoppler` package on PyPI. That is the original project,
> which has a different solver. See [Installation](#installation).

<p align="center">
  <img src="docs/readme_images/Doppler_Map.svg" alt="Doppler tomogram of U Gem with the donor's Roche lobe and the gas stream" width="520" />
</p>

- **Projection:** exact for square map pixels, with exposure smearing and an optional Gaussian line-spread function.
- **Noise:** Gaussian fits with the full covariance that interpolation and continuum subtraction introduce.
- **Regularization:** the entropy weight decreases until the fit reaches a chosen RMS.
- **Safety:** a failed run raises an error and cannot be plotted. Every run records its settings and file hashes.
- **No compiler needed:** NumPy and SciPy do the work.

## Contents

1. [Installation](#installation)
2. [Quick start](#quick-start)
3. [Input data](#input-data)
4. [Tutorial: U Gem](#tutorial-u-gem)
5. [Choosing the regularization](#choosing-the-regularization)
6. [Troubleshooting](#troubleshooting)
7. [Settings](#settings)
8. [Conventions](#conventions)
9. [Outputs and reproducibility](#outputs-and-reproducibility)
10. [Scope and limitations](#scope-and-limitations)
11. [Development](#development)
12. [Citation](#citation)

## Installation

PyDoppler needs Python 3.9 or newer. Install this version from GitHub:

```bash
pip install "git+https://github.com/fcotizelati/pydoppler"
```

The original project uses the same package name, so keep the two in separate
environments:

- `pip install pydoppler` installs the original project from PyPI.
- `pip install --upgrade pydoppler` **replaces this version** with the original project, because its version number is higher.
- To update this version, run the command above with `--force-reinstall --no-deps`.
- To check which one you have, run `python -c "import pydoppler.solver"`. It fails with the PyPI package.

## Quick start

This makes an unweighted map from the bundled spectra of U Gem in a few seconds:

```python
from pathlib import Path

import pydoppler

workdir = Path("pydoppler-workdir")             # solver files and results
pydoppler.copy_test_data(workdir)               # bundled spectra

dop = pydoppler.spruit(workdir=workdir)
dop.base_dir = workdir / "ugem99"               # directory with the spectra
dop.list = "ugem0all.fas"                       # phase file
dop.lam0, dop.delw, dop.gama = 6562.8, 40, 34   # Angstrom, Angstrom, km/s
dop.overs = 0.3                                 # map pixels per spectral channel

dop.Foldspec()                                  # read the spectra
dop.Dopin(continuum_band=[6470, 6523, 6604, 6660], poly_degree=3,
          use_list_dpha=True, plot=False)       # subtract the continuum
dop.Syncdop()                                   # run the inversion
colorbar, tomogram = dop.Dopmap(colorbar=True)  # plot the map
```

Use a [noise-weighted fit](#tutorial-u-gem) for scientific work. The script
`sample_script.py` runs the whole tutorial and saves its figures in
`pydoppler-workdir/output_images`. If you installed with pip, get a copy with
`pydoppler.install_sample_script(".")`.

## Input data

**Spectra.** One text file per spectrum, with columns
`wavelength flux [flux_error]`. Lines starting with `#` are ignored.

- Wavelengths are in Angstrom.
- Fluxes are flux densities, not counts integrated over a pixel.
- The optional third column holds 1σ errors, which must be positive. Supply them if you can. Without them, a weighted fit estimates one noise level per spectrum from the continuum, which is too low in the line if photon noise dominates.

**Phase file.** One line per spectrum: `file_name phase [exposure_width]`.

```text
txhugem4004  0.7150 0.03930
txhugem4005  0.7794 0.03930
```

- Phases are in orbital cycles at **mid-exposure**. Phase zero is the donor's inferior conjunction.
- Exposure widths are full widths in cycles. They are used only with `Dopin(use_list_dpha=True)`. Otherwise every spectrum gets the width `dop.delta_phase`.

Put the spectra and the phase file in one directory, `dop.base_dir`. PyDoppler
applies no barycentric or air/vacuum corrections, so the wavelengths, `lam0`
and `gama` must already use the same conventions.

## Tutorial: U Gem

The bundled data are 28 H-alpha spectra of the dwarf nova U Gem in quiescence,
kindly provided by J. Echevarria and published in
[Echevarria et al. 2007, AJ, 134, 262](https://ui.adsabs.harvard.edu/abs/2007AJ....134..262E/abstract).

- The first 21 are single exposures of 600 s (0.0393 cycles). The last seven combine two exposures each, with an effective width of 900 s (0.0589 cycles).
- The bundled phases are about 0.033 cycles later than those in Table 1 of the paper, [probably because of a different zero point and an extra half exposure](docs/scientific_conventions.md#the-bundled-u-gem-example). This rotates the map by 12° compared with the published one.
- Copies made before December 2026 have wrong phases for the last seven spectra. Replace them with `pydoppler.copy_test_data(workdir, overwrite=True)`.

Run the steps below in order, in one session.

### 1. Read the spectra

```python
from pathlib import Path

import pydoppler

workdir = Path("pydoppler-workdir")
pydoppler.copy_test_data(workdir)

dop = pydoppler.spruit(workdir=workdir)
dop.object = "U Gem"
dop.base_dir = workdir / "ugem99"
dop.list = "ugem0all.fas"
dop.lam0 = 6562.8     # rest wavelength, Angstrom
dop.delw = 40         # half-width of the fitted window, Angstrom
dop.gama = 34.0       # systemic velocity, km/s
dop.overs = 0.3       # map pixels per axis / number of spectral channels
dop.nbins = 28        # phase bins of the plots; the fit uses every spectrum
dop.Foldspec()
```

### 2. Choose the kind of fit

```python
dop.iw = 1                            # weight by the noise
dop.pb0, dop.pb1 = 0.95, 1.10         # leave out the eclipse
dop.norm = 1                          # scale the spectra to equal line flux
dop.conditional_normalization = True  # treat the scale factors as exact
dop.clim = 1.2                        # target RMS of the residuals, in noise units
```

- **Noise:** set `iw` before calling `Dopin()`. These files have no error column, so the noise of each spectrum is estimated from its continuum.
- **Eclipse:** the disc is partially eclipsed near phase zero. A map of steady emission cannot describe that, and these spectra fit worst.
- **Line flux:** spectra taken one orbit apart at the same phase differ in line flux by up to 26%, which a steady map cannot describe either.
- **Target RMS:** see [Choosing the regularization](#choosing-the-regularization).

### 3. Subtract the continuum

```python
dop.Dopin(continuum_band=[6470, 6523, 6604, 6660], poly_degree=3,
          use_list_dpha=True)
```

- `continuum_band` holds the limits of two continuum windows, in **observed** wavelengths. The line wings reach about ±40 Å here, so the windows start beyond them.
- The fitted polynomial is subtracted from the spectrum, not divided into it.
- The spectra are then resampled onto a uniform velocity grid over `lam0 ± delw`.

For these spectra, `Dopin()` warns that the noise of neighbouring pixels is
correlated. The fit therefore underestimates the noise of features broader than
a pixel by a factor of about 1.3. The
[scientific guide](docs/scientific_conventions.md#preprocessing-and-uncertainty-propagation)
explains the consequences.

<p align="center">
  <img src="docs/readme_images/Trail.svg" alt="Average line profile and trailed spectra of U Gem" width="400" />
</p>

### 4. Run the inversion

```python
fit = dop.Syncdop()
print(fit["fit_statistic"], fit["alpha"])   # about 1.199 and 17.5
```

A run succeeds only if the optimizer converged and the RMS reached `clim`.
Anything else raises an error. Further runs with the same spectra and map size
reuse the projection, so trying other values of `clim` is quick.

### 5. Plot the map

```python
import matplotlib.pyplot as plt

colorbar, tomogram = dop.Dopmap(colorbar=True, cmaps=plt.cm.magma)
pydoppler.stream(q=0.35, k1=107, porb=0.1769061911, m1=1.2, inc=70,
                 colors="dodgerblue")
```

- The map is divided by its peak, so zero flux is zero on the colour bar. Values can fall slightly below zero, by 1% of the peak here.
- The colours run from 0 to the 99.5th percentile unless you set `limits`.
- `tomogram` is the displayed array. It is NaN outside the circular map.
- `stream()` draws the donor's Roche lobe, the ballistic stream and the Keplerian velocities along it. `k1` is the projected velocity amplitude of the primary and sets the scale. A warning appears if the other parameters disagree with it.

### 6. Compare the data with the model

```python
cb_data, cb_model, model, data = dop.Reco(colorbar=True, cmaps=plt.cm.magma)
```

Both panels share one flux scale. The arrays `data` and `model` have shape
`(n_velocity, n_spectra)`. Every feature of the map should be traceable in the
trailed spectra.

<p align="center">
  <img src="docs/readme_images/Reconstruction.svg" alt="Observed and reconstructed trailed spectra of U Gem" width="680" />
</p>

### 7. Inspect the residuals

```python
residuals, standardized = dop.Residuals()         # data - model, and the same / error
residuals, whitened = dop.Residuals(whiten=True)  # allows for correlated channels
```

`standardized` is `None` in unweighted fits. Spectra excluded with `pb0, pb1`
are NaN. Look for patterns that follow the orbit: they show emission that the
map cannot describe.

## Choosing the regularization

The entropy weight `alpha` sets the smoothness of the map: a larger value gives
a smoother map and a poorer fit.

**Weighted fits** (`iw=1`) start from a large `alpha` and lower it until the RMS
of the residuals, in units of the noise, reaches `clim`. The result is close to
the smoothest map that meets the target. The RMS is not a reduced chi-square.

The default `clim=1.0` suits data that a steady map can describe down to the
noise. Otherwise, so low a target makes the map fit noise. A cross-validation
shows this for U Gem: the map was fitted to four fifths of the spectra and used
to predict the others.

| `clim` | `alpha` | RMS of the predicted spectra |
|---|---|---|
| 1.2 | 17.5 | **1.29** |
| 1.15 | 5.3 | 1.30 |
| 1.1 | 1.4 | 1.35 |
| 1.05 | 0.33 | 1.40 |
| 1.0 | 0.087 | 1.45 |

Smoother maps also predict worse (1.33 at `alpha` = 70), so the tutorial uses
`clim=1.2`. For your own data, compare the maps at a few targets and trust only
the features that they share:

```python
for clim in (1.25, 1.15):
    dop.clim = clim
    fit = dop.Syncdop()
    print(clim, fit["alpha"], fit["fit_statistic"])
```

**Unweighted fits** (`iw=0`, the default) use a single `alpha`. Their statistic
is the RMS of the residuals relative to the data, and says nothing about the
noise. The automatic `alpha` gives the same smoothness for any channel width and
any window that contains the whole line. Set `dop.al0` to change it.

## Troubleshooting

| Message or symptom | What to do |
|---|---|
| "The RMS target is not attainable" | Check the continuum windows and the errors. Leave out eclipses (`pb0`, `pb1`) and try `norm=1` if the line flux varies. Then raise `clim`. |
| "Optimizer did not converge" | Raise `clim` for a smoother map, or `nim` to allow more iterations. |
| "The noise of neighbouring continuum pixels is correlated" | The noise of broad features is underestimated. See the [scientific guide](docs/scientific_conventions.md#preprocessing-and-uncertainty-propagation). |
| "Rerun Dopin() to apply the new value" | `lam0`, `delw`, `gama` and `delta_phase` take effect only in `Dopin()`. |
| "'gamma' is not a PyDoppler setting" | The name is misspelt. The systemic velocity is `gama`. |
| Speckles or arcs in the map | The fit follows the noise. Raise `clim`, or `al0` in unweighted fits. |
| Rotated map | Check the ephemeris. Phases must be at mid-exposure, with phase zero at the donor's inferior conjunction. |

## Settings

Set these attributes on the `spruit` object.

**Used by `Dopin()`:**

| Attribute | Default | Meaning |
|---|---|---|
| `lam0` | 6562.83 | Rest wavelength (Å) |
| `delw` | 80 | Half-width of the fitted window (Å), in the rest frame |
| `gama` | 0 | Systemic velocity (km/s); a positive value removes a redshift |
| `delta_phase` | 0.001 | Exposure width (cycles) when `use_list_dpha=False` |
| `iw` | 0 | 1 for a noise-weighted fit, 0 for an unweighted one |
| `nbins` | 20 | Phase bins of the plots |

**Used by `Syncdop()`:**

| Attribute | Default | Meaning |
|---|---|---|
| `clim` | `None` | Target RMS; `None` means 1.0 |
| `al0` | `None` | First `alpha`; `None` selects it automatically. The effect of a given number depends on the noise, the number of channels and the line flux |
| `alf`, `nal` | 1.7, `None` | Factor between `alpha` steps, and their maximum number; `None` means 25 in weighted fits and one single `alpha` in unweighted fits |
| `ns` | 7 | Smoothing width of the default map, in map pixels. Scale it with the map size to keep the same width in km/s |
| `overs`, `map_size` | 0.4, `None` | Map pixels per axis as a fraction of the channels, or an explicit even number |
| `pb0`, `pb1` | 0, 0 | Phase interval left out of the fit; use for example 0.95, 1.05 around phase zero |
| `norm` | 0 | 1 scales the spectra to equal line flux; weighted fits also need `conditional_normalization=True` |
| `instrument_sigma` | 0 | Gaussian line-spread function (km/s), as a sigma and not a FWHM |

**Rarely changed:**

| Attribute | Default | Meaning |
|---|---|---|
| `covariance_mode` | `"full"` | `"diagonal"` ignores the correlations between channels and overfits |
| `covariance_rcond` | 1e-4 | Smallest covariance eigenvalue used, relative to the largest |
| `ac`, `nim` | 8e-4, 1000 | Convergence tolerance, and iteration limit per `alpha` |
| `baseline_fraction` | 0.1 | Flat baseline added during the fit, relative to the RMS flux |
| `phase_subsamples` | 0 | Minimum number of samples per exposure; 0 selects it automatically |
| `ih` | 1 | Unweighted fits only: 1 for least squares, 0 for the legacy log objective |
| `af`, `wid` | 0, 10e5 | Empirical central absorption: amplitude, and width in cm/s |
| `threads` | `None` | Solver threads; `None` uses up to four. The result does not depend on it |
| `run_timeout`, `max_memory_bytes` | 600, 2e9 | Limits per run, in seconds and bytes |

## Conventions

| Topic | Convention |
|---|---|
| Map axes | `(Vx, Vy)` in km/s, including the factor `sin(i)` |
| Line-of-sight velocity | `v = gamma - Vx cos(2πφ) + Vy sin(2πφ)` |
| Phase zero | Inferior conjunction of the donor |
| Wavelength to velocity | Relativistic longitudinal Doppler formula |
| Map units | Input flux density per km/s: the integral over the map equals the line integral over velocity |

The [scientific guide](docs/scientific_conventions.md) gives the full
definitions: forward model, likelihoods, covariance, optimizer, units and
validation.

## Outputs and reproducibility

All files go to `dop.workdir`. Use `dop.make_run_dir()` before `Dopin()` to give
a map its own directory.

| File | Contents |
|---|---|
| `dopin`, `dopin.json` | Prepared spectra; preprocessing settings and array hashes |
| `dop.in` | Solver settings |
| `dop.out` | Map, data and model |
| `dop.status` | Convergence, RMS, `alpha` and baseline |
| `dop.log` | Iteration log |
| `run.json` | Hashes of input, output and solver; library versions; success flag |

`Dopmap()` and `Reco()` refuse output that does not belong to a successful run.
A lock file stops two runs from sharing a directory.

Earlier versions compiled a Fortran solver in the run directory. If you have a
script written for them, remove its `pydoppler.copy_fortran_code()` call. Old
Fortran files, `dopp` and `dop.precision` are ignored and can be deleted.

## Scope and limitations

PyDoppler makes classical two-dimensional maps of one line. It assumes that the
emission is steady in the rotating frame, and that the ephemeris, the systemic
velocity and the rest wavelength are known. It does not model:

- modulated or time-variable emission;
- eclipses or motion out of the orbital plane;
- several lines together;
- line-spread functions that change with wavelength.

It gives no uncertainties for the map. Before you interpret a feature, check:

- that it is visible in the trailed spectra and leaves no residuals;
- that it survives other continuum windows, map sizes and values of `clim`;
- that you recover it from simulated data with the same phases and noise.

## Development

```bash
pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python docs/make_readme_figures.py   # regenerate the figures above
```

The tests run every Python example in this file.

## Citation

If you use PyDoppler, please cite the original method and code:

- Spruit 1998, arXiv:astro-ph/9806141 ([ADS](https://ui.adsabs.harvard.edu/abs/1998astro.ph..6141S/abstract))
- Hernandez Santisteban 2021, ASCL:2106.003 ([ADS](https://ui.adsabs.harvard.edu/abs/2021ascl.soft06003H/abstract))

Please also give the address of this fork, <https://github.com/fcotizelati/pydoppler>,
because its solver differs from that of the original package. Henk Spruit's code
and its IDL interface are at <https://wwwmpa.mpa-garching.mpg.de/~henk/>. Report
problems with this version in its
[issue tracker](https://github.com/fcotizelati/pydoppler/issues).
