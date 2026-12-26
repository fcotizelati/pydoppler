"""PyDoppler tutorial: U Gem H-alpha Doppler tomography (Echevarria et al. 2007).

Run from a terminal with ``python sample_script.py`` (or ``%run sample_script.py``
in IPython). Everything is written to ./pydoppler-workdir.
"""

import os
from pathlib import Path

import pydoppler

# Save PDF figures; SHOW_PLOTS below controls interactive display.
SAVE_PDFS = True
# Set to True to display figures interactively at the end.
SHOW_PLOTS = False


def main() -> None:
    # The spectra and all solver files are kept in this directory.
    workdir = Path.cwd() / "pydoppler-workdir"
    if SAVE_PDFS and not SHOW_PLOTS:
        os.environ.setdefault("MPLBACKEND", "Agg")
        os.environ.setdefault("MPLCONFIGDIR", str(workdir / ".mplconfig"))

    import matplotlib.pyplot as plt

    # Copy the bundled U Gem spectra.
    # <<< COMMENT OUT IF YOU DONT NEED THE TEST DATASET >>>
    pydoppler.copy_test_data(workdir, overwrite=True)

    dop = pydoppler.spruit(workdir=workdir)

    # Basic data for the tomography to work
    dop.object = 'U Gem'
    dop.base_dir = workdir / 'ugem99'  # Directory with spectra and phase file
    dop.list = 'ugem0all.fas'  # Phase file: name, mid-exposure phase, exposure width
    dop.lam0 = 6562.8  # Rest wavelength in Angstrom
    dop.delw = 40  # Line-window half-width in Angstrom; the wings reach 40 A
    dop.gama = 34.0  # Systemic velocity in km/s, removed before inversion
    dop.overs = 0.3  # Map pixels per axis / spectral velocity-channel count
    dop.nbins = 28  # Phase bins of the plots; the inversion uses single exposures

    # Choices for the fit; the README explains each of them
    dop.iw = 1  # Weight by the noise, estimated here from the continuum
    dop.pb0, dop.pb1 = 0.95, 1.10  # Leave out the partial eclipse
    dop.norm = 1  # Scale the spectra to equal line flux ...
    dop.conditional_normalization = True  # ... and treat these factors as exact
    dop.clim = 1.2  # Target RMS of the standardized residuals

    # Read in the individual spectra and orbital phase information
    dop.Foldspec()

    # Subtract the continuum and resample onto a common velocity grid. The
    # continuum windows leave out the line wings, and the exposure widths come
    # from the third column of the phase file.
    dop.Dopin(
        continuum_band=[6470, 6523, 6604, 6660],
        plot_median=False,
        poly_degree=3,
        use_list_dpha=True,
        show=False,
    )

    # Perform tomography
    dop.Syncdop()

    # The map is shown as a fraction of its peak; zero flux is zero.
    _cbar, _data = dop.Dopmap(
        colorbar=True,
        cmaps=plt.cm.magma,
        smooth=False,
        remove_mean=False,
        show=False,
    )

    # Overlay projected donor, Keplerian and ballistic velocities.
    # K1 fixes the velocity scale; M1/P/q/i provide a consistency check.
    qm = 0.35  # M2/M1
    k1 = 107  # Observed primary semi-amplitude in km/s
    inc = 70  # Degrees
    m1 = 1.2  # Solar masses
    porb = 0.1769061911  # Days

    pydoppler.stream(qm, k1, porb, m1, inc, colors='dodgerblue')

    # Compare input and reconstructed trails on one common flux scale.
    # Visual agreement alone is not a significance or uncertainty estimate;
    # use residual diagnostics and synthetic recovery tests for interpretation.
    _cbar2, _cbar3, dmr, dm = dop.Reco(
        colorbar=True,
        limits=None,  # Shared scale includes the data and model ranges
        cmaps=plt.cm.magma,
        show=False,
    )

    if SAVE_PDFS:
        outdir = workdir / "output_images"
        outdir.mkdir(parents=True, exist_ok=True)
        figures = {
            "Trail": "Trail.pdf",
            "Doppler Map": "Doppler_Map.pdf",
            "Reconstruction": "Reconstruction.pdf",
        }
        existing = set(plt.get_figlabels())
        for label, filename in figures.items():
            if label not in existing:
                continue
            fig = plt.figure(label)
            fig.savefig(outdir / filename, dpi=200, bbox_inches="tight")

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
