"""Settings that would silently have no effect, and noise the fit cannot describe."""
import logging
import warnings

import numpy as np
import pytest

import pydoppler
from pydoppler.preprocessing import neighbour_correlation

BANDS = [6400., 6500., 6600., 6700.]


@pytest.fixture
def messages(monkeypatch):
    collected = []
    monkeypatch.setattr(pydoppler.spruit, "_log", lambda self, level, text: (
        collected.append(text) if level >= logging.WARNING else None))
    return collected


def _loaded(workdir, noise=None, third_column=""):
    """Twelve noisy spectra of an orbiting line, read back from files."""
    wave = np.linspace(6400., 6700., 601)
    phases = np.arange(12)/12 + 0.013
    if noise is None:
        noise = np.random.default_rng(3).normal(size=(12, wave.size))
    for index, phase in enumerate(phases):
        centre = 6550 + 6*np.sin(2*np.pi*phase)
        flux = 100 + 60*np.exp(-0.5*((wave - centre)/5)**2) + noise[index]
        np.savetxt(workdir/f"spectrum{index}", np.c_[wave, flux])
    (workdir/"phases.txt").write_text("".join(
        f"spectrum{i} {phase:.4f} {third_column}\n" for i, phase in enumerate(phases)))
    dop = pydoppler.spruit(workdir=workdir)
    dop.base_dir = workdir
    dop.lam0, dop.delw, dop.map_size, dop.ns = 6550., 40., 24, 3
    dop.Foldspec()
    return dop


def test_misspelt_setting_is_reported():
    dop = pydoppler.spruit()
    with pytest.warns(UserWarning, match="did you mean 'gama'"):
        dop.gamma = 36
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dop.gama = 36
        dop.observer_notes = "clear sky"  # unrelated attributes stay silent


def test_clean_run_is_silent(tmp_path, messages):
    dop = _loaded(tmp_path)
    dop.iw = 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dop.Dopin(continuum_band=BANDS, plot=False)
        dop.clim = 2
        dop.Syncdop()
    assert messages == []


def test_settings_changed_after_dopin_are_reported(tmp_path, messages):
    dop = _loaded(tmp_path)
    dop.Dopin(continuum_band=BANDS, plot=False)
    dop.gama = 50.
    dop.Syncdop()
    assert len(messages) == 1
    assert "gama is 50" in messages[0] and "Rerun Dopin()" in messages[0]


def test_ignored_exposure_widths_are_reported(tmp_path, messages):
    dop = _loaded(tmp_path, third_column="0.04")
    dop.Dopin(continuum_band=BANDS, plot=False)
    assert len(messages) == 1 and "use_list_dpha=True" in messages[0]
    dop.Dopin(continuum_band=BANDS, plot=False, use_list_dpha=True)
    dop.delta_phase = 0.04
    dop.Dopin(continuum_band=BANDS, plot=False)
    assert len(messages) == 1


def test_truncated_window_is_reported(tmp_path, messages):
    dop = _loaded(tmp_path)
    dop.delw = 170.
    dop.Dopin(continuum_band=BANDS, plot=False)
    assert len(messages) == 1 and "6400.0-6700.0" in messages[0]


def test_correlated_noise_is_measured_and_reported(tmp_path, messages):
    white = np.random.default_rng(5).normal(size=(12, 602))
    correlated = white[:, 1:] + 0.5*white[:, :-1]  # neighbours correlate by 0.5/1.25
    dop = _loaded(tmp_path, noise=correlated)
    dop.Dopin(continuum_band=BANDS, plot=False)
    assert messages == []  # unweighted fits do not use the noise model
    dop.iw = 1
    dop.Dopin(continuum_band=BANDS, plot=False)
    assert len(messages) == 1 and "correlated" in messages[0]
    assert "factor of 1.3" in messages[0]  # sqrt(1 + 2*0.4) = 1.34

    wave = np.linspace(6400., 6700., 601)
    sigma = np.full(wave.size, np.sqrt(1.25))
    value, error = neighbour_correlation([(wave, row, sigma) for row in correlated], BANDS, 2)
    assert value == pytest.approx(0.4, abs=4*error)
    value, error = neighbour_correlation(
        [(wave, row[1:], np.ones(wave.size)) for row in white], BANDS, 2)
    assert abs(value) < 4*error
