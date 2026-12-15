"""Spatial PSFlet refinement and wavelength-solution compatibility."""

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from crispy.configs.DST2.params import Params
from crispy.tools import wavecal
from crispy.tools.locate_psflets import PSFLets, initcoef, refine_psflet_positions, transform


@pytest.mark.parametrize("nlens", [30, 31])
def test_recover_radial_distortion_on_held_out_lenslets(nlens):
    axis = np.arange(-nlens // 2, nlens // 2) + 1
    i, j = np.meshgrid(axis, axis)
    x, y = transform(i, j, 3, initcoef(3, 20, -0.3, 600, 500))
    u, v = i / 15, j / 15
    r2 = u**2 + v**2
    radial = 0.4 * r2**2 - 0.3 * r2**3
    truth = np.stack((x + u * radial, y + v * radial), axis=-1)
    test = (i // 3 + j // 3) % 4 == 0
    peaks = truth[~test].copy()
    peaks[23, 0] += 3  # isolated centroid error
    peaks = np.vstack([peaks, [np.nan, 0], peaks[12] + 2, [1e6, 1e6]])

    xx, yy, coef = refine_psflet_positions(x, y, peaks)
    assert coef.shape == (72,)
    np.testing.assert_allclose(np.stack((xx, yy), axis=-1)[test], truth[test], atol=1e-6, rtol=0)
    # The same points are read back through the standard lamsol.dat API.
    readback = PSFLets().return_locations(560, coef, i, j)
    np.testing.assert_allclose(readback, [xx, yy])


def test_insufficient_centroids_and_degenerate_grid():
    i, j = np.meshgrid(np.arange(20), np.arange(20))
    with pytest.raises(ValueError, match="at least 36"):
        refine_psflet_positions(i, j, np.empty((0, 2)))
    with pytest.raises(ValueError, match="span"):
        refine_psflet_positions(i, j, np.column_stack((i[0], j[0])), order=3)
    with pytest.raises(ValueError, match="order"):
        refine_psflet_positions(i, j, np.empty((0, 2)), order=8)


def test_seventh_degree_wavelength_interpolation_and_derivative():
    waves = np.array([550., 575., 600., 625.])
    rows = np.zeros((len(waves), 72))
    rows[:, 35] = 1e-14 * np.log(waves)  # i**7 in X
    rows[:, 36 + 7] = -2e-14 * np.log(waves)  # j**7 in Y
    i = np.array([-100, 100], dtype=np.int32)
    j = np.array([100, -100], dtype=np.int32)
    model = PSFLets()
    model.geninterparray(waves, rows, order=1)
    x, y = model.return_locations(560, rows, i, j)
    np.testing.assert_allclose(x, [-np.log(560), np.log(560)])
    np.testing.assert_allclose(y, 2 * x)
    rows[:, 35] = 1e-14 * waves
    rows[:, 36 + 7] = -2e-14 * waves
    dx, dy = wavecal.derivative_of_lamsol_at_wavelength(
        i, j, pd.DataFrame(np.column_stack((waves, rows))), 560, lamsol_fit_order=1)
    np.testing.assert_allclose(dx, [-1, 1])
    np.testing.assert_allclose(dy, [-2, 2])


@pytest.mark.parametrize("degree", [None, 7])
def test_build_preserves_registration_seed_and_writes_solution(tmp_path, monkeypatch, degree):
    par = Params(wavecal_dir=tmp_path)
    par.nlens = 11
    par.npix = 160
    par.fitting_window = [0, 150, 0, 150]
    par.lamlist = [550, 555, 560, 565]
    frame = tmp_path / "frame.fits"
    fits.writeto(frame, np.ones((160, 160)))
    par.filelist = [str(frame)] * len(par.lamlist)
    i, j = np.meshgrid(np.arange(-5, 6), np.arange(-5, 6))
    registrations = []
    detections = []

    def register(image, *, polyorder, coef, **kwargs):
        assert polyorder == 3
        assert coef is (registrations[-1] if registrations else None)
        seed = initcoef(3, 11, 0, 70 + 2 * len(registrations), 70)
        registrations.append(seed)
        x, y = transform(i, j, 3, seed)
        return x, y, np.ones_like(x, dtype=bool), seed

    def detect(data):
        assert np.all(data[:, 150:] == 0)
        x, y = transform(i, j, 3, registrations[-1])
        peaks = np.column_stack(((x + 0.1 * (i / 5)**7).ravel(), y.ravel()))
        detections.append(peaks)
        return peaks

    monkeypatch.setattr(wavecal, "locatePSFlets", register)
    monkeypatch.setattr(wavecal, "find_psflet_centroids", detect)
    wavecal.buildcalibrations(par, genwavelengthsol=True, centroid_order=degree, inspect_first=False)
    table = np.loadtxt(tmp_path / "lamsol.dat")
    np.testing.assert_array_equal(table[:, 0], par.lamlist)
    if degree is None:
        assert not detections
        np.testing.assert_array_equal(table[:, 1:], registrations)
    else:
        assert table.shape == (4, 73)
        assert len(detections) == 4
        for row, peaks in zip(table, detections):
            pos = transform(i.ravel(), j.ravel(), degree, row[1:])
            np.testing.assert_allclose(np.column_stack(pos), peaks, atol=1e-9)
    reloaded = PSFLets(load=True, infiledir=str(tmp_path))
    assert np.all(reloaded.good)
    assert np.all(reloaded.nlam > 0)


@pytest.mark.parametrize("degree", [3, 7])
def test_monochromatic_update_only_shifts_affine_terms(tmp_path, monkeypatch, degree):
    par = Params(wavecal_dir=tmp_path)
    par.nlens = 11
    par.fitting_window = [0, 150, 0, 150]
    waves = [550, 555, 560, 565]
    rows = np.array([[w] + initcoef(degree, 10, 0, 70 + (w - 550) / 2, 70) for w in waves])
    path = tmp_path / "lamsol.dat"
    np.savetxt(path, rows)
    half = (degree + 1) * (degree + 2) // 2

    def register(image, *, polyorder, coef, **kwargs):
        assert polyorder == degree
        moved = coef.copy()
        moved[0] += 1
        moved[half] -= 2
        moved[degree + 1] += 0.1
        moved[half + 1] += 0.2
        moved[2] += 0.5  # quadratic terms must remain unchanged in the file
        return None, None, None, moved

    monkeypatch.setattr(wavecal, "locatePSFlets", register)
    frame = wavecal.Image(data=np.ones((160, 160)))
    dx, dy, _ = wavecal.monochromatic_update(par, frame, 555)
    np.testing.assert_allclose([dx, dy], [1, -2])
    rows[:, [1, half + 1, degree + 2, half + 2]] += [1, -2, 0.1, 0.2]
    np.testing.assert_allclose(np.loadtxt(path), rows)
