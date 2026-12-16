"""Intensity-only Powell fits and wavelength-solution compatibility."""

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from scipy import ndimage

from crispy.configs.DST2.params import Params
from crispy.tools import locate_psflets as loc
from crispy.tools import wavecal
from crispy.tools.locate_psflets import PSFLets, initcoef, transform


@pytest.mark.parametrize("order", [3, 5, 7])
def test_seed_expansion_keeps_all_positions(order):
    i, j = np.meshgrid(np.arange(-12, 13), np.arange(-12, 13))
    seed = np.arange(20, dtype=float) / 10
    expanded = loc._expand_grid_coefficients(seed, order)
    assert len(expanded) == (order + 1) * (order + 2)
    np.testing.assert_array_equal(transform(i, j, order, expanded), transform(i, j, 3, seed))


@pytest.mark.parametrize("degree", [5, 7])
def test_orthogonal_powell_uses_intensity_only(monkeypatch, degree):
    def forbidden(*args, **kwargs):
        pytest.fail("The fit attempted to measure peaks")

    monkeypatch.setattr(loc, "find_peaks", forbidden)
    monkeypatch.setattr(wavecal, "find_psflet_centroids", forbidden)
    i, j = np.meshgrid(np.arange(-6, 7), np.arange(-6, 7))
    seed = initcoef(3, 11, 0, 80, 80)
    x, y = transform(i, j, 3, seed)
    u, v = i / 6, j / 6
    radial = 0.2 * (u**2 + v**2)**((degree - 1) // 2)
    xt, yt = x + u * radial, y + v * radial
    # Generate a physical intensity map with isolated, subpixel Gaussian peaks.
    data = np.zeros((161, 161))
    for cx, cy in zip(xt.ravel(), yt.ravel()):
        a, b = int(round(cx)), int(round(cy))
        dy, dx = np.mgrid[b-5:b+6, a-5:a+6]
        data[b-5:b+6, a-5:a+6] += np.exp(-((dx-cx)**2 + (dy-cy)**2) / 2)
    xx, yy, good, coef = loc.locatePSFlets(
        wavecal.Image(data=data), np.ones_like(data), polyorder=degree, sig=1.,
        coef=seed, nlens=len(i), finesearch=0.3, trimfrac=0., orthogonalize=True)
    assert good.all()
    assert np.sqrt(np.mean((xx - xt)**2 + (yy - yt)**2)) < 0.02
    assert len(coef) == (degree + 1) * (degree + 2)


def test_orthogonal_objective_matches_original_when_trimmed():
    i, j = np.meshgrid(np.arange(-5, 6), np.arange(-5, 6))
    seed = initcoef(3, 8, 0, 40, 40)
    mask = np.ones((81, 81))
    mask[:, :12] = 0
    image = np.zeros_like(mask)
    image[::8, ::8] = 1
    filtered = ndimage.spline_filter(ndimage.gaussian_filter(image * mask, 1.0))
    result = loc._orthogonal_powell(seed, i, j, filtered, mask, 3, 0.1)
    assert result.fun == pytest.approx(loc.corrval(result.x, i, j, filtered, 3, 0.1))
    with pytest.raises(ValueError, match="span"):
        loc._orthogonal_powell(seed, i, j, filtered, np.zeros_like(mask), 3, 0.)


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


@pytest.mark.parametrize("degree", [3, 5, 7])
def test_build_saves_powell_coefficients_and_keeps_cubic_interpolation(tmp_path, monkeypatch, degree):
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

    def register(image, *, polyorder, coef, orthogonalize, **kwargs):
        assert polyorder == degree
        assert orthogonalize == (degree > 3)
        assert coef is (registrations[-1] if registrations else None)
        seed = initcoef(degree, 11, 0, 70 + 2 * len(registrations), 70)
        registrations.append(seed)
        x, y = transform(i, j, degree, seed)
        return x, y, np.ones_like(x, dtype=bool), seed

    def detect(*args, **kwargs):
        pytest.fail("Detection must be skipped when the diagnostic is off")

    original = PSFLets.geninterparray

    def interpolate(self, lam, allcoef, order):
        assert order == 3
        return original(self, lam, allcoef, order=order)

    monkeypatch.setattr(wavecal, "locatePSFlets", register)
    monkeypatch.setattr(wavecal, "find_psflet_centroids", detect)
    monkeypatch.setattr(PSFLets, "geninterparray", interpolate)
    wavecal.buildcalibrations(par, genwavelengthsol=True, order=degree, wavelength_order=3,
                              orthogonalize=degree > 3, inspect_first=False)
    table = np.loadtxt(tmp_path / "lamsol.dat")
    np.testing.assert_array_equal(table[:, 0], par.lamlist)
    np.testing.assert_array_equal(table[:, 1:], registrations)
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
