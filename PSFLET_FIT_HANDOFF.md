# PSFlet centroid refinement handoff

`archive/psflet_centroid_refinement` preserves the first DST2 calibration study, developed from `master` at `6feaf1a`. Compared with that baseline, this branch adds a robust fit to measured centroids after the original Powell registration. The [spatial fit](crispy/tools/locate_psflets.py), [calibration pipeline](crispy/tools/wavecal.py), and [wavelength solution documentation](docs/source/wavelength_solution.rst) cover the implementation and how to enable it. The later study that fits detector intensity directly is on `archive/exploring_new_functional_forms`.

**Result**  A seventh-degree spatial fit reduced the median 560 nm position error by 87% and the range of annular medians by 97% on held-out lenslet blocks. The plot still shows diagonal stripes and some corner errors when rescaled. For well-sampled DST2 data, try `centroid_order=7` with the existing `order=3`. This remains opt-in.

The original DST2 data is stored separately from the repository.

## Initial inspection

- `crispy/tools/wavecal.py::buildcalibrations` calls `locatePSFlets` per monochromatic frame. It uses the last solution to seed the next frame.
- `crispy/tools/locate_psflets.py` uses Powell optimization to maximize the summed intensity sampled on a smoothed image, with optional trimming. The transform is a full polynomial in centered lenslet indices i and j. The calibration has independent cubic X and Y maps, 10 terms each. `PSFLets.geninterparray` later smooths each column in powers of log wavelength.
- The plotted error is **before** that smoothing. It is the distance from each detected Gaussian centroid to the nearest prediction. The CSV is in pixels, the plot uses 3.76 µm per pixel. Fitting unsigned distance as a scalar correction would lose direction.
- The supplied R70 directory's current `lamsol.dat` begins at 600 nm despite the 560 nm PNG and CSV. This required checking the sibling full-band solutions against the CSV.

The inputs came from the 2026-08-20 DST2 vacuum LLTF sweep with 5 nm steps. Set `DATA` to its `results_R70_600_to_800nm` directory. The standalone check uses `fit_quality_560nm.csv` in that directory and `results_R60_full_bandpass/lamsol.dat` in the sibling directory. The broader validation also uses the processed FITS files from the sweep.

## Recovered residuals and first experiment

The sibling `results_R60_full_bandpass/lamsol.dat` and R30 full-band file both reproduce **every** CSV distance at 550, 555 and 560 nm exactly. R125 has small differences. Use R60 and a 201 by 201 grid from -100 to 100. There are 14,802 detections at 560 nm and one duplicated nearest lenslet. The DST2 fit window is [1212, 4936) by [0, 3724), centered at (3074, 1862) pixels.

`_scratch_psflet_fit/check.py` verifies the matches. `trial.py` and `radial.py` compared fits to signed measured-minus-predicted offsets, withholding 10 by 10 lenslet blocks in five folds. Using products of Legendre polynomials through degree three or four left the rings. A basis change at the same total degree cannot add spatial modes. Adding i r⁴ and j r⁴ to a cubic reduced the median to 0.205 px. Adding them to a quartic reached 0.080 px. Degree six plus only i r⁶ and j r⁶ reached 0.0491 px, essentially matching full degree seven. Here r² = i² + j². Degree eight added little. This supports a radial component but does not identify a physical cause.

## Implemented model and 560 nm verification

Use `buildcalibrations(..., order=3, centroid_order=7, genwavelengthsol=True, evaluate_fit_quality=True)` with a separate output directory. The default remains the original fit. `order` sets both coarse registration and log-wavelength degree. `centroid_order` sets the spatial degree of each saved row. At 7 the row contains wavelength plus 36 X and 36 Y coefficients. The next image still starts with the 20 coarse coefficients. For reader compatibility keep the raw monomial order from `transform`.

The refinement requires unambiguous nearest predictions (distance < half the second-nearest distance), retains the closest peak per lenslet and solves directly for X and Y with scaled monomials. Both coordinates share a Huber weight. It rejects a rank-deficient field. The preliminary six-pass fit still moved by up to 0.014 px in the last pass. The final version stops when every fitted coordinate moves less than 0.000001 px or after 25 solves. A complete degree-seven polynomial includes the radial terms above while allowing asymmetric distortion. It needs no new file parser.

`_scratch_psflet_fit/compare.py` checks the actual implementation, with folds (floor(i / 10) + 2 floor(j / 10)) mod 5. Every peak is scored, including duplicates and edge outliers. A fresh nearest-neighbor query on each fold returned the original lenslet identities. The radial statistic uses 20 equal-width annuli centered on (3074, 1862) inside radius 1862 px. The range is the largest minus the smallest annular median. Overall metrics include the full square.

| 560 nm model | Median (px) | 95th percentile (px) | RMS (px) | Annular range (px) |
| --- | ---: | ---: | ---: | ---: |
| Supplied cubic | 0.3652 | 2.0124 | 1.0378 | 0.4105 |
| Centroid cubic, held out | 0.4251 | 1.6259 | 0.9308 | 0.5146 |
| Degree 4, held out | 0.4240 | 1.8119 | 0.9538 | 0.4692 |
| Degree 5, held out | 0.0788 | 0.1847 | 0.1314 | 0.0684 |
| Degree 6, held out | 0.0783 | 0.1858 | 0.1385 | 0.0660 |
| Degree 7, held out | 0.0490 | 0.1115 | 0.0971 | 0.0129 |
| Degree 7, fit and scored on all peaks | 0.0484 | 0.1075 | 0.0933 | 0.0123 |

The coarse fit saw the frame, so this holds out only the centroid refinement. Both comparison panels use the original scale, from zero to twice the original 75th percentile. The stock diagnostic rescales its upper limit to each fit.

## Archived 560 nm figures

![Original cubic and held-out seventh-degree refinement on a common scale, with radial profiles](psflet_centroid_comparison_560nm.png)

The left map shows the original cubic residuals and the right map scores seventh-degree centroid refinement on held-out lenslet blocks. The lower panel shows the median distance by radius for the original cubic and the held-out fifth- and seventh-degree refinements.

![Residuals of seventh-degree centroid refinement fit and scored on all detections](psflet_centroid_residuals_560nm.png)

This map uses the seventh-degree refinement fit to all 14,802 detections and scores those same detections. Its finer color scale reveals diagonal stripes and larger residuals near the corners.

## Wavelength checks

The first three sets of measured positions came from the input results directory. For 600 through 800 nm, `measure.py` used the processed FITS files from the same sweep with the DST2 mask and the diagnostic's 9-pixel Gaussian centroiding window. The reference prediction for each came from R60 full-band rows. The local output files are `comparison.csv`, `errors_560nm.csv`, and `profile_560nm.csv`.

For a second test, leave one interior wavelength row out of the eight-row sample. Use `PSFLets.geninterparray(..., order=3)` and `return_locations` on the remaining seven rows, then compare the omitted detections to the interpolated grid. Repeat for each model. The last two columns give these predictions. They omit the target row from interpolation, although the underlying registration sequence was originally run on the same sweep. The endpoints would require extrapolation.

| nm | Original median (px) | Degree 7 spatial holdout (px) | Cubic missing row (px) | Degree 7 missing row (px) |
| ---: | ---: | ---: | ---: | ---: |
| 550 | 0.3741 | 0.0508 | — | — |
| 555 | 0.3690 | 0.0502 | 0.3706 | 0.0542 |
| 560 | 0.3652 | 0.0490 | 0.3630 | 0.0578 |
| 600 | 0.3393 | 0.0459 | 0.3392 | 0.0678 |
| 650 | 0.3217 | 0.0453 | 0.3249 | 0.0517 |
| 700 | 0.3130 | 0.0446 | 0.3151 | 0.0511 |
| 750 | 0.3109 | 0.0443 | 0.3054 | 0.0777 |
| 800 | 0.3111 | 0.0435 | — | — |

## Reproduce locally

Install CRISPY from this branch and set `$env:DATA` to the input results directory above. If you have the original local scratch scripts, run them from the scratch folder so logs and figures stay together. `measure.py` skips existing scratch CSVs. `compare.py` can run with just the three original CSVs for the spatial comparison.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLBACKEND = 'Agg'
$env:MPLCONFIGDIR = Join-Path (Get-Location) '_scratch_psflet_fit\mpl'
$env:OPENBLAS_NUM_THREADS = '1'
$py = (Get-Command python).Source
Set-Location -LiteralPath _scratch_psflet_fit
& $py measure.py
& $py compare.py
& $py build_final.py
```

The following standalone Python reproduces the core held-out check from a fresh checkout with access to the two data files. Run it from a fresh working directory with `DATA` set and this checkout importable.

```python
import os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from crispy.tools.locate_psflets import refine_psflet_positions, transform
from crispy.tools.wavecal import evaluate_dispersion_solution_fit_quality

data = Path(os.environ["DATA"])
csv = np.loadtxt(data / "fit_quality_560nm.csv", delimiter=",", skiprows=1)
xy = csv[:, :2]
table = np.loadtxt(data.parent / "results_R60_full_bandpass/lamsol.dat")
i, j = np.meshgrid(np.arange(-100, 101), np.arange(-100, 101))
x, y = transform(i, j, 3, table[table[:, 0] == 560, 1:][0])
d, idx = cKDTree(np.c_[x.ravel(), y.ravel()]).query(xy)
np.testing.assert_allclose(d, csv[:, 2], atol=1e-9, rtol=0)
fold = (i.ravel()[idx] // 10 + 2 * (j.ravel()[idx] // 10)) % 5
held = np.empty_like(d)
for k in range(5):
    test = fold == k
    xx, yy, _ = refine_psflet_positions(x, y, xy[~test], order=7)
    held[test] = cKDTree(np.c_[xx.ravel(), yy.ravel()]).query(xy[test])[0]
print(np.percentile(held, [50, 95]))
xx, yy, coef = refine_psflet_positions(x, y, xy, order=7)
evaluate_dispersion_solution_fit_quality(None, xx, yy, ".", lam=560,
                                         pixel_pitch=3.76, centroids=xy)
```

## Integration checks and remaining work

- The first `build.py` run in `build_560_575/` read four FITS frames, seeded from 555 nm. It tested the preliminary six-pass version. Use `build_550_565/` for the **final** version. `build_final.py` seeded registration from the archived 550 nm row, registered all four frames, reused the 550 and 555 CSV detections, and detected fresh peaks at 560 and 565 nm.
- The 14,802 freshly measured 560 nm centroids differed from the CSV by at most 4.6 × 10⁻¹³ pixels. Their diagnostic was byte-identical to the CSV-based in-sample plot. The standalone snippet above reproduced both the held-out percentiles and the in-sample PNG.
- The final calibration wrote a 4 × 73 `lamsol.dat`, a readable `PSFloc.fits` with 14,771 good lenslets, and a six-bin `polychromekeyR125.fits` using the current DST2 default R. Regenerating the key coordinates from the saved coefficients gave zero maximum difference. The R setting controls binning downstream of the monochromatic fit. These short runs did not build full polychrome cubes.
- The finite-difference Jacobian determinant stayed positive over the 201 × 201 grid at every sampled wavelength. Avoid trusting absolute positions outside the calibrated window. In particular, the existing key-only path in `buildcalibrations` marks validity against detector bounds, while `genpixsol` uses the fitting window.
- `transform` evaluates powers in floating point to avoid 32-bit overflow. Dispersion derivatives now use the same evaluator. `monochromatic_update` infers the degree from the row width and updates the appropriate affine indices. Its indexing was tested with synthetic shifts. The reader and calibration tests are in `tests/unit/test_psflet_refinement.py`.
- The full suite in an isolated scratch copy finished with **43 passed** and 95 warnings (Python 3.11, NumPy 1.26.4, Photutils 2.3.0). Windows printed access-violation traces while spawning flatfield workers, despite exit code 0. The same integration test on the unmodified base also printed them and passed. Logs are `pytest_suite.log` and `pytest_baseline_spawn.log` in the scratch folder.
- Before changing any default, test an independent sweep and compare extracted spectra and fluxes. Check whether the remaining stripes correlate with lenslet row or subpixel centroid phase. The present result establishes reduced position errors on this sweep. It does not establish improved science extraction.

All local experiment files can be removed together by deleting `_scratch_psflet_fit/` when they are no longer needed. The source, tests, documentation and this handoff are separate.
