# PSFlet position fits with Powell

## Selected change

We chose to **increase the polynomial order of the original CRISPY fitting routine from 3 to 5**, keeping the original Powell search on sampled image intensity. On the 560 nm DST2 frame, that change reduced the median position error from 0.3652 to 0.1207 px and the 95th percentile from 2.0124 to 0.2441 px. The [cubic](psflet_powell_order3_560nm.png) and [quintic](psflet_powell_order5_560nm.png) maps use the same color scale.

The orthogonal fits and the single radial coefficient test are experiments from this study. The best orthogonal fit reached a median error of 0.0522 px at spatial order 7.

## Branch scope

`archive/exploring_new_functional_forms` archives the image-intensity study against `master` at `0de7dd6`. The changes are in the [spatial transform and Powell search](crispy/tools/locate_psflets.py) and the [wavelength calibration pipeline](crispy/tools/wavecal.py). The [wavelength solution documentation](docs/source/wavelength_solution.rst) covers the options and coefficient layout. The earlier centroid-based study is preserved on `archive/psflet_centroid_refinement`, starting at `eaaa744`.

Each fit maximized CRISPY's sampled image intensity with Powell. Gaussian centroids and CSV residuals served as diagnostics for completed solutions. The experiments used `finecal=False`.

## Setup

- This branch includes selected figures and standalone reproduction code. Other scripts and tables may be available in local working copies under `_scratch_psflet_fit/powell_only/`. Reproduction requires the original DST2 calibration data, which is stored separately.
- The 560 nm processed image and the provided diagnostic CSV are from the 20260820 vacuum sweep. The current R70 `lamsol.dat` starts at 600 nm. The original R60 full-band table has earlier rows and reproduces every supplied 560 nm distance. Use its **555 nm** row as the common prior frame. These are the original intensity solutions from the sweep.
- `original.py` runs `locatePSFlets` at total spatial degrees 3, 5 and 7. Copy the cubic coefficients into the matching powers of each coordinate block and zero all new terms. Use the DST2 201 by 201 grid, [1212, 4936) by [0, 3724) fitting window, Gaussian sigma 1 pixel, no trimming and the default translation search. Block peak detection during these warm-started runs. Retain floating point powers to avoid overflow of 32-bit indices at degree five and above.
- The comparisons in the tables below use this image before interpolation across wavelengths.

## Original Powell method at 560 nm

Local artifacts are `original_orders_560nm.png` and `original_metrics.csv`.

| Spatial degree | Intensity sum | Median px | P95 px | RMS px | Annular range px | Final Powell evaluations |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 734,511,139 | 0.3652 | 2.0124 | 1.0378 | 0.4105 | 1,135 |
| 5 | 802,181,520 | 0.1207 | 0.2441 | 0.1670 | 0.0769 | 39,782 |
| 7 (evaluation limit) | 799,007,430 | 0.1515 | 0.3363 | 0.2015 | 0.0688 | 72,000 |

The rerun of the raw cubic produced exactly the reference pattern. Its maximum absolute difference across the 14,802 supplied distances is 6.1 × 10⁻¹¹ pixels. The cube of a lenslet index near 100 is 10⁶, while the seventh power is 10¹⁴. That large difference makes a unit step in one raw coefficient a very different change from a unit step in another.

The original order-5 search converged in 39 iterations (39,782 evaluations). Changing the spatial degree alone reduced the median from 0.3652 to 0.1207 px and the range of annular medians from 0.4105 to 0.0769 px. The 14,802 nearest-lenslet identities were unchanged. The detector fit used no centroids.

All starting grids and intensity sums were identical (723,311,776.71). The direct order-7 fit stopped after 32 iterations at SciPy's default 72,000 evaluations. Its 14 degree-six and 16 degree-seven coefficients all remained exactly zero. The fit therefore only reached an effective quintic. A nominal order-7 result from this run cannot be used to rank the two polynomial families.

As a control, `restart.py` padded the converged order-5 result with zeros and restarted the original order-7 Powell search on the same 560 nm frame without repeating the translation search. SciPy reported success after 8 iterations and 18,003 evaluations. The intensity sum rose to 803,924,681, the median decreased to 0.0948 px, P95 to 0.2198 px and the annular range to 0.0534 px. All 30 new coefficients remained exactly zero. The improvement came entirely from adjusting terms of degree five and below. In the orthogonal order-7 run, all 16 seventh-degree coefficients moved away from zero.

The raw coefficient scales explain the difficulty. For example, a 10⁻¹² change to the coefficient of i⁷ at i = 70 moves a prediction by 8.24 px. In the installed SciPy 1.17.1, the unbounded Powell line search calls Brent with a minimum tolerance of 10⁻¹¹ along each initial unit direction. The largest absolute seventh-degree coefficient of the successful orthogonal fit is 1.37 × 10⁻¹² in the saved monomial basis. Changing the search coordinates lets the optimizer resolve such terms.

In addition to the unmodified Powell runs, `basis_trial.py` tried an orthogonal basis for displacements around the same registered starting grid. This trial reached a median error near 0.083 px at degree five and 0.052 px at degree seven. `orthogonal.py` repeats the test with the branch implementation and the exact CRISPY trimmed intensity objective.

To construct these directions, select grid indices whose starting predictions lie inside the mask, normalize the indices, then factor the matrix of all spatial polynomial terms as QR. Apply the inverse of R to define directions with unit RMS displacement over that footprint. Powell still optimizes the summed, Gaussian-smoothed intensity. All points are still queried, including those that can move into the field. Convert back to the usual raw monomial coefficients once when saving. For any fixed degree this is the same family of maps, with different search directions. The improvement from adding powers and the improvement from changing directions need separate comparisons.

## Results with orthogonal search directions

![Orthogonal Powell fits at orders 3, 5, and 7 with median residuals by radius](psflet_powell_orthogonal_orders_560nm.png)

The upper panels share a color scale for distances from measured to fitted PSFlet centers. The lower panel shows that annular median errors flatten at orders 5 and 7. Per-order metrics are also available locally in `orthogonal_metrics.csv`.

| Spatial degree | Intensity sum | Median px | P95 px | RMS px | Annular range px | Final Powell evaluations |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 734,578,859 | 0.3622 | 2.0160 | 1.0395 | 0.4178 | 585 |
| 5 | 805,083,387 | 0.0831 | 0.1788 | 0.1203 | 0.0668 | 3,339 |
| 7 | 806,316,794 | 0.0522 | 0.1354 | 0.0956 | 0.0153 | 7,110 |

Each of these optimization runs started from the cubic translation-search result expanded to the appropriate order and used SciPy Powell defaults. `corrval` reproduced each final objective from the exported coefficients. All matched lenslet identities agree across the three orthogonal fits. The stripe pattern persists and residuals rise at some corners.

`score.py` reads completed rows and only then opens the CSV. This is a comparison against independently measured positions on the same image. There are no held-out blocks. Each metric includes all 14,802 detections except the radial statistic, which uses the inscribed circle. Annular range means max minus min of 20 median distances in equally spaced radial bins between 0 and 1,862 pixels about detector pixel (3074, 1862). The plots share the original 0 to twice the cubic 75th percentile scale in microns at 3.76 µm per pixel. Each model folder also contains a standard CRISPY diagnostic on its own automatic scale.

## Branch API and checks

```python
buildcalibrations(par, genwavelengthsol=True, order=7, wavelength_order=3,
                  orthogonalize=True, finecal=False, evaluate_fit_quality=True)
```

The original search is selected with `orthogonalize=False` (default). Use separate output directories for each case. Specify `wavelength_order=3` to keep the log-wavelength degree constant. When omitted it follows `order` for backwards compatibility. The new search uses no measured centroids, including during initialization. Without an input seed, the central registration uses integer maximum pixels and the original image crops, through at most cubic order when orthogonalization is enabled. The final Powell fit solves for all terms through the requested degree. `evaluate_fit_quality` controls only the downstream diagnostic.

The full test suite passed in an isolated copy (47 passed, 98 warnings). The Windows multiprocessing traces also observed on the unmodified base persist in the flatfield tests. They did not change the successful exit code. Tests include synthetic fifth- and seventh-degree image intensity fits with peak detection blocked, seed expansion, trimmed objective agreement, interpolation and file readback.

## Reproduce the 560 nm comparison

Install CRISPY from this branch. The experiments used Python 3.11 and SciPy 1.17.1. Set `DATA` to the `results_R70_600_to_800nm` directory of the 2026-08-20 DST2 vacuum LLTF sweep with 5 nm steps. The comparison uses these paths relative to the sweep root.

- `results_R70_600_to_800nm/fit_quality_560nm.csv` contains the measurements used for scoring.
- `results_R60_full_bandpass/lamsol.dat` contains the 555 nm starting solution.
- `560.00nm_processed.fits` contains the detector image.

With the local scratch files available, use the following commands from the repository root. Each original run is independent. Completing the direct higher-order searches can take many minutes.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLBACKEND = 'Agg'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:MPLCONFIGDIR = Join-Path (Get-Location) '_scratch_psflet_fit\mpl'
$py = (Get-Command python).Source
Set-Location -LiteralPath _scratch_psflet_fit\powell_only
foreach ($degree in 3, 5, 7) { & $py original.py $degree }
& $py restart.py
& $py score.py original_3.npz restart_7.npz
& $py orthogonal.py
& $py report.py original
& $py report.py orthogonal
& $py build_powell.py
```

The snippet below runs from a fresh checkout with access to the three data files. Set `DATA` and run in a fresh scratch directory with this checkout importable. Each fit uses the same shift search, `sig=1.`, and `trimfrac=0.` to match `buildcalibrations`.

```python
import os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from crispy.configs.DST2.params import Params
from crispy.tools.image import Image
from crispy.tools.locate_psflets import locatePSFlets
from crispy.tools.wavecal import evaluate_dispersion_solution_fit_quality

data = Path(os.environ["DATA"])
par = Params()
table = np.loadtxt(data.parent / "results_R60_full_bandpass/lamsol.dat")
prior = table[table[:, 0] == 555, 1:][0]
im = Image(filename=str(data.parent / "560.00nm_processed.fits"))
mask = np.zeros(im.data.shape)
x0, x1, y0, y1 = par.fitting_window
mask[y0:y1, x0:x1] = 1
models = {}
for use_qr in (False, True):
    for degree in (3, 4, 5, 7):
        x, y, _, c = locatePSFlets(
            im, mask, polyorder=degree, sig=1., coef=prior.copy(), trimfrac=0.,
            phi=par.philens, scale=par.pitch / par.pixsize, nlens=par.nlens,
            orthogonalize=use_qr)
        folder = Path(f"degree_{degree}_qr_{use_qr}")
        folder.mkdir(exist_ok=True)
        np.savetxt(folder / "lamsol_row.dat", np.r_[560, c][None])
        models[folder] = x, y

xy = np.loadtxt(data / "fit_quality_560nm.csv", delimiter=",", skiprows=1)[:, :2]
for folder, (x, y) in models.items():
    distances, _ = cKDTree(np.c_[x.ravel(), y.ravel()]).query(xy)
    print(folder, np.percentile(distances, [50, 95]))
    evaluate_dispersion_solution_fit_quality(
        None, x, y, str(folder), lam=560, pixel_pitch=3.76, centroids=xy)
```

## End-to-end check

`build_powell.py` generated the degree-7 orthogonal calibration on the four consecutive processed frames at 560, 565, 570 and 575 nm. It started from the 555 nm cubic intensity row, used the previous Powell solution at each step and disabled diagnostics, fine calibration, and peak detection. It wrote a 4 × 73 table, a readable pixel solution (14,764 good lenslets) and a six-bin key file to `integrated_560_575/`. The 560 nm predictions exactly matched the standalone orthogonal run. Recomputed positions matched the stored key at all six wavelengths. The sampled grid Jacobian determinant stayed positive on all four frames.

After fitting, the cached 14,797 measured positions at 565 nm gave median / P95 errors of 0.3607 / 2.0379 px with the archived cubic and 0.0500 / 0.1333 px with the orthogonal seventh-degree fit. The maximum remained 11.85 px. This test covers a short segment of one sweep. It does not establish generalization to independent sweeps or extraction accuracy.

## Why order 4 changes little at 560 nm

![Original Powell residual maps at orders 3, 4, and 5 and signed radial error profiles](psflet_powell_radial_comparison_560nm.png)

The upper panels show the rings persisting at order 4 and weakening at order 5. The lower panels show signed radial errors, including the controlled test in which one fifth-degree radial term gave a profile close to that of the full quintic. The underlying metrics and profiles are available locally as `radial_345_metrics.csv` and `radial_345_profiles.csv`.

The original degree-4 search from the identical 555 nm seed converged after 7,019 evaluations. It moved all ten new coefficients. Across the same 14,802 detections, median / P95 errors were 0.3619 / 1.8988 px, compared with 0.3652 / 2.0124 at degree 3 and 0.1207 / 0.2441 at degree 5. All lenslet assignments agreed. With the fitting window center as the radial origin, the radial component accounted for 98.1% of the sum of squared position errors at degree 3 and 98.6% at degree 4. The signed error is the projection of measured minus predicted position onto the outward unit vector at each measured spot. Its median at degree 4 was about +0.53 px near 700 px radius and −0.41 px near 1,630 px radius. Taking absolute distances hides this reversal.

For centered lenslet coordinates $q=(i,j)^T$ and $r^2=i^2+j^2$, a rotationally symmetric polynomial magnification gives a position map

$$
p(q) = p_0 + A q (1 + k_1 r^2 + k_2 r^4 + k_3 r^6 + \cdots).
$$

Multiplying by the coordinate vector gives total degrees 1, 3, 5 and 7. Every pure fourth-degree term is unchanged when both indices change sign. A centered radial displacement reverses sign. The new fifth-degree vector before applying the linear map is

$$
q r^4 = (i^5 + 2 i^3 j^2 + i j^4,\ i^4 j + 2 i^2 j^3 + j^5)^T.
$$

In a separate control, Powell fit a general quartic plus one scalar $k$ multiplying $A_0 q r^4$. The fixed $A_0$ is the linear part of the original translated seed. The radius here is in lenslet coordinates. The plotted radii are in detector pixels. All quartic coefficients were free. Projecting the new vector off the quartic directions and normalizing it for Powell preserves the family of maps. These three runs used orthogonal directions, identical starting predictions and the original sampled intensity objective.

| Model | Free coefficients | Median px | P95 px |
| --- | ---: | ---: | ---: |
| Quartic | 30 | 0.3599 | 1.9441 |
| Quartic plus one radial quintic | 31 | 0.0847 | 0.1856 |
| Full quintic | 42 | 0.0831 | 0.1788 |

The single radial correction captured almost all the median improvement on this frame. Its fitted coefficient in raw lenslet units was $k = 2.2453 \times 10^{-10}$. The field may contain other distortions. These results do not identify the physical component causing the pattern.

To repeat the follow-up after the prior runs, use the same scratch environment. Run `& $py original.py 4`, then `& $py one_radial.py`, then `& $py radial_report.py`. Only the last script reads the diagnostic measurements. The single-coefficient model is an experiment in the scratch folder. The pipeline was unchanged in this follow-up.

## Standalone 560 nm plots for PowerPoint

The two 300 dpi PNGs use the original Powell fits and include the median and 95th percentile in the title. All 14,802 errors in each plot agree with the saved values to within 10⁻⁹ px. The maps share detector bounds and a 0 to 3.693 µm color range. Larger errors are shown in yellow.

- The original cubic shows the concentric residual pattern and larger errors toward the corners. [Third-order fit](psflet_powell_order3_560nm.png)
- The selected quintic removes most of the rings and leaves visible diagonal structure. [Fifth-order fit](psflet_powell_order5_560nm.png)

In the local scratch environment, run `& $py export_powerpoint_560nm.py` after `report.py original` to regenerate the figures without refitting. Standard CRISPY exports with automatic color scales are in the local `powerpoint_560nm/native` directory.
