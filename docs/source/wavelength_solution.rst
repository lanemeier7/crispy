Wavelength Solution Files
=========================

CRISPY stores its wavelength solution in a plain-text file named ``lamsol.dat``.
Each row contains the calibration for one wavelength, and each row can be used to
map lenslet-array coordinates to detector coordinates.

What ``lamsol.dat`` Contains
----------------------------

Each row has the form:

.. code-block:: text

   wavelength_nm, x-coefficients..., y-coefficients...

- Column 0 is the wavelength in nm.
- The remaining columns are polynomial coefficients for detector ``X`` followed by
  polynomial coefficients for detector ``Y``.
- If the polynomial order is ``p``, the row contains ``(p + 1) * (p + 2)``
  coefficients after the wavelength column.
- Half of those coefficients belong to the ``X`` mapping and half belong to the
  ``Y`` mapping.

For the common case ``p = 3``, there are 20 coefficients after the wavelength
column:

- 10 coefficients for ``X(i, j)``
- 10 coefficients for ``Y(i, j)``

The code infers the polynomial order from the number of coefficient columns using
the relation:

.. math::

   (p + 1)(p + 2) = N_{\mathrm{coeff}}

Coordinate Convention
---------------------

The lenslet indices are usually represented on a centered integer grid. In several
places in the codebase this is constructed as:

.. code-block:: python

   x_lens_ind = np.arange(-nlens // 2, nlens // 2) + 1
   x_lens_ind, y_lens_ind = np.meshgrid(x_lens_ind, x_lens_ind)

That means a lenslet is identified by integer coordinates ``(i, j)`` on the
lenslet array, and ``lamsol.dat`` tells you where that lenslet lands on the
detector at a given wavelength. The '+1' ensures that the lenslet indices are centered around 0 for 
lenslet arrays that contain an odd number of lenslets per side.

Coefficient Ordering
--------------------

The authoritative coefficient ordering is implemented in
``crispy.tools.locate_psflets.transform``.

For polynomial order ``p``, detector coordinates are evaluated as:

.. math::

   X(i, j; \lambda) = \sum_{ix=0}^{p} \sum_{iy=0}^{p-ix} a_{ix,iy}(\lambda) i^{ix} j^{iy}

.. math::

   Y(i, j; \lambda) = \sum_{ix=0}^{p} \sum_{iy=0}^{p-ix} b_{ix,iy}(\lambda) i^{ix} j^{iy}

The coefficients are stored in this order:

1. All ``X`` coefficients
2. All ``Y`` coefficients

Within each block, terms are ordered by increasing ``ix`` and then increasing
``iy`` subject to ``ix + iy <= p``.

For order 3, the term order is:

.. code-block:: text

   1, j, j^2, j^3, i, i*j, i*j^2, i^2, i^2*j, i^3

So a third-order row is interpreted as:

.. code-block:: text

   wavelength,
   X[1, j, j^2, j^3, i, i*j, i*j^2, i^2, i^2*j, i^3],
   Y[1, j, j^2, j^3, i, i*j, i*j^2, i^2, i^2*j, i^3]

Comparing spatial degrees with Powell
-------------------------------------

For a configured instrument, fit degrees 3, 5 and 7 by changing ``order``.
Use a different output directory for each run. Keep the interpolation of
each coefficient in log wavelength cubic by setting ``wavelength_order=3``.
Omitting this argument preserves the historical behavior of using ``order``
for both degrees.

.. code-block:: python

   from crispy.tools.wavecal import buildcalibrations

   buildcalibrations(par, genwavelengthsol=True, order=7,
                     wavelength_order=3, orthogonalize=False,
                     evaluate_fit_quality=True)

The default Powell search varies the raw coefficients of each coordinate.
A prior from a lower spatial degree can seed the fit. CRISPY preserves
the existing powers in both coordinate blocks and initializes missing
powers to zero. The degree-seven solution has 73 columns including
wavelength. It can represent terms such as :math:`i(i^2+j^2)^3`.

For a second comparison set ``orthogonalize=True``. This changes the
directions of the final Powell search. A QR factorization of the normalized
polynomial terms on the predicted in-mask lenslets gives orthogonal modes.
A unit step in any one mode produces one pixel RMS displacement on that
initial footprint. When starting without a prior, CRISPY registers the
central grid and image crops at up to degree three, then introduces the
additional modes on the full image.

For the DST2 vacuum sweep at 560 nm the raw order-7 search exhausted
its evaluation budget with all terms above order five still zero. Use
``orthogonalize=True`` when trying order seven on this dataset. Inspect
the fit and any optimizer warnings before accepting the calibration.

Both searches maximize the same sampled intensity and save the usual
monomial coefficients. With ``finecal=False`` (the default), Gaussian
centroids are used only by the optional fit-quality diagnostic after
optimization. They never seed or refine these fits. Check the edge
residuals and wavelength interpolation before adopting a higher degree.


Worked Example
--------------

If you want detector coordinates for a wavelength that is explicitly present in
``lamsol.dat``, the direct pattern is:

.. code-block:: python

   import numpy as np
   from crispy.tools.locate_psflets import transform

   lamsol = np.loadtxt(par.wavecalDir + "lamsol.dat")
   wavelengths = lamsol[:, 0]
   allcoef = lamsol[:, 1:]

   order = int(np.sqrt(allcoef.shape[1])) - 1
   i = 0
   j = 0

   row_index = np.argmin(np.abs(wavelengths - 660.0))
   coef = allcoef[row_index]
   x_det, y_det = transform(i, j, order, coef)

For a full grid of lenslets, pass 2D arrays instead of scalar ``i`` and ``j``.

Interpolating Between Tabulated Wavelengths
-------------------------------------------

The preferred code path for arbitrary wavelengths is the ``PSFLets`` helper in
``crispy.tools.locate_psflets``:

.. code-block:: python

   from crispy.tools.locate_psflets import PSFLets

   psftool = PSFLets()
   psftool.geninterparray(wavelengths, allcoef)
   x_det, y_det = psftool.return_locations(657.5, allcoef, i, j)

This fits each coefficient as a function of wavelength and evaluates the mapping
at the requested wavelength. In the current implementation, that interpolation is
performed in powers of ``log(wavelength)``.

Related Files
-------------

``lamsol.dat`` is one part of the wavecal product set generated by
``crispy.tools.wavecal.buildcalibrations``.

Other closely related files are:

- ``PSFloc.fits``: detector-coordinate and wavelength lookup products derived from
  the wavelength solution.
- ``polychromekeyRXX.fits``: per-wavelength lenslet positions and validity mask for
  extraction products.
- ``polychromeRXX.fits``: forward model cubes used for least-squares extraction.

Where This Is Used In The Code
------------------------------

Useful implementation references:

- ``crispy.tools.locate_psflets.transform`` for the coefficient ordering and direct
  polynomial evaluation.
- ``crispy.tools.locate_psflets.PSFLets.return_locations`` for the higher-level API.
- ``crispy.tools.wavecal.illustrate_dispersion`` for an example of reading a
  lamsol file and applying one row of coefficients.
